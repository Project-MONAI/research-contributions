# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from config import config as default_config
from dataset import CustomDataset
from model import MultiModalTransformer
from trainer_data import TrainerDataMixin, _load_correlation_mask


class _TinyDataset(Dataset):
    def __init__(self, participant_ids):
        self.index = participant_ids
        self.modalities = torch.zeros((len(participant_ids), 1), dtype=torch.long)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index, augment=True):
        return index


class _AugmentationTrackingDataset(_TinyDataset):
    def __init__(self, participant_ids):
        super().__init__(participant_ids)
        self.is_ragged = True
        self.augmentation_chance = 0.1
        self.Elis_augmentation_prob = 1.0
        self.last_augment = None

    def __getitem__(self, index, augment=True):
        self.last_augment = augment
        return index


def _artifact():
    return {
        "tokens": torch.zeros((3, 1), dtype=torch.long),
        "continuous_tokens": torch.zeros((3, 1)),
        "modalities": torch.zeros((3, 1), dtype=torch.long),
        "time_expanded": torch.zeros((3, 1, 7), dtype=torch.long),
        "index": [11, 22, 33],
        "split": ["train", "tuning", "held_out"],
        "base_value_per_modality": {"event": 0},
        "cum_base_value_per_modality": {0: 0},
        "modality_name_to_number": {"event": 0},
        "number_to_modality_name": {0: "event"},
        "vals_per_modality": {"event": [0]},
        "vocab_size": 1,
        "temporal_vocab_size": [8, 25, 61, 13, 2, 32, 2],
        "time_dim_order": [
            "day_of_week", "hour", "minute", "month", "year", "day_of_month", "sleep"
        ],
        "number_of_modalities": 1,
        "cat_cols": ["event"],
        "bins": {},
        "calendar_year_origin": 1880,
    }


class TrainerCompatibilityTests(unittest.TestCase):
    def test_validates_optional_meds_metadata(self):
        validator = TrainerDataMixin()
        validator._validate_training_artifact(_artifact())

        invalid = _artifact()
        invalid["split"] = ["train", "validation", "held_out"]
        with self.assertRaisesRegex(ValueError, "invalid label"):
            validator._validate_training_artifact(invalid)

        invalid = _artifact()
        invalid["calendar_year_origin"] = True
        with self.assertRaisesRegex(TypeError, "calendar_year_origin"):
            validator._validate_training_artifact(invalid)

    def test_uses_meds_splits_without_exposing_held_out_subjects(self):
        mixin = TrainerDataMixin()
        mixin.config = OmegaConf.create({
            "percent_test": 20,
            "evaluation_split": "tuning",
            "train_data_percentage": 100,
            "train_multi_visit_only": False,
        })
        mixin.dataset = _TinyDataset([11, 22, 33, 44])
        mixin.subject_splits = ["train", "tuning", "held_out", "train"]
        mixin.indexes_with_more_than_1_visit = []

        with patch("trainer_data.log_metrics"):
            mixin._build_dataset_views(mixin.config)

        self.assertEqual(mixin.train_dataset_index, [0, 3])
        self.assertEqual(mixin.test_dataset_index, [1])
        self.assertNotIn(33, mixin.test_dataset.index)

    def test_preserves_legacy_participant_id_split(self):
        mixin = TrainerDataMixin()
        mixin.config = OmegaConf.create({
            "percent_test": 20,
            "train_data_percentage": 100,
            "train_multi_visit_only": False,
        })
        mixin.dataset = _TinyDataset([1, 21, 22, 100])
        mixin.subject_splits = None
        mixin.indexes_with_more_than_1_visit = []

        with patch("trainer_data.log_metrics"):
            mixin._build_dataset_views(mixin.config)

        self.assertEqual(mixin.train_dataset_index, [1, 2])
        self.assertEqual(mixin.test_dataset_index, [0, 3])

    def test_ragged_evaluation_does_not_disable_training_augmentation(self):
        mixin = TrainerDataMixin()
        mixin.config = OmegaConf.create({
            "percent_test": 20,
            "evaluation_split": "tuning",
            "train_data_percentage": 100,
            "train_multi_visit_only": False,
        })
        mixin.dataset = _AugmentationTrackingDataset([11, 22])
        mixin.dataset.modalities = torch.zeros((2, 2), dtype=torch.long)
        mixin.subject_splits = ["train", "tuning"]
        mixin.indexes_with_more_than_1_visit = [11, 22]
        mixin.visit_marking = 0

        with patch("trainer_data.log_metrics"):
            mixin._build_dataset_views(mixin.config)
        mixin.remove_aug_from_non_training()

        self.assertEqual(mixin.dataset.augmentation_chance, 0.1)
        self.assertEqual(mixin.dataset.Elis_augmentation_prob, 1.0)

        mixin.train_dataset[0]
        self.assertTrue(mixin.dataset.last_augment)
        mixin.test_dataset[0]
        self.assertFalse(mixin.dataset.last_augment)
        mixin.train_dataset_with_morethan1_visit[0]
        self.assertTrue(mixin.dataset.last_augment)
        mixin.test_dataset_with_morethan1_visit[0]
        self.assertFalse(mixin.dataset.last_augment)

    def test_resolves_configured_legacy_or_absent_visit_modality(self):
        modalities = torch.tensor([[1, 1, 2], [2, 2, 2]])
        mapping = {"a_DEXALoader": 1, "b_DEXALoader": 2}
        counts = TrainerDataMixin._training_modality_counts(modalities)
        self.assertEqual(TrainerDataMixin._resolve_visit_marking(mapping, counts), 2)
        self.assertEqual(
            TrainerDataMixin._resolve_visit_marking(mapping, counts, "a_DEXALoader"), 1
        )
        self.assertEqual(TrainerDataMixin._resolve_visit_marking({"event": 0}, counts), -1)
        with self.assertRaisesRegex(ValueError, "visit_modality"):
            TrainerDataMixin._resolve_visit_marking(mapping, counts, "missing")

    def test_visit_fallback_and_abundance_ignore_held_out_rows(self):
        modalities = torch.tensor([[1, 1, 0], [2, 2, 2]])
        mapping = {"a_DEXALoader": 1, "b_DEXALoader": 2}

        train_counts = TrainerDataMixin._training_modality_counts(
            modalities, ["train", "held_out"]
        )
        legacy_counts = TrainerDataMixin._training_modality_counts(modalities)

        self.assertEqual(TrainerDataMixin._resolve_visit_marking(mapping, train_counts), 1)
        self.assertEqual(TrainerDataMixin._resolve_visit_marking(mapping, legacy_counts), 2)
        self.assertEqual(train_counts.tolist(), [1, 2, 0])

    def test_correlation_mask_can_be_explicitly_disabled(self):
        neutral = _load_correlation_mask(None, 2)
        self.assertIsNone(neutral)

        with TemporaryDirectory() as directory:
            path = f"{directory}/mask.pt"
            expected = torch.eye(3, dtype=torch.bool)
            torch.save(expected, path)
            self.assertTrue(torch.equal(_load_correlation_mask(path, 2), expected))

    def test_generic_modality_subset_falls_back_to_uniform_sampling(self):
        dataset = CustomDataset.__new__(CustomDataset)
        dataset.number_of_modalities = 2
        dataset.mask_modality_val = 2
        dataset.visit_marking = -1
        dataset.modality_name_to_number = {"diagnosis": 0, "lab": 1}
        dataset.modality_abundance = {"diagnosis": 0, "lab": 0}
        dataset.diet_modality_names = []
        dataset.config = SimpleNamespace(
            random_modality_subset_fraction=0.5,
            chance_to_chose_romoval_of_modalities_at_dist=1,
        )
        inputs = (
            torch.tensor([1, 2, 0]),
            torch.tensor([0.0, 0.0, 0.0]),
            torch.tensor([0, 1, 2]),
            torch.zeros((3, 7), dtype=torch.long),
        )

        with patch("dataset.torch.rand", return_value=torch.tensor(0.5)), patch(
                "dataset.np.random.normal", return_value=[0, 0]):
            _, _, modalities, _ = dataset.random_modality_subset_and_pad(*inputs)

        self.assertEqual((modalities != 2).sum().item(), 1)

    def test_modality_subset_is_a_noop_when_only_the_visit_modality_exists(self):
        dataset = CustomDataset.__new__(CustomDataset)
        dataset.number_of_modalities = 1
        dataset.mask_modality_val = 1
        dataset.visit_marking = 0
        dataset.config = SimpleNamespace(random_modality_subset_fraction=0.5)
        inputs = (
            torch.tensor([1, 2]),
            torch.tensor([0.0, 0.0]),
            torch.tensor([0, 0]),
            torch.zeros((2, 7), dtype=torch.long),
        )

        outputs = dataset.random_modality_subset_and_pad(*inputs)

        for observed, expected in zip(outputs, inputs, strict=True):
            self.assertTrue(torch.equal(observed, expected))

    def test_model_supports_mimic_years_and_instance_loss_config(self):
        config = OmegaConf.create(default_config)
        config.add_age_gender_as_pe = False
        model = MultiModalTransformer(
            num_modalities=1,
            vocab_size=4,
            mask_modality_val=1,
            temporal_vocab_size=[8, 25, 61, 13, 324, 32, 2],
            max_seq_length=8,
            embed_dim=32,
            num_heads=1,
            config=config,
            num_layers=1,
            dropout=0.0,
            vals_per_modality={"event": [0]},
            modality_name_to_number={"event": 0},
            number_to_modality_name={0: "event"},
            cum_base_value_per_modality={0: 1},
            cat_cols=["event"],
        )

        self.assertEqual(tuple(model.year_positional_encoding.shape), (324, 4))
        self.assertTrue(torch.isfinite(model.year_positional_encoding[322]).all())

        model.eval()
        tokens = torch.tensor([[0, 1, 2]])
        continuous = torch.zeros_like(tokens, dtype=torch.float32)
        modalities = torch.zeros((1, 4), dtype=torch.long)
        times = torch.zeros((1, 4, 7), dtype=torch.long)
        with torch.no_grad():
            _, expected_embeddings = model(
                tokens,
                continuous,
                modalities,
                times,
                return_embeddings=True,
            )
            embeddings = model(
                tokens,
                continuous,
                modalities,
                times,
                embeddings_only=True,
            )
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                model(
                    tokens,
                    continuous,
                    modalities,
                    times,
                    return_embeddings=True,
                    embeddings_only=True,
                )
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                model(
                    tokens,
                    continuous,
                    modalities,
                    times,
                    embds_layers_to_return=[0],
                    embeddings_only=True,
                )
        self.assertTrue(torch.equal(embeddings, expected_embeddings))

        config.soft_labels = False
        config.add_extra_loss_for_top_logits_from_other_modalities = False
        config.add_mae_loss_on_continuous_metrics = False
        result = model.calculate_loss(
            torch.randn(1, 2, model.vocab_size, requires_grad=True),
            torch.zeros((1, 3)),
            torch.ones((1, 2), dtype=torch.long),
            torch.zeros((1, 3), dtype=torch.long),
            i_step=1,
        )
        self.assertTrue(torch.isfinite(result[0]))
        result[0].backward()


if __name__ == "__main__":
    unittest.main()
