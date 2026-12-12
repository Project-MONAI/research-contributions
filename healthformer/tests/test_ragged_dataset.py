# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import Dataset, DistributedSampler, Subset

from dataset import CustomDataset, collate_sequences
from samplers import ResumableBatchSampler
from trainer_checkpointing import TrainerCheckpointingMixin


class _IdentityDataset(Dataset):
    def __init__(self, participant_ids):
        self.index = participant_ids

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        return self.index[index]


class _CursorTrainer(TrainerCheckpointingMixin):
    TRAIN_CURSOR_CHECKPOINT_VERSION = 3

    def __init__(self, dataset):
        sampler = DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=False)
        self.cursor = ResumableBatchSampler(sampler, batch_size=1, drop_last=False)
        self.config = {"dataset_version": "fixture"}
        self.fabric = SimpleNamespace(world_size=1)
        self.epoch = 0
        self.current_batch_index = 0

    def _active_train_cursor(self):
        return self.cursor

    def _active_train_loader_key(self):
        return "train"

    def checkpoint_after_one_batch(self):
        self.cursor.mark_consumed(1)
        self.current_batch_index = 1
        return {
            "current_batch_index": 1,
            "train_cursor_state": self._active_train_cursor_checkpoint_state(),
        }


class ExactResumeIdentityTests(unittest.TestCase):
    def test_checkpoint_round_trip_restores_exact_same_subject_order(self):
        source = _CursorTrainer(_IdentityDataset([101, 202, 303]))
        stream = BytesIO()
        torch.save(source.checkpoint_after_one_batch(), stream)
        stream.seek(0)
        checkpoint = torch.load(stream, weights_only=True)
        target = _CursorTrainer(_IdentityDataset([101, 202, 303]))

        target._restore_active_train_cursor(checkpoint)

        self.assertEqual(target.current_batch_index, 1)
        self.assertEqual(list(target.cursor), [[1], [2]])

    def test_resume_rejects_equal_length_changed_or_reordered_subjects(self):
        checkpoint = _CursorTrainer(_IdentityDataset([101, 202, 303])).checkpoint_after_one_batch()
        for participant_ids in ([101, 202, 404], [303, 202, 101]):
            with self.subTest(participant_ids=participant_ids):
                target = _CursorTrainer(_IdentityDataset(participant_ids))
                with self.assertRaisesRegex(RuntimeError, "dataset_participant_ids") as raised:
                    target._validate_active_train_cursor_checkpoint_state(checkpoint)
                self.assertNotIn("101", str(raised.exception))
                self.assertNotIn("202", str(raised.exception))
                self.assertEqual(target.current_batch_index, 0)
                self.assertEqual(target.cursor.next_batch_index, 0)

    def test_resume_rejects_equal_length_changed_subset_with_duplicate_ids(self):
        backing = _IdentityDataset([101, 101, 202])
        source = _CursorTrainer(Subset(backing, [0, 2]))
        target = _CursorTrainer(Subset(backing, [1, 2]))

        with self.assertRaisesRegex(RuntimeError, "dataset_view_indices"):
            target._validate_active_train_cursor_checkpoint_state(source.checkpoint_after_one_batch())

    def test_resume_rejects_changed_backing_order_outside_subset(self):
        source = _CursorTrainer(Subset(_IdentityDataset([101, 202, 303]), [0]))
        target = _CursorTrainer(Subset(_IdentityDataset([101, 303, 202]), [0]))

        with self.assertRaisesRegex(RuntimeError, "backing_participant_ids"):
            target._validate_active_train_cursor_checkpoint_state(source.checkpoint_after_one_batch())

    def test_resume_rejects_previous_identity_format(self):
        checkpoint = _CursorTrainer(_IdentityDataset([101, 202])).checkpoint_after_one_batch()
        checkpoint["train_cursor_state"]["version"] = 2
        target = _CursorTrainer(_IdentityDataset([101, 202]))

        with self.assertRaisesRegex(RuntimeError, "Unsupported train cursor checkpoint version 2"):
            target._validate_active_train_cursor_checkpoint_state(checkpoint)

    def test_exact_identity_distinguishes_integer_boundaries_and_large_values(self):
        identities = [
            ResumableBatchSampler._build_dataset_identity(_IdentityDataset(values))
            for values in ([1, 23], [12, 3], [-1, 23], [2**80, 23], [2**80 + 1, 23])
        ]
        for index, identity in enumerate(identities):
            for other in identities[index + 1:]:
                self.assertNotEqual(identity, other)

    def test_dataset_identity_rejects_non_integer_subject_ids(self):
        for values in ([True], [1.0], ["101"]):
            with self.subTest(values=values):
                with self.assertRaisesRegex(TypeError, "must be integers"):
                    _CursorTrainer(_IdentityDataset(values))


class RaggedDatasetTests(unittest.TestCase):
    @staticmethod
    def ragged_dataset():
        dataset = CustomDataset.__new__(CustomDataset)
        dataset.tokens = torch.tensor([10, 11, 12, 20, 21], dtype=torch.long)
        dataset.continuous_tokens = torch.tensor([1, 2, 3, 4, 5], dtype=torch.float32)
        dataset.modalities = torch.tensor([0, 1, 0, 1, 1], dtype=torch.long)
        dataset.time_expanded = torch.arange(35, dtype=torch.long).view(5, 7)
        dataset.sequence_starts = torch.tensor([0, 3], dtype=torch.long)
        dataset.sequence_lengths = torch.tensor([3, 2], dtype=torch.long)
        dataset.index = [101, 202]
        dataset.is_ragged = True
        dataset.augment_all = False
        dataset.config = SimpleNamespace(max_seq_length=3)
        dataset.mask_modality_val = 2
        return dataset

    def test_slices_subjects_from_flat_storage(self):
        dataset = self.ragged_dataset()

        first = dataset.get_subject(0, augment=False)
        second = dataset.get_subject(1, augment=False)

        self.assertEqual(len(dataset), 2)
        self.assertEqual(first[0].tolist(), [10, 11, 12])
        self.assertEqual(first[3].shape, (3, 7))
        self.assertEqual(first[4], 101)
        self.assertEqual(second[0].tolist(), [20, 21])
        self.assertEqual(second[2].dtype, torch.int32)
        self.assertEqual(second[4], 202)

    def test_keeps_earliest_events_without_changing_ragged_storage(self):
        dataset = self.ragged_dataset()
        dataset.config.max_seq_length = 2

        sample = dataset.get_subject(0, augment=False)

        self.assertEqual(sample[0].tolist(), [10, 11])
        self.assertEqual(len(dataset.tokens), 5)

    def test_collates_only_to_the_longest_subject_in_the_batch(self):
        dataset = self.ragged_dataset()

        tokens, continuous, modalities, calendar, index = collate_sequences(
            [dataset[0], dataset[1]],
            modality_padding_value=dataset.mask_modality_val,
        )

        self.assertEqual(tokens.tolist(), [[10, 11, 12], [20, 21, 0]])
        self.assertEqual(continuous.tolist(), [[1, 2, 3], [4, 5, 0]])
        self.assertEqual(modalities.tolist(), [[0, 1, 0], [1, 1, 2]])
        self.assertEqual(tuple(calendar.shape), (2, 3, 7))
        self.assertTrue(torch.equal(calendar[1, 2], torch.zeros(7, dtype=torch.long)))
        self.assertEqual(index.tolist(), [101, 202])

    def test_dense_rows_keep_the_existing_retrieval_contract(self):
        dataset = self.ragged_dataset()
        dataset.config.max_seq_length = 2
        dataset.tokens = torch.tensor([[10, 11, 0], [20, 21, 0]])
        dataset.continuous_tokens = torch.tensor([[1, 2, 0], [4, 5, 0]], dtype=torch.float32)
        dataset.modalities = torch.tensor([[0, 1, 2], [1, 1, 2]])
        dataset.time_expanded = torch.zeros((2, 3, 7), dtype=torch.long)
        dataset.sequence_starts = None
        dataset.sequence_lengths = None
        dataset.is_ragged = False

        sample = dataset.get_subject(1, augment=False)

        self.assertEqual(len(dataset), 2)
        self.assertEqual(sample[0].tolist(), [20, 21, 0])
        self.assertEqual(sample[2].tolist(), [1, 1, 2])
        self.assertEqual(sample[4], 202)

    def test_rejects_synthetic_interpolation_for_ragged_storage(self):
        dataset = self.ragged_dataset()

        with self.assertRaisesRegex(ValueError, "not supported for ragged"):
            dataset.augment_with_synthetic_interpolation(dataset)

    def test_numeric_noise_stays_inside_its_modality_vocabulary(self):
        dataset = CustomDataset.__new__(CustomDataset)
        dataset.modality_name_to_number = {"measurement": 0}
        dataset.modality_ranges = {0: (1, 3)}
        # Token 3 is the first token of the next MEDS modality, not a valid bin.
        dataset.cum_base_value_per_modality = {0: 1}
        dataset.bins = {"measurement": [0.0, 1.0, 2.0]}
        dataset.cat_cols = []
        dataset.augmentation_rate = 1.0
        tokens = torch.tensor([2])
        continuous = torch.tensor([1.5])
        modalities = torch.tensor([0])

        with patch("dataset.torch.randint", return_value=torch.tensor([2])):
            augmented, _ = dataset.augment_noise_new(modalities, tokens, continuous)

        self.assertEqual(augmented.tolist(), [2])

    def test_zero_numeric_noise_rate_is_a_no_op(self):
        dataset = CustomDataset.__new__(CustomDataset)
        dataset.modality_name_to_number = {"measurement": 0}
        dataset.modality_ranges = {0: (1, 2)}
        dataset.cum_base_value_per_modality = {0: 1}
        dataset.bins = {"measurement": [0.0, 1.0, 2.0]}
        dataset.cat_cols = []
        dataset.augmentation_rate = 0.0
        tokens = torch.tensor([1, 2])
        continuous = torch.tensor([0.25, 1.75])
        modalities = torch.tensor([0, 0])

        with patch("dataset.torch.normal") as normal:
            augmented_tokens, augmented_continuous = dataset.augment_noise_new(
                modalities, tokens.clone(), continuous.clone()
            )

        self.assertTrue(torch.equal(augmented_tokens, tokens))
        self.assertTrue(torch.equal(augmented_continuous, continuous))
        normal.assert_not_called()

    def test_numeric_noise_resamples_only_selected_events(self):
        dataset = CustomDataset.__new__(CustomDataset)
        dataset.modality_name_to_number = {"measurement": 0, "diagnosis": 1}
        dataset.modality_ranges = {0: (10, 12), 1: (20, 20)}
        dataset.cum_base_value_per_modality = {0: 10, 1: 20}
        dataset.bins = {"measurement": [0.0, 10.0, 20.0, 30.0]}
        dataset.cat_cols = ["diagnosis"]
        dataset.augmentation_rate = 0.5
        tokens = torch.tensor([10, 11, 12, 10, 20])
        continuous = torch.tensor([1.0, 11.0, 21.0, 2.0, 0.0])
        modalities = torch.tensor([0, 0, 0, 0, 1])

        with (
            patch(
                "dataset.torch.randperm", return_value=torch.tensor([1, 3, 0, 2])
            ),
            patch("dataset.torch.rand", return_value=torch.tensor([1.0])),
            patch("dataset.torch.randint", return_value=torch.tensor([1, 0])),
            patch(
                "dataset.torch.normal", return_value=torch.tensor([25.0, 5.0])
            ) as normal,
        ):
            augmented_tokens, augmented_continuous = dataset.augment_noise_new(
                modalities, tokens.clone(), continuous.clone()
            )

        self.assertEqual(augmented_tokens.tolist(), [10, 12, 12, 10, 20])
        self.assertEqual(augmented_continuous.tolist(), [1.0, 25.0, 21.0, 5.0, 0.0])
        self.assertTrue(
            torch.equal(normal.call_args.kwargs["mean"], torch.tensor([25.0, 5.0]))
        )
        self.assertTrue(
            torch.allclose(
                normal.call_args.kwargs["std"], torch.tensor([10.0 / 6, 10.0 / 6])
            )
        )


if __name__ == "__main__":
    unittest.main()
