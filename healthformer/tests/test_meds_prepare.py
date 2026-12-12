# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import unittest
from array import array
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from config import config as default_config
from dataset import (
    CustomDataset,
    _build_modality_ranges_from_offsets,
    collate_sequences,
)
from healthformer_meds.cli import _parser
from healthformer_meds.prepare import (
    PreparationError,
    _fit_numeric_modality,
    _mean_and_population_sd,
    fit_tokenizer,
    inspect_dataset,
    prepare,
)
from model import MultiModalTransformer


def event(subject_id, time, code, numeric_value=None):
    return {
        "subject_id": subject_id,
        "time": time,
        "code": code,
        "numeric_value": numeric_value,
    }


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name) / "meds"
        (self.root / "data").mkdir(parents=True)
        (self.root / "metadata").mkdir()
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {"subject_id": 2001, "split": "train"},
                    {"subject_id": 2002, "split": "tuning"},
                    {"subject_id": 2003, "split": "held_out"},
                ]
            ),
            self.root / "metadata" / "subject_splits.parquet",
        )
        self.adapter = Path(__file__).parents[1] / "docs/examples/meds_mapping.json"

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def rows():
        same_time = datetime(  # - MEDS uses naive time
            2024, 2, 29, 23, 59, 58, 123456
        )
        return [
            event(2001, same_time, "LAB//GLUCOSE//mg/dL", 100.0),
            event(2001, None, "GENDER//M"),
            event(2001, datetime(1980, 5, 6), "MEDS_BIRTH"),
            event(2001, same_time, "LAB//GLUCOSE//mg/dL", 200.0),
            event(2001, same_time, "DIAGNOSIS//A"),
            event(2002, None, "GENDER//F"),
            event(2002, datetime(1990, 1, 2), "MEDS_BIRTH"),
            event(2002, datetime(2025, 1, 1), "ENCOUNTER//B"),
            event(2002, datetime(2025, 1, 1), "DIAGNOSIS//UNSEEN"),
            event(2002, datetime(2025, 1, 1), "LAB//GLUCOSE//mg/dL", 150.0),
            event(2003, None, "GENDER//F"),
            event(2003, datetime(1970, 3, 4), "MEDS_BIRTH"),
            event(2003, datetime(2026, 1, 1), "LAB//GLUCOSE//mg/dL", 500.0),
            event(2003, datetime(2026, 1, 1), "UNMAPPED"),
        ]

    def write_rows(self, rows=None):
        pq.write_table(
            pa.Table.from_pylist(rows or self.rows()),
            self.root / "data" / "mixed_splits.parquet",
        )

    def run_prepare(self, rows=None, name="artifact.pt", **kwargs):
        self.write_rows(rows)
        output = self.root / name
        summary = prepare(self.root, self.adapter, output, **kwargs)
        return torch.load(output, weights_only=False, mmap=True), summary

    @staticmethod
    def ragged_dataset(artifact):
        augmentation_config = SimpleNamespace(
            random_modality_subset_chance=0,
            random_modality_exclusion_chance=0,
            chance_to_remove_time_series_data=0,
        )
        return CustomDataset(
            artifact["tokens"],
            artifact["continuous_tokens"],
            artifact["bins"],
            artifact["modalities"],
            artifact["time_expanded"],
            artifact["base_value_per_modality"],
            artifact["cum_base_value_per_modality"],
            artifact["modality_name_to_number"],
            artifact["number_to_modality_name"],
            artifact["vals_per_modality"],
            artifact["vocab_size"],
            artifact["temporal_vocab_size"],
            artifact["time_dim_order"],
            artifact["number_of_modalities"],
            _build_modality_ranges_from_offsets(
                artifact["cum_base_value_per_modality"], artifact["vocab_size"]
            ),
            artifact["cat_cols"],
            artifact["index"],
            {},
            {},
            [],
            -1,
            augment_all=False,
            config=augmentation_config,
            sequence_starts=artifact["sequence_starts"],
            sequence_lengths=artifact["sequence_lengths"],
        )

    def ragged_batch(self):
        artifact, _ = self.run_prepare()
        dataset = self.ragged_dataset(artifact)
        loader = DataLoader(
            dataset,
            batch_size=len(dataset),
            collate_fn=partial(
                collate_sequences,
                modality_padding_value=artifact["number_of_modalities"],
            ),
        )
        return artifact, dataset, next(iter(loader))

    def test_builds_the_ragged_artifact_contract(self):
        artifact, summary = self.run_prepare()

        self.assertEqual(artifact["artifact_schema"], "healthformer_meds.ragged.v1")
        self.assertEqual(artifact["index"], [2001, 2002, 2003])
        self.assertEqual(artifact["split"], ["train", "tuning", "held_out"])
        self.assertEqual(artifact["sequence_starts"].tolist(), [0, 5, 10])
        self.assertEqual(artifact["sequence_lengths"].tolist(), [5, 5, 2])
        self.assertEqual(tuple(artifact["tokens"].shape), (12,))
        self.assertEqual(tuple(artifact["time_expanded"].shape), (12, 7))
        self.assertEqual(artifact["event_time_us"].dtype, torch.int64)
        self.assertEqual(tuple(artifact["event_time_us"].shape), (12,))
        self.assertEqual(
            artifact["tokens"].numel(), int(artifact["sequence_lengths"].sum())
        )
        self.assertEqual(
            artifact["time_dim_order"],
            ["day_of_week", "hour", "minute", "month", "year", "day_of_month", "sleep"],
        )
        self.assertEqual(artifact["temporal_vocab_size"], [8, 25, 61, 13, 147, 32, 2])

        names = artifact["number_to_modality_name"]
        first_row_names = [
            names[number] for number in artifact["modalities"][:5].tolist()
        ]
        self.assertEqual(
            first_row_names,
            ["gender_at_birth", "birth_event", "diagnosis", "glucose", "glucose"],
        )
        self.assertEqual(
            artifact["time_expanded"][2].tolist(), [3, 23, 59, 1, 144, 28, 0]
        )
        self.assertEqual(artifact["event_time_us"][[0, 5, 10]].tolist(), [-1, -1, -1])
        exact_time = self.rows()[0]["time"]
        origin = datetime(1880, 1, 1)  # - MEDS uses naive time
        elapsed = exact_time - origin
        expected_time_us = (
            elapsed.days * 24 * 60 * 60 + elapsed.seconds
        ) * 1_000_000 + elapsed.microseconds
        self.assertEqual(artifact["event_time_us"][2].item(), expected_time_us)

        gender = artifact["modality_name_to_number"]["gender_at_birth"]
        gender_offset = artifact["cum_base_value_per_modality"][gender]
        self.assertEqual(artifact["tokens"][0].item(), gender_offset + 2)
        self.assertEqual(artifact["tokens"][5].item(), gender_offset + 1)

        diagnosis = artifact["modality_name_to_number"]["diagnosis"]
        diagnosis_offset = artifact["cum_base_value_per_modality"][diagnosis]
        self.assertEqual(artifact["tokens"][7].item(), diagnosis_offset)
        glucose = artifact["modality_name_to_number"]["glucose"]
        glucose_offset = artifact["cum_base_value_per_modality"][glucose]
        self.assertEqual(artifact["bins"]["glucose"], [100.0, 149.5, 199.0])
        self.assertEqual(artifact["tokens"][9].item(), glucose_offset + 1)
        self.assertEqual(artifact["continuous_tokens"][4].item(), 199.0)

        self.assertEqual(summary.subjects, 3)
        self.assertEqual(summary.events, 12)
        self.assertEqual(summary.unmatched_events, 1)
        self.assertEqual(summary.removed_numeric_outlier_events, 1)
        self.assertEqual(summary.clipped_numeric_events, 0)
        self.assertEqual(summary.capped_numeric_events, 1)
        self.assertEqual(artifact["vocab_size"], 11)
        self.assertLess(int(artifact["tokens"].max()), artifact["vocab_size"])
        self.assertLess(
            int(artifact["modalities"].max()), artifact["number_of_modalities"]
        )

    def test_mmap_artifact_loads_as_a_ragged_batch(self):
        artifact, dataset, batch = self.ragged_batch()
        tokens, continuous, modalities, time_expanded, participant_ids = batch

        self.assertTrue(dataset.is_ragged)
        self.assertEqual(tuple(tokens.shape), (3, 5))
        self.assertEqual(tuple(continuous.shape), (3, 5))
        self.assertEqual(tuple(modalities.shape), (3, 5))
        self.assertEqual(tuple(time_expanded.shape), (3, 5, 7))
        self.assertEqual(participant_ids.tolist(), artifact["index"])
        self.assertEqual(modalities[2, 2:].tolist(), [5, 5, 5])
        self.assertEqual(tokens[2, 2:].tolist(), [0, 0, 0])

    def test_ragged_batch_supports_one_optimizer_step(self):
        artifact, _, batch = self.ragged_batch()
        tokens, continuous, modalities, time_expanded, _ = batch
        model_config = OmegaConf.create(default_config)
        model_config.add_age_gender_as_pe = False
        model_config.use_yoads_encoding_for_tokens = False
        model_config.temporal_positional_encodings = False
        model_config.soft_labels = False
        model_config.add_extra_loss_for_top_logits_from_other_modalities = False
        model_config.add_mae_loss_on_continuous_metrics = False

        ranges = _build_modality_ranges_from_offsets(
            artifact["cum_base_value_per_modality"], artifact["vocab_size"]
        )
        model = MultiModalTransformer(
            num_modalities=artifact["number_of_modalities"],
            vocab_size=artifact["vocab_size"],
            mask_modality_val=artifact["number_of_modalities"],
            temporal_vocab_size=artifact["temporal_vocab_size"],
            max_seq_length=tokens.shape[1],
            embed_dim=16,
            num_heads=1,
            config=model_config,
            num_layers=1,
            dropout=0,
            vals_per_modality=artifact["vals_per_modality"],
            modality_name_to_number=artifact["modality_name_to_number"],
            number_to_modality_name=artifact["number_to_modality_name"],
            cum_base_value_per_modality=artifact["cum_base_value_per_modality"],
            range_per_modality_num=ranges,
            cat_cols=artifact["cat_cols"],
            bins=artifact["bins"],
            temporal_positional_encodings=False,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
        before = [parameter.detach().clone() for parameter in model.parameters()]

        targets = tokens[:, 1:].long().contiguous()
        logits = model(
            tokens[:, :-1].long(),
            continuous,
            modalities,
            time_expanded,
        )
        loss = model.calculate_loss(
            logits,
            continuous,
            targets,
            modalities,
            i_step=1,
        )[0]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        self.assertTrue(any(gradient.count_nonzero() > 0 for gradient in gradients))
        optimizer.step()

        self.assertTrue(
            any(
                not torch.equal(old, parameter.detach())
                for old, parameter in zip(before, model.parameters())
            )
        )

    def test_fit_is_train_only_and_output_is_deterministic(self):
        first, _ = self.run_prepare(name="first.pt")
        self.run_prepare(list(reversed(self.rows())), "same.pt")
        self.assertEqual(
            (self.root / "first.pt").read_bytes(), (self.root / "same.pt").read_bytes()
        )
        first_tokenizer = self.root / "first-tokenizer.json"
        fit_tokenizer(self.root, self.adapter, first_tokenizer)
        changed = list(reversed(self.rows()))
        for row in changed:
            if row["subject_id"] != 2001 and row["code"] == "LAB//GLUCOSE//mg/dL":
                row["numeric_value"] = -9999.0
            if row["subject_id"] != 2001 and row["code"].startswith("DIAGNOSIS//"):
                row["code"] = "DIAGNOSIS//CHANGED"
        second, _ = self.run_prepare(changed, "second.pt")
        second_tokenizer = self.root / "second-tokenizer.json"
        fit_tokenizer(self.root, self.adapter, second_tokenizer)
        self.assertEqual(first_tokenizer.read_bytes(), second_tokenizer.read_bytes())

        for key in (
            "base_value_per_modality",
            "cum_base_value_per_modality",
            "modality_name_to_number",
            "vals_per_modality",
            "vocab_size",
            "bins",
        ):
            self.assertEqual(first[key], second[key])
        self.assertEqual(first["index"], second["index"])

    def test_tokenizer_manifest_is_golden_and_reusable(self):
        self.write_rows()
        scratch = self.root / "scratch"
        scratch.mkdir()
        tokenizer_path = self.root / "tokenizer.json"

        summary = fit_tokenizer(
            self.root,
            self.adapter,
            tokenizer_path,
            scratch_dir=scratch,
        )
        manifest = json.loads(tokenizer_path.read_text(encoding="utf-8"))

        self.assertEqual(
            {key: value for key, value in manifest.items() if key != "modalities"},
            {
                "schema": "healthformer_meds.tokenizer.v3",
                "adapter": {
                    "name": "example",
                    "contents": self.adapter.read_bytes().decode("utf-8"),
                },
                "source_train_split": "train",
                "numeric_bins": 20,
            },
        )
        self.assertEqual(
            [
                (item["name"], item["kind"], item.get("categories"), item.get("edges"))
                for item in manifest["modalities"]
            ],
            [
                ("birth_event", "categorical", ["MEDS_BIRTH"], None),
                ("diagnosis", "categorical", ["DIAGNOSIS//A"], None),
                ("encounter", "categorical", [], None),
                ("gender_at_birth", "categorical", ["0", "1"], None),
                ("glucose", "numeric", None, [100.0, 149.5, 199.0]),
            ],
        )
        glucose = manifest["modalities"][-1]
        self.assertEqual(
            glucose["transform"],
            {
                "mean": 150.0,
                "standard_deviation": 50.0,
                "percentile_99": 199.0,
                "training_events": 2,
                "removed_events": 0,
                "clipped_events": 0,
                "capped_events": 1,
            },
        )
        self.assertEqual(summary.vocabulary_size, 11)
        self.assertEqual(summary.scratch_bytes, 16)
        self.assertEqual(summary.removed_numeric_outlier_events, 0)
        self.assertEqual(summary.clipped_numeric_events, 0)
        self.assertEqual(summary.capped_numeric_events, 1)
        self.assertEqual(list(scratch.iterdir()), [])

        self.run_prepare(name="fitted_inline.pt")
        self.run_prepare(name="frozen.pt", tokenizer_path=tokenizer_path)
        self.assertEqual(
            (self.root / "fitted_inline.pt").read_bytes(),
            (self.root / "frozen.pt").read_bytes(),
        )

        with self.assertRaisesRegex(PreparationError, "cannot be used with"):
            prepare(
                self.root,
                self.adapter,
                self.root / "rejected.pt",
                tokenizer_path=tokenizer_path,
                numeric_bins=5,
                scratch_dir=scratch,
            )

        for previous_schema in ("healthformer_meds.tokenizer.v1", "healthformer_meds.tokenizer.v2"):
            with self.subTest(schema=previous_schema):
                manifest["schema"] = previous_schema
                tokenizer_path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaisesRegex(PreparationError, "tokenizer.v3"):
                    prepare(
                        self.root,
                        self.adapter,
                        self.root / "old-tokenizer.pt",
                        tokenizer_path=tokenizer_path,
                    )
        manifest["schema"] = "healthformer_meds.tokenizer.v3"
        manifest["modalities"][3]["categories"] = ["0"]
        tokenizer_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(PreparationError, "invalid tokenizer manifest"):
            prepare(
                self.root,
                self.adapter,
                self.root / "bad_gender.pt",
                tokenizer_path=tokenizer_path,
            )

    def test_fit_rejects_training_split_with_no_mapped_events(self):
        self.write_rows([event(2001, datetime(2024, 1, 1), "UNMAPPED")])
        with self.assertRaisesRegex(PreparationError, "mapped no training events"):
            fit_tokenizer(self.root, self.adapter, self.root / "tokenizer.json")

    def test_tokenizer_rejects_invalid_numeric_transforms(self):
        self.write_rows()
        tokenizer_path = self.root / "tokenizer.json"
        fit_tokenizer(self.root, self.adapter, tokenizer_path)
        original = json.loads(tokenizer_path.read_text(encoding="utf-8"))

        for name in (
            "missing",
            "extra",
            "nonfinite",
            "misordered",
            "too_many_bins",
        ):
            with self.subTest(name=name):
                manifest = json.loads(json.dumps(original))
                glucose = manifest["modalities"][-1]
                if name == "missing":
                    glucose.pop("transform")
                elif name == "extra":
                    glucose["transform"]["unknown"] = 1
                elif name == "nonfinite":
                    glucose["transform"]["mean"] = float("inf")
                elif name == "misordered":
                    glucose["transform"]["percentile_99"] = 1_000
                else:
                    manifest["numeric_bins"] = 1
                tokenizer_path.write_text(json.dumps(manifest), encoding="utf-8")

                with self.assertRaisesRegex(
                    PreparationError, "invalid tokenizer manifest"
                ):
                    prepare(
                        self.root,
                        self.adapter,
                        self.root / f"invalid-{name}.pt",
                        tokenizer_path=tokenizer_path,
                    )

    def test_numeric_fit_preserves_type7_and_constant_value_behavior(self):
        values_path = self.root / "values.f64"
        with values_path.open("wb") as handle:
            array("d", [-0.0, 0.0, 1.0, 1.0, 10.0]).tofile(handle)

        edges, transform = _fit_numeric_modality(np, values_path, 20)

        self.assertEqual((edges[0], edges[2]), (0.0, 1.0))
        self.assertAlmostEqual(edges[1], 1 / 3)
        self.assertAlmostEqual(edges[-1], 9.64)
        self.assertEqual(transform.capped_events, 1)
        self.assertIsNotNone(transform.apply(transform.remove_upper)[0])
        self.assertIsNone(
            transform.apply(np.nextafter(transform.remove_upper, np.inf))[0]
        )
        self.assertIsNotNone(transform.apply(transform.remove_lower)[0])
        self.assertIsNone(
            transform.apply(np.nextafter(transform.remove_lower, -np.inf))[0]
        )
        self.assertFalse(transform.apply(transform.clip_lower)[1])
        self.assertTrue(transform.apply(np.nextafter(transform.clip_lower, -np.inf))[1])
        self.assertFalse(transform.apply(transform.percentile_99)[2])
        self.assertTrue(
            transform.apply(np.nextafter(transform.percentile_99, np.inf))[2]
        )

        with values_path.open("wb") as handle:
            array("d", [3.0, 3.0]).tofile(handle)
        edges, transform = _fit_numeric_modality(np, values_path, 20)
        self.assertEqual(edges, (3.0, 3.0))
        self.assertEqual(transform.standard_deviation, 0.0)
        self.assertEqual(transform.apply(3.0), (3.0, False, False))
        self.assertIsNone(transform.apply(4.0)[0])

    def test_numeric_fit_removes_six_sd_outliers_then_clips_and_caps(self):
        values_path = self.root / "values.f64"
        with values_path.open("wb") as handle:
            array("d", [0.0] * 49 + [100.0]).tofile(handle)

        edges, transform = _fit_numeric_modality(np, values_path, 20)

        self.assertEqual(edges, (0.0, 0.0))
        self.assertEqual(transform.removed_events, 1)
        self.assertEqual(transform.clipped_events, 0)
        self.assertEqual(transform.capped_events, 0)

        with values_path.open("wb") as handle:
            array("d", [0.0] * 29 + [100.0]).tofile(handle)
        edges, transform = _fit_numeric_modality(np, values_path, 20)

        self.assertEqual(transform.removed_events, 0)
        self.assertEqual(transform.clipped_events, 1)
        self.assertEqual(transform.capped_events, 1)
        self.assertEqual(transform.apply(100.0)[1:], (True, True))
        self.assertEqual(edges[-1], transform.percentile_99)
        self.assertLess(transform.percentile_99, transform.clip_upper)

    def test_numeric_statistics_cross_chunk_boundaries(self):
        values = np.zeros(1_000_001, dtype=np.float64)
        values[-1] = 1.0

        mean, standard_deviation = _mean_and_population_sd(np, values)

        self.assertAlmostEqual(mean, 1 / len(values))
        self.assertAlmostEqual(
            standard_deviation,
            (1_000_000 / len(values) ** 2) ** 0.5,
        )

    def test_numeric_fit_pools_source_rules_after_conversion(self):
        document = json.loads(self.adapter.read_text(encoding="utf-8"))
        document["rules"].append(
            {
                "code": "LAB//GLUCOSE//alternate",
                "modality": "glucose",
                "kind": "numeric",
                "scale": 10,
            }
        )
        pooled_adapter = self.root / "pooled-adapter.json"
        pooled_adapter.write_text(json.dumps(document), encoding="utf-8")
        self.write_rows(
            [
                event(
                    2001,
                    datetime(2024, 1, 1),  # - MEDS uses naive time
                    "LAB//GLUCOSE//mg/dL",
                    100,
                ),
                event(
                    2001,
                    datetime(2024, 1, 2),  # - MEDS uses naive time
                    "LAB//GLUCOSE//alternate",
                    20,
                ),
                event(
                    2002,
                    datetime(2024, 1, 3),  # - MEDS uses naive time
                    "LAB//GLUCOSE//alternate",
                    30,
                ),
            ]
        )
        tokenizer_path = self.root / "pooled-tokenizer.json"

        fit_tokenizer(self.root, pooled_adapter, tokenizer_path)

        manifest = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        glucose = next(
            item for item in manifest["modalities"] if item["name"] == "glucose"
        )
        self.assertEqual(glucose["edges"], [100.0, 149.5, 199.0])
        self.assertEqual(glucose["transform"]["training_events"], 2)

    def test_frozen_numeric_transform_applies_to_every_split_and_counts_actions(self):
        rows = [
            event(2001, None, "GENDER//M"),
            event(2001, datetime(1980, 1, 1), "MEDS_BIRTH"),
            *[
                event(
                    2001,
                    datetime(2024, 1, 1),
                    "LAB//GLUCOSE//mg/dL",
                    value,
                )
                for value in [0.0] * 49 + [100.0]
            ],
            event(2002, None, "GENDER//F"),
            event(2002, datetime(1990, 1, 1), "MEDS_BIRTH"),
            event(2002, datetime(2025, 1, 1), "LAB//GLUCOSE//mg/dL", 50.0),
            event(2003, None, "GENDER//F"),
            event(2003, datetime(1970, 1, 1), "MEDS_BIRTH"),
            event(2003, datetime(2026, 1, 1), "LAB//GLUCOSE//mg/dL", 70.0),
            event(2003, datetime(2026, 1, 2), "LAB//GLUCOSE//mg/dL", 100.0),
        ]
        self.write_rows(rows)
        tokenizer_path = self.root / "tokenizer.json"
        fitted = fit_tokenizer(
            self.root,
            self.adapter,
            tokenizer_path,
            strict_numeric_values=True,
        )
        output = self.root / "transformed.pt"

        prepared = prepare(
            self.root,
            self.adapter,
            output,
            tokenizer_path=tokenizer_path,
            strict_numeric_values=True,
        )
        artifact = torch.load(output, weights_only=False, mmap=True)

        self.assertEqual(
            (
                fitted.removed_numeric_outlier_events,
                fitted.clipped_numeric_events,
                fitted.capped_numeric_events,
            ),
            (1, 0, 0),
        )
        self.assertEqual(
            (
                prepared.removed_numeric_outlier_events,
                prepared.clipped_numeric_events,
                prepared.capped_numeric_events,
            ),
            (2, 1, 2),
        )
        self.assertEqual(prepared.events, 57)
        self.assertEqual(artifact["sequence_lengths"].tolist(), [51, 3, 3])
        self.assertEqual(artifact["bins"]["glucose"], [0.0, 0.0])
        glucose = artifact["modality_name_to_number"]["glucose"]
        self.assertTrue(
            torch.equal(
                artifact["continuous_tokens"][artifact["modalities"] == glucose],
                torch.zeros(51),
            )
        )

    def test_inspect_reports_aggregates_and_counts_skipped_numeric_events(self):
        rows = self.rows() + [event(2002, datetime(2025, 1, 2), "LAB//GLUCOSE//mg/dL")]
        self.write_rows(rows)

        summary = inspect_dataset(self.root, self.adapter)

        self.assertEqual(
            summary.subjects_by_split, {"train": 1, "tuning": 1, "held_out": 1}
        )
        self.assertEqual(summary.scanned_events, 15)
        self.assertEqual(summary.mapped_events, 13)
        self.assertEqual(summary.unmatched_events, 1)
        self.assertEqual(summary.skipped_numeric_events, 1)
        self.assertEqual(
            summary.skipped_numeric_events_by_code,
            {"LAB//GLUCOSE//mg/dL": 1},
        )
        self.assertEqual(
            summary.mapped_events_by_split, {"train": 5, "tuning": 5, "held_out": 3}
        )
        self.assertEqual(summary.mapped_events_by_modality["glucose"], 4)
        self.assertEqual(summary.subjects_with_2_mapped_events, 3)
        self.assertEqual(
            summary.sequence_lengths, {"p50": 5, "p95": 5, "p99": 5, "max": 5}
        )
        self.assertEqual(summary.projected_dense_tensor_bytes, 3 * 5 * 84)
        self.assertEqual(summary.tokenizer_scratch_bytes, 16)
        self.assertEqual(
            (summary.timestamp_year_min, summary.timestamp_year_max), (1970, 2026)
        )

    def test_large_patient_time_gap_fails_safely_and_has_explicit_override(self):
        rows = [
            event(2001, datetime(2200, 3, 1), "DIAGNOSIS//LATE"),
            event(2001, None, "GENDER//M"),
            event(2001, datetime(2000, 2, 29), "DIAGNOSIS//EARLY"),
        ]
        self.write_rows(rows)
        message = "more than 200 years apart.*--allow-large-time-gaps"

        with self.assertRaisesRegex(PreparationError, message):
            inspect_dataset(self.root, self.adapter)

        tokenizer_path = self.root / "large-gap-tokenizer.json"
        with self.assertRaisesRegex(PreparationError, message):
            fit_tokenizer(self.root, self.adapter, tokenizer_path)
        self.assertFalse(tokenizer_path.exists())

        fit_tokenizer(
            self.root,
            self.adapter,
            tokenizer_path,
            allow_large_time_gaps=True,
        )
        output = self.root / "large-gap.pt"
        with self.assertRaisesRegex(PreparationError, message):
            prepare(
                self.root,
                self.adapter,
                output,
                tokenizer_path=tokenizer_path,
            )
        self.assertFalse(output.exists())

        summary = prepare(
            self.root,
            self.adapter,
            output,
            tokenizer_path=tokenizer_path,
            allow_large_time_gaps=True,
        )
        self.assertEqual(summary.events, 3)

    def test_time_gap_check_is_per_subject_and_ignores_unselected_events(self):
        rows = [
            event(2001, datetime(2200, 2, 28), "DIAGNOSIS//LATER"),
            event(2001, datetime(2000, 2, 29), "DIAGNOSIS//EARLIER"),
            event(2001, None, "GENDER//M"),
            event(2001, datetime(5000, 1, 1), "UNMAPPED"),
            event(2001, datetime(5000, 1, 2), "LAB//GLUCOSE//mg/dL"),
            event(2002, datetime(2500, 1, 1), "ENCOUNTER//A"),
            event(2002, datetime(2500, 1, 2), "ENCOUNTER//B"),
            event(2003, datetime(2000, 1, 1), "DIAGNOSIS//A"),
            event(2003, datetime(2150, 1, 1), "DIAGNOSIS//B"),
            event(2003, datetime(2300, 1, 1), "DIAGNOSIS//C"),
        ]
        self.write_rows(rows)

        inspection = inspect_dataset(self.root, self.adapter)
        tokenizer_path = self.root / "boundary-tokenizer.json"
        fit_tokenizer(self.root, self.adapter, tokenizer_path)
        summary = prepare(
            self.root,
            self.adapter,
            self.root / "boundary.pt",
            tokenizer_path=tokenizer_path,
        )

        self.assertEqual(inspection.skipped_numeric_events, 1)
        self.assertEqual(inspection.timestamp_year_max, 2500)
        self.assertEqual(summary.events, 8)

    def test_tuning_time_gap_does_not_block_train_only_tokenizer_fit(self):
        rows = [
            event(2001, datetime(2020, 1, 1), "DIAGNOSIS//A"),
            event(2001, datetime(2020, 1, 2), "DIAGNOSIS//B"),
            event(2002, datetime(2100, 1, 1), "ENCOUNTER//A"),
            event(2002, datetime(2401, 1, 1), "ENCOUNTER//B"),
        ]
        self.write_rows(rows)
        tokenizer_path = self.root / "train-only-tokenizer.json"

        fit_tokenizer(self.root, self.adapter, tokenizer_path)
        self.assertTrue(tokenizer_path.is_file())
        with self.assertRaisesRegex(PreparationError, "more than 200 years apart"):
            inspect_dataset(self.root, self.adapter)
        with self.assertRaisesRegex(PreparationError, "more than 200 years apart"):
            prepare(
                self.root,
                self.adapter,
                self.root / "tuning-gap.pt",
                tokenizer_path=tokenizer_path,
            )

    def test_time_gap_preflight_rejects_timezone_offsets(self):
        self.write_rows(
            [event(2001, datetime(2024, 1, 1, tzinfo=timezone.utc), "DIAGNOSIS//A")]
        )

        with self.assertRaisesRegex(PreparationError, "timezone offsets"):
            fit_tokenizer(self.root, self.adapter, self.root / "timezone.json")

    def test_missing_numeric_values_are_skipped_and_never_tokenized(self):
        rows = [row for row in self.rows() if row["subject_id"] == 2001]
        rows.extend(
            [
                event(2001, datetime(2024, 3, 1), "LAB//GLUCOSE//mg/dL"),
                event(
                    2001,
                    datetime(2024, 3, 2),
                    "LAB//GLUCOSE//mg/dL",
                    float("nan"),
                ),
            ]
        )
        rows.extend(row for row in self.rows() if row["subject_id"] == 2002)
        rows.append(
            event(
                2002,
                datetime(2025, 1, 2),
                "LAB//GLUCOSE//mg/dL",
                float("inf"),
            )
        )
        rows.extend(row for row in self.rows() if row["subject_id"] == 2003)
        rows.append(
            event(
                2003,
                datetime(2026, 1, 2),
                "LAB//GLUCOSE//mg/dL",
                float("-inf"),
            )
        )
        self.write_rows(rows)

        inspection = inspect_dataset(self.root, self.adapter)
        tokenizer_path = self.root / "tokenizer.json"
        fit = fit_tokenizer(self.root, self.adapter, tokenizer_path)
        output = self.root / "skipped.pt"
        prepared = prepare(self.root, self.adapter, output)
        artifact = torch.load(output, weights_only=False, mmap=True)

        self.assertEqual(inspection.skipped_numeric_events, 4)
        self.assertEqual(fit.skipped_numeric_events, 2)
        self.assertEqual(prepared.skipped_numeric_events, 4)
        self.assertEqual(prepared.removed_numeric_outlier_events, 1)
        self.assertEqual(prepared.events, 12)
        self.assertEqual(artifact["tokens"].numel(), 12)
        self.assertTrue(torch.isfinite(artifact["continuous_tokens"]).all())
        self.assertEqual(artifact["bins"]["glucose"], [100.0, 149.5, 199.0])
        self.assertEqual(fit.scratch_bytes, 16)

        with self.assertRaisesRegex(PreparationError, "finite number"):
            inspect_dataset(
                self.root,
                self.adapter,
                strict_numeric_values=True,
            )

        strict_tokenizer = self.root / "strict-tokenizer.json"
        with self.assertRaisesRegex(PreparationError, "finite number"):
            fit_tokenizer(
                self.root,
                self.adapter,
                strict_tokenizer,
                strict_numeric_values=True,
            )
        self.assertFalse(strict_tokenizer.exists())

        strict_artifact = self.root / "strict.pt"
        with self.assertRaisesRegex(PreparationError, "finite number"):
            prepare(
                self.root,
                self.adapter,
                strict_artifact,
                tokenizer_path=tokenizer_path,
                strict_numeric_values=True,
            )
        self.assertFalse(strict_artifact.exists())

    def test_out_of_range_values_use_existing_skip_policy(self):
        document = json.loads(self.adapter.read_text(encoding="utf-8"))
        glucose_rule = next(
            rule for rule in document["rules"] if rule.get("modality") == "glucose"
        )
        glucose_rule.update(valid_min=90, valid_max=250)
        bounded_adapter = self.root / "bounded-adapter.json"
        bounded_adapter.write_text(json.dumps(document), encoding="utf-8")

        rows = self.rows()
        rows.insert(5, event(2001, datetime(2024, 3, 1), "LAB//GLUCOSE//mg/dL", 500))
        self.write_rows(rows)
        inspection = inspect_dataset(self.root, bounded_adapter)
        tokenizer_path = self.root / "bounded-tokenizer.json"
        fit = fit_tokenizer(self.root, bounded_adapter, tokenizer_path)
        output = self.root / "bounded.pt"
        prepared = prepare(
            self.root, bounded_adapter, output, tokenizer_path=tokenizer_path
        )

        self.assertEqual(
            (
                inspection.skipped_numeric_events,
                fit.skipped_numeric_events,
                prepared.skipped_numeric_events,
            ),
            (2, 1, 2),
        )
        self.assertEqual(prepared.events, 12)
        with self.assertRaisesRegex(PreparationError, "above valid_max"):
            inspect_dataset(self.root, bounded_adapter, strict_numeric_values=True)

    def test_subject_with_only_missing_numeric_events_is_counted_as_short(self):
        rows = [row for row in self.rows() if row["subject_id"] == 2001]
        rows.append(event(2003, datetime(2026, 1, 1), "LAB//GLUCOSE//mg/dL"))

        artifact, summary = self.run_prepare(rows)

        self.assertEqual(artifact["index"], [2001])
        self.assertEqual(summary.skipped_numeric_events, 1)
        self.assertEqual(summary.dropped_short_subjects, 1)

    def test_non_numeric_adapter_errors_remain_fatal(self):
        rows = self.rows()
        for row in rows:
            if row["subject_id"] == 2002 and row["code"] == "LAB//GLUCOSE//mg/dL":
                row["time"] = None
        self.write_rows(rows)
        output = self.root / "invalid.pt"

        with self.assertRaisesRegex(PreparationError, "must have a timestamp"):
            prepare(self.root, self.adapter, output)

        self.assertFalse(output.exists())

    def test_cli_accepts_data_safety_overrides_for_every_command(self):
        parser = _parser()
        commands = (
            ["inspect", "--meds", "meds", "--adapter", "adapter.json"],
            [
                "tokenizer-fit",
                "--meds",
                "meds",
                "--adapter",
                "adapter.json",
                "--output",
                "tokenizer.json",
            ],
            [
                "prepare",
                "--meds",
                "meds",
                "--adapter",
                "adapter.json",
                "--output",
                "artifact.pt",
            ],
        )

        for command in commands:
            with self.subTest(command=command[0]):
                args = parser.parse_args(
                    [
                        *command,
                        "--strict-numeric-values",
                        "--allow-large-time-gaps",
                    ]
                )
                self.assertTrue(args.strict_numeric_values)
                self.assertTrue(args.allow_large_time_gaps)

    def test_tokenizer_rejects_changed_adapter_contents(self):
        self.write_rows()
        adapter_copy = self.root / "adapter.json"
        adapter_copy.write_bytes(self.adapter.read_bytes())
        tokenizer_path = self.root / "tokenizer.json"
        fit_tokenizer(self.root, adapter_copy, tokenizer_path)
        adapter_copy.write_text(
            adapter_copy.read_text(encoding="utf-8") + "\n", encoding="utf-8"
        )

        with self.assertRaisesRegex(PreparationError, "different adapter contents"):
            prepare(
                self.root,
                adapter_copy,
                self.root / "artifact.pt",
                tokenizer_path=tokenizer_path,
            )

    def test_tokenizer_rejects_changed_adapter_line_endings(self):
        self.write_rows()
        adapter_copy = self.root / "adapter.json"
        original_bytes = self.adapter.read_bytes().replace(b"\r\n", b"\n")
        adapter_copy.write_bytes(original_bytes)
        tokenizer_path = self.root / "tokenizer.json"
        fit_tokenizer(self.root, adapter_copy, tokenizer_path)
        adapter_copy.write_bytes(original_bytes.replace(b"\n", b"\r\n"))

        with self.assertRaisesRegex(PreparationError, "different adapter contents"):
            prepare(
                self.root,
                adapter_copy,
                self.root / "artifact.pt",
                tokenizer_path=tokenizer_path,
            )

    def test_coverage_rejects_reusable_legacy_cache_before_reading_sources(self):
        from healthformer_meds.medication_coverage import audit

        with self.assertRaisesRegex(ValueError, "omit counts_cache to recompute"):
            audit(
                self.root / "missing-meds",
                self.root / "missing-adapter.json",
                self.root / "missing-tokenizer.json",
                counts_cache=self.root / "old-cache.parquet",
            )

    def test_refuses_to_replace_an_existing_artifact_without_overwrite(self):
        _, _ = self.run_prepare()
        with self.assertRaisesRegex(PreparationError, "already exists"):
            prepare(self.root, self.adapter, self.root / "artifact.pt")

    def test_rejects_noncontiguous_subject_blocks(self):
        rows = [
            event(2001, datetime(2024, 1, 1), "DIAGNOSIS//A"),
            event(2002, datetime(2024, 1, 1), "ENCOUNTER//B"),
            event(2001, datetime(2024, 1, 2), "DIAGNOSIS//A"),
        ]
        self.write_rows(rows)
        output = self.root / "noncontiguous.pt"

        with self.assertRaisesRegex(PreparationError, "not contiguous"):
            prepare(self.root, self.adapter, output)

        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
