# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import datetime as dt
import stat
import unittest
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Subset

from dataset import collate_sequences
from healthformer_meds.evaluation import (
    BooleanLabel,
    LabeledAsOfDataset,
    export_frozen_representations,
    load_boolean_labels,
    write_binary_predictions,
    write_representations,
)

ORIGIN = dt.datetime(2000, 1, 1)  # noqa: DTZ001 - MEDS uses naive time


def artifact():
    return {
        "artifact_schema": "healthformer_meds.ragged.v1",
        "tokens": torch.tensor([10, 11, 12, 13, 14, 20, 21]),
        "continuous_tokens": torch.zeros(7),
        "modalities": torch.zeros(7, dtype=torch.long),
        "time_expanded": torch.zeros((7, 7), dtype=torch.long),
        "event_time_us": torch.tensor([-1, 0, 1, 2, 3, -1, 0]),
        "sequence_starts": torch.tensor([0, 5]),
        "sequence_lengths": torch.tensor([5, 2]),
        "index": [101, 202],
        "split": ["train", "tuning"],
        "calendar_year_origin": 2000,
        "number_of_modalities": 1,
    }


def write_labels(root: Path, *, wrong_split=False, timestamp_type=None):
    timestamp_type = timestamp_type or pa.timestamp("us")
    rows = {
        "train": [(101, ORIGIN + dt.timedelta(microseconds=1), True)],
        "tuning": [(202, ORIGIN, False)],
    }
    if wrong_split:
        rows["tuning"] = [(101, ORIGIN, False)]
    for split, values in rows.items():
        path = root / split / "0.parquet"
        path.parent.mkdir(parents=True)
        table = pa.table(
            {
                "subject_id": pa.array([row[0] for row in values], type=pa.int64()),
                "prediction_time": pa.array(
                    [row[1] for row in values], type=timestamp_type
                ),
                "boolean_value": pa.array([row[2] for row in values], type=pa.bool_()),
                "integer_value": pa.array([None] * len(values), type=pa.int64()),
                "float_value": pa.array([None] * len(values), type=pa.float64()),
                "categorical_value": pa.array([None] * len(values), type=pa.string()),
            }
        )
        pq.write_table(table, path)


class EvaluationTests(unittest.TestCase):
    def test_loads_boolean_labels_and_checks_artifact_split(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_labels(root)
            labels = load_boolean_labels(root, artifact())
            self.assertEqual(
                [(row.subject_id, row.split, row.value) for row in labels],
                [(101, "train", True), (202, "tuning", False)],
            )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_labels(root, wrong_split=True)
            with self.assertRaisesRegex(ValueError, "split disagrees"):
                load_boolean_labels(root, artifact())

        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_labels(root, timestamp_type=pa.timestamp("ns"))
            with self.assertRaisesRegex(ValueError, "microsecond timestamp"):
                load_boolean_labels(root, artifact())

    def test_asof_cutoff_is_exact_and_inclusive(self):
        labels = [
            BooleanLabel(101, ORIGIN + dt.timedelta(microseconds=1), True, "train")
        ]
        dataset = LabeledAsOfDataset(artifact(), labels, max_events=10)
        row = dataset[0]
        metadata = dataset.metadata[0]

        self.assertEqual(row[0].tolist(), [10, 11, 12])
        self.assertEqual(metadata["history_events"], 3)
        self.assertEqual(metadata["last_query_gap_hours"], 0.0)
        self.assertFalse(metadata["truncated"])

        duplicate_time = artifact()
        duplicate_time["event_time_us"][3] = 1
        dataset = LabeledAsOfDataset(duplicate_time, labels, max_events=10)
        self.assertEqual(dataset[0][0].tolist(), [10, 11, 12, 13])

    def test_asof_view_refuses_silent_cohort_exclusions(self):
        missing = [BooleanLabel(999, ORIGIN, True, "train")]
        with self.assertRaisesRegex(ValueError, "every label subject"):
            LabeledAsOfDataset(artifact(), missing, max_events=10)

        sparse = artifact()
        sparse["event_time_us"] = sparse["event_time_us"].clone()
        sparse["event_time_us"][1:5] += 10
        too_early = [BooleanLabel(101, ORIGIN, True, "train")]
        with self.assertRaisesRegex(ValueError, "at least two events"):
            LabeledAsOfDataset(sparse, too_early, max_events=10)

        static_only = artifact()
        static_only["event_time_us"][:5] = -1
        with self.assertRaisesRegex(ValueError, "at least one timed event"):
            LabeledAsOfDataset(static_only, too_early, max_events=10)

        wrong_split = [BooleanLabel(101, ORIGIN, True, "tuning")]
        with self.assertRaisesRegex(ValueError, "split disagrees"):
            LabeledAsOfDataset(artifact(), wrong_split, max_events=10)

        unsorted = artifact()
        unsorted["event_time_us"] = unsorted["event_time_us"].clone()
        unsorted["event_time_us"][1:5] = torch.tensor([0, 2, 1, 3])
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            LabeledAsOfDataset(unsorted, too_early, max_events=10)

    def test_context_keeps_static_and_most_recent_events(self):
        labels = [
            BooleanLabel(101, ORIGIN + dt.timedelta(microseconds=3), True, "train")
        ]
        dataset = LabeledAsOfDataset(artifact(), labels, max_events=3)
        row = dataset[0]

        self.assertEqual(row[0].tolist(), [10, 13, 14])
        self.assertEqual(dataset.metadata[0]["history_events"], 5)
        self.assertTrue(dataset.metadata[0]["truncated"])

        crowded = artifact()
        crowded["event_time_us"] = torch.tensor([-1, -1, -1, 2, 3, -1, 0])
        with self.assertRaisesRegex(ValueError, "no context for a timed"):
            LabeledAsOfDataset(crowded, labels, max_events=3)

    def test_context_reserves_birth_event_for_age_encoding(self):
        anchored = artifact()
        anchored["modality_name_to_number"] = {"birth_event": 1}
        anchored["number_of_modalities"] = 2
        anchored["modalities"] = torch.tensor([0, 1, 0, 0, 0, 0, 0])
        labels = [
            BooleanLabel(101, ORIGIN + dt.timedelta(microseconds=3), True, "train")
        ]

        dataset = LabeledAsOfDataset(anchored, labels, max_events=3)

        self.assertEqual(dataset[0][0].tolist(), [10, 11, 14])
        self.assertTrue(dataset.metadata[0]["birth_anchor_reserved"])

    def test_representation_writer_preserves_float32(self):
        metadata = [
            {
                "subject_id": 101,
                "prediction_time": ORIGIN,
                "boolean_value": True,
                "split": "tuning",
                "history_events": 3,
                "retained_events": 3,
                "truncated": False,
                "last_query_gap_hours": 0.0,
            }
        ]
        with TemporaryDirectory() as directory:
            output = Path(directory) / "representations.parquet"
            write_representations(output, metadata, torch.tensor([[1.0, 2.0]]))
            table = pq.read_table(output)
            field = table.schema.field("representation").type
            self.assertTrue(pa.types.is_fixed_size_list(field))
            self.assertEqual(field.list_size, 2)
            self.assertEqual(field.value_type, pa.float32())
            self.assertEqual(
                table.schema.metadata[b"representation_mode"],
                b"released_no_sink_shifted_prefix_mean_v1",
            )
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                write_representations(output, metadata, torch.tensor([[1.0, 2.0]]))

    def test_exporter_rejects_unimplemented_sink_mode(self):
        class SinkModel(torch.nn.Module):
            config = SimpleNamespace(use_dedicated_sink_token=True)

        with self.assertRaisesRegex(ValueError, "dedicated sink"):
            export_frozen_representations(
                SinkModel(), [], [], device=torch.device("cpu")
            )

    def test_exporter_shifts_values_and_pools_nonpadding_history(self):
        class FakeModel(torch.nn.Module):
            config = SimpleNamespace(use_dedicated_sink_token=False)
            mask_modality_val = 1

            def forward(
                self,
                tokens,
                continuous,
                modalities,
                times,
                *,
                embeddings_only,
            ):
                self.inputs = (tokens, continuous, modalities, times)
                self.embeddings_only = embeddings_only
                return tokens.float().unsqueeze(-1)

        labels = [
            BooleanLabel(101, ORIGIN + dt.timedelta(microseconds=2), True, "train"),
            BooleanLabel(202, ORIGIN, False, "tuning"),
        ]
        dataset = LabeledAsOfDataset(artifact(), labels, max_events=10)
        loader = DataLoader(
            dataset,
            batch_size=2,
            collate_fn=partial(collate_sequences, modality_padding_value=1),
        )
        model = FakeModel()
        metadata, representations = export_frozen_representations(
            model, loader, dataset.metadata, device=torch.device("cpu")
        )

        self.assertEqual(model.inputs[0].tolist(), [[10, 11, 12], [20, 21, 0]])
        self.assertEqual(model.inputs[2][1].tolist(), [0, 0, 1, 1])
        self.assertTrue(model.embeddings_only)
        self.assertEqual(metadata[0]["subject_id"], 101)
        self.assertEqual(metadata[1]["subject_id"], 202)
        self.assertTrue(torch.equal(representations, torch.tensor([[11.0], [20.0]])))

        partial_loader = DataLoader(
            Subset(dataset, [0]),
            batch_size=1,
            collate_fn=partial(collate_sequences, modality_padding_value=1),
        )
        with self.assertRaisesRegex(ValueError, "exactly once"):
            export_frozen_representations(
                model,
                partial_loader,
                dataset.metadata,
                device=torch.device("cpu"),
            )

    def test_prediction_writer_uses_meds_evaluation_schema(self):
        labels = [BooleanLabel(101, ORIGIN, True, "tuning")]
        with TemporaryDirectory() as directory:
            output = Path(directory) / "predictions.parquet"
            write_binary_predictions(output, labels, [0.25])
            table = pq.read_table(output)
            self.assertEqual(
                table.column_names,
                [
                    "subject_id",
                    "prediction_time",
                    "boolean_value",
                    "predicted_boolean_value",
                    "predicted_boolean_probability",
                ],
            )
            self.assertEqual(
                table.schema.field("predicted_boolean_value").type, pa.bool_()
            )
            self.assertEqual(table["predicted_boolean_value"].null_count, 1)
            self.assertEqual(
                table.schema.field("predicted_boolean_probability").type, pa.float64()
            )

        with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
            write_binary_predictions("unused.parquet", labels, [1.5])


if __name__ == "__main__":
    unittest.main()
