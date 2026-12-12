# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import stat
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from healthformer_meds.bin_audit import numeric_bin_audit, write_numeric_bin_audit
from healthformer_meds.cli import _parser


def artifact(held_out_value=1000.0):
    train = [0.0, 0.0, 9.0, 10.0, 15.0, 19.0, 20.0, 28.0, 30.0]
    tuning = [-2.0, 1.0, 10.0, 14.0, 20.0, 29.0, 32.0]
    held_out = [held_out_value] * 3
    bin_ids = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    bin_ids += [0, 0, 1, 1, 2, 2, 2]
    bin_ids += [2, 2, 2]
    values = train + tuning + held_out
    return {
        "artifact_schema": "healthformer_meds.ragged.v1",
        "bins": {"lab": [0.0, 10.0, 20.0, 30.0]},
        "continuous_tokens": torch.tensor(values, dtype=torch.float32),
        "cum_base_value_per_modality": {0: 1},
        "modalities": torch.zeros(len(values), dtype=torch.long),
        "modality_name_to_number": {"lab": 0},
        "sequence_lengths": torch.tensor([len(train), len(tuning), len(held_out)]),
        "sequence_starts": torch.tensor([0, len(train), len(train) + len(tuning)]),
        "split": ["train", "tuning", "held_out"],
        "tokens": torch.tensor([value + 1 for value in bin_ids]),
    }


class NumericBinAuditTests(unittest.TestCase):
    def write_artifact(self, root, value=1000.0):
        path = Path(root) / "artifact.pt"
        torch.save(artifact(value), path)
        return path

    def test_fits_on_train_and_scores_exact_tuning_scopes(self):
        with TemporaryDirectory() as directory:
            report = numeric_bin_audit(self.write_artifact(directory))

        lab = report["modalities"]["lab"]
        self.assertEqual(
            [item["train_mean"] for item in lab["bins"]],
            [3.0, 44 / 3, 26.0],
        )
        self.assertEqual(
            [item["train_median"] for item in lab["bins"]],
            [0.0, 15.0, 28.0],
        )
        midpoint = lab["decoders"]["midpoint"]
        self.assertEqual(
            [
                midpoint[scope]["events"]
                for scope in ("all", "first", "interior", "last", "outer")
            ],
            [7, 2, 2, 3, 5],
        )
        self.assertAlmostEqual(midpoint["all"]["mae"], 33 / 7)
        self.assertAlmostEqual(midpoint["all"]["bias"], 11 / 7)
        self.assertAlmostEqual(
            lab["decoders"]["train_bin_mean"]["all"]["mae"],
            82 / 21,
        )
        self.assertAlmostEqual(
            lab["decoders"]["train_bin_median"]["all"]["mae"],
            22 / 7,
        )
        self.assertEqual(lab["tuning_below_first_edge"], 1)
        self.assertEqual(lab["tuning_above_last_edge"], 1)
        self.assertAlmostEqual(lab["outer_event_fraction"], 5 / 7)
        self.assertAlmostEqual(lab["outer_midpoint_absolute_error_fraction"], 27 / 33)
        self.assertFalse(report["privacy"]["held_out_used"])

    def test_held_out_values_do_not_change_results(self):
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            report_a = numeric_bin_audit(self.write_artifact(first, 1000.0))
            report_b = numeric_bin_audit(self.write_artifact(second, -1000.0))
        self.assertEqual(report_a["modalities"], report_b["modalities"])

    def test_reports_empty_training_bin_and_uses_midpoint_fallback(self):
        value = artifact()
        value["tokens"][3:6] = 1
        with TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.pt"
            torch.save(value, path)
            report = numeric_bin_audit(path)
        lab = report["modalities"]["lab"]
        self.assertEqual(lab["empty_train_bins"], [1])
        self.assertIsNone(lab["bins"][1]["train_mean"])
        self.assertEqual(
            lab["decoders"]["train_bin_mean"]["interior"],
            lab["decoders"]["midpoint"]["interior"],
        )

    def test_reports_unavailable_tuning_modality_without_failing(self):
        value = artifact()
        value["modalities"][9:16] = 1
        with TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.pt"
            torch.save(value, path)
            report = numeric_bin_audit(path)
        lab = report["modalities"]["lab"]
        self.assertEqual(lab["tuning_events"], 0)
        self.assertIsNone(lab["outer_event_fraction"])
        self.assertIsNone(lab["decoders"]["midpoint"]["all"]["mae"])

    def test_writes_private_deterministic_json_and_refuses_overwrite(self):
        with TemporaryDirectory() as directory:
            artifact_path = self.write_artifact(directory)
            output = Path(directory) / "audit.json"
            summary = write_numeric_bin_audit(artifact_path, output)
            report = json.loads(output.read_text())
            text = output.read_text()

            self.assertEqual(summary.numeric_modalities, 1)
            self.assertEqual(report["schema"], "healthformer_meds.numeric_bin_audit.v2")
            self.assertEqual(report["artifact"], str(artifact_path.resolve()))
            self.assertFalse(report["privacy"]["publication_safe"])
            self.assertNotIn('"subject_id"', text)
            self.assertNotIn('"index"', text)
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                write_numeric_bin_audit(artifact_path, output)

    def test_cli_exposes_numeric_bin_audit(self):
        args = _parser().parse_args(
            [
                "numeric-bin-audit",
                "--artifact",
                "artifact.pt",
                "--output",
                "audit.json",
            ]
        )
        self.assertEqual(args.command, "numeric-bin-audit")
        self.assertEqual(args.artifact, "artifact.pt")


if __name__ == "__main__":
    unittest.main()
