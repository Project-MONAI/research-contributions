# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command-line entry point for the minimal MEDS extension."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict

from .adapter import AdapterError


def _input_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--meds", required=True, help="MEDS dataset root")
    command.add_argument("--adapter", required=True, help="dataset adapter JSON")


def _split_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--train-split", default="train", help="source training split label"
    )
    command.add_argument(
        "--tuning-split", default="tuning", help="source tuning split label"
    )
    command.add_argument(
        "--held-out-split", default="held_out", help="source held-out split label"
    )


def _strict_numeric_argument(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--strict-numeric-values",
        action="store_true",
        help="fail instead of skipping missing, non-finite, or out-of-range numeric values",
    )


def _large_time_gap_argument(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--allow-large-time-gaps",
        action="store_true",
        help=(
            "allow adjacent mapped events more than 200 years apart; use only "
            "for intentional synthetic or non-human timelines"
        ),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m healthformer_meds")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser(
        "inspect", help="scan MEDS and print aggregate local dataset statistics"
    )
    _input_arguments(inspect)
    inspect.add_argument(
        "--calendar-year-origin", type=int, default=1880, help="year encoded as zero"
    )
    _split_arguments(inspect)
    _strict_numeric_argument(inspect)
    _large_time_gap_argument(inspect)

    fit = commands.add_parser(
        "tokenizer-fit", help="fit a train-only HealthFormer tokenizer manifest"
    )
    _input_arguments(fit)
    fit.add_argument("--output", required=True, help="output tokenizer JSON")
    fit.add_argument(
        "--numeric-bins",
        type=int,
        default=20,
        help="maximum quantile bins (default: 20)",
    )
    fit.add_argument(
        "--train-split", default="train", help="source training split label"
    )
    fit.add_argument("--scratch-dir", help="temporary numeric-value directory")
    fit.add_argument(
        "--overwrite", action="store_true", help="replace an existing output"
    )
    _strict_numeric_argument(fit)
    _large_time_gap_argument(fit)

    prepare = commands.add_parser(
        "prepare", help="convert standard MEDS Parquet into a HealthFormer .pt artifact"
    )
    _input_arguments(prepare)
    prepare.add_argument("--output", required=True, help="output .pt artifact")
    prepare.add_argument(
        "--numeric-bins",
        type=int,
        help="maximum quantile bins for inline fitting (default: 20)",
    )
    prepare.add_argument(
        "--calendar-year-origin", type=int, default=1880, help="year encoded as zero"
    )
    _split_arguments(prepare)
    prepare.add_argument(
        "--tokenizer",
        dest="tokenizer_path",
        help="fitted tokenizer JSON; skips inline fitting",
    )
    prepare.add_argument(
        "--scratch-dir", help="temporary numeric-value directory for inline fitting"
    )
    prepare.add_argument(
        "--overwrite", action="store_true", help="replace an existing output"
    )
    _strict_numeric_argument(prepare)
    _large_time_gap_argument(prepare)

    audit = commands.add_parser(
        "numeric-bin-audit",
        help="audit train-fitted numeric representatives on tuning data",
    )
    audit.add_argument("--artifact", required=True, help="prepared ragged .pt artifact")
    audit.add_argument("--output", required=True, help="protected aggregate audit JSON")
    audit.add_argument(
        "--overwrite", action="store_true", help="replace an existing output"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from .prepare import fit_tokenizer, inspect_dataset, prepare

    args = _parser().parse_args(argv)
    try:
        if args.command == "inspect":
            summary = inspect_dataset(
                args.meds,
                args.adapter,
                calendar_year_origin=args.calendar_year_origin,
                train_split=args.train_split,
                tuning_split=args.tuning_split,
                held_out_split=args.held_out_split,
                strict_numeric_values=args.strict_numeric_values,
                allow_large_time_gaps=args.allow_large_time_gaps,
            )
        elif args.command == "tokenizer-fit":
            summary = fit_tokenizer(
                args.meds,
                args.adapter,
                args.output,
                numeric_bins=args.numeric_bins,
                train_split=args.train_split,
                scratch_dir=args.scratch_dir,
                strict_numeric_values=args.strict_numeric_values,
                allow_large_time_gaps=args.allow_large_time_gaps,
                overwrite=args.overwrite,
            )
        elif args.command == "prepare":
            summary = prepare(
                args.meds,
                args.adapter,
                args.output,
                numeric_bins=args.numeric_bins,
                calendar_year_origin=args.calendar_year_origin,
                train_split=args.train_split,
                tuning_split=args.tuning_split,
                held_out_split=args.held_out_split,
                tokenizer_path=args.tokenizer_path,
                scratch_dir=args.scratch_dir,
                strict_numeric_values=args.strict_numeric_values,
                allow_large_time_gaps=args.allow_large_time_gaps,
                overwrite=args.overwrite,
            )
        elif args.command == "numeric-bin-audit":
            from .bin_audit import write_numeric_bin_audit

            summary = write_numeric_bin_audit(
                args.artifact,
                args.output,
                overwrite=args.overwrite,
            )
        else:
            raise AssertionError("unreachable command")
    except (AdapterError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(json.dumps(asdict(summary), indent=2, sort_keys=True))
    return 0
