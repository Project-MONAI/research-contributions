# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit midpoint reconstruction error in a prepared HealthFormer artifact."""

from __future__ import annotations

import json
import os
import pickle
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

AUDIT_SCHEMA = "healthformer_meds.numeric_bin_audit.v2"


@dataclass(frozen=True, slots=True)
class NumericBinAuditSummary:
    """Aggregate result returned by :func:`write_numeric_bin_audit`."""

    output: str
    numeric_modalities: int
    train_numeric_events: int
    tuning_numeric_events: int


def _metrics(
    values: np.ndarray,
    bin_ids: np.ndarray,
    representatives: np.ndarray,
    selected: np.ndarray,
) -> dict[str, float | int | None]:
    count = int(np.count_nonzero(selected))
    if count == 0:
        return {
            "events": 0,
            "bias": None,
            "mae": None,
        }
    errors = representatives[bin_ids[selected]] - values[selected]
    return {
        "events": count,
        "bias": float(np.mean(errors, dtype=np.float64)),
        "mae": float(np.mean(np.abs(errors), dtype=np.float64)),
    }


def _audit_modality(
    values: np.ndarray,
    bin_ids: np.ndarray,
    event_splits: np.ndarray,
    edges: np.ndarray,
) -> dict[str, Any]:
    bin_count = len(edges) - 1
    train = event_splits == 0
    tuning = event_splits == 1
    if np.any(bin_ids < 0) or np.any(bin_ids >= bin_count):
        raise ValueError("numeric token falls outside its modality bin range")
    if not np.all(np.isfinite(values)):
        raise ValueError("numeric modality contains a non-finite continuous value")

    midpoints = (edges[:-1] + edges[1:]) / 2
    means = midpoints.copy()
    medians = midpoints.copy()
    empty_train_bins: list[int] = []
    bins: list[dict[str, Any]] = []
    # Group train values by bin once. A stable sort keeps each bin's values in
    # their original order, so per-bin statistics match a boolean-mask selection.
    train_bin_ids = bin_ids[train]
    order = np.argsort(train_bin_ids, kind="stable")
    train_values_by_bin = values[train][order]
    bin_starts = np.searchsorted(train_bin_ids[order], np.arange(bin_count + 1))
    tuning_counts = np.bincount(bin_ids[tuning], minlength=bin_count)
    for bin_id in range(bin_count):
        train_values = train_values_by_bin[bin_starts[bin_id] : bin_starts[bin_id + 1]]
        if len(train_values):
            means[bin_id] = float(np.mean(train_values, dtype=np.float64))
            medians[bin_id] = float(np.median(train_values))
            train_mean: float | None = float(means[bin_id])
            train_median: float | None = float(medians[bin_id])
        else:
            empty_train_bins.append(bin_id)
            train_mean = train_median = None
        bins.append(
            {
                "bin": bin_id,
                "left": float(edges[bin_id]),
                "right": float(edges[bin_id + 1]),
                "width": float(edges[bin_id + 1] - edges[bin_id]),
                "midpoint": float(midpoints[bin_id]),
                "train_mean": train_mean,
                "train_median": train_median,
                "train_events": len(train_values),
                "tuning_events": int(tuning_counts[bin_id]),
            }
        )

    tuning_values = values[tuning]
    tuning_bins = bin_ids[tuning]
    first = tuning_bins == 0
    last = tuning_bins == bin_count - 1
    outer = first | last
    scopes = {
        "all": np.ones(len(tuning_values), dtype=bool),
        "first": first,
        "interior": ~outer,
        "last": last,
        "outer": outer,
    }
    edge_means = midpoints.copy()
    edge_medians = midpoints.copy()
    edge_ids = np.unique(np.array([0, bin_count - 1]))
    edge_means[edge_ids] = means[edge_ids]
    edge_medians[edge_ids] = medians[edge_ids]
    representatives = {
        "midpoint": midpoints,
        "outer_train_mean": edge_means,
        "outer_train_median": edge_medians,
        "train_bin_mean": means,
        "train_bin_median": medians,
    }
    decoder_metrics = {
        decoder: {
            scope: _metrics(tuning_values, tuning_bins, reps, selected)
            for scope, selected in scopes.items()
        }
        for decoder, reps in representatives.items()
    }

    midpoint_errors = np.abs(midpoints[tuning_bins] - tuning_values)
    total_error = float(np.sum(midpoint_errors, dtype=np.float64))
    outer_error = float(np.sum(midpoint_errors[outer], dtype=np.float64))
    endpoint_type = values.dtype
    lower = np.asarray(edges[0], dtype=endpoint_type).item()
    upper = np.asarray(edges[-1], dtype=endpoint_type).item()
    return {
        "bins": bins,
        "decoders": decoder_metrics,
        "effective_bins": bin_count,
        "empty_train_bins": empty_train_bins,
        "outer_event_fraction": float(np.mean(outer)) if len(outer) else None,
        "outer_midpoint_absolute_error_fraction": (
            outer_error / total_error if total_error else None
        ),
        "train_events": int(np.count_nonzero(train)),
        "tuning_above_last_edge": int(np.count_nonzero(tuning_values > upper)),
        "tuning_below_first_edge": int(np.count_nonzero(tuning_values < lower)),
        "tuning_events": len(tuning_values),
    }


def numeric_bin_audit(artifact_path: str | Path) -> dict[str, Any]:
    """Fit bin representatives on train and score reconstruction on tuning.

    This is an oracle-bin quantization diagnostic, not a model evaluation. The
    held-out split is never selected into an audit accumulator.
    """
    path = Path(artifact_path)
    try:
        artifact = torch.load(path, weights_only=True, mmap=True)
    except (RuntimeError, pickle.UnpicklingError) as error:
        raise ValueError(f"cannot read numeric-bin artifact: {error}") from error
    if artifact.get("artifact_schema") != "healthformer_meds.ragged.v1":
        raise ValueError("numeric-bin audit requires a ragged MEDS artifact")

    required = {
        "bins",
        "continuous_tokens",
        "cum_base_value_per_modality",
        "modalities",
        "modality_name_to_number",
        "sequence_lengths",
        "sequence_starts",
        "split",
        "tokens",
    }
    if not required.issubset(artifact):
        raise ValueError("artifact lacks fields required for numeric-bin audit")

    lengths = artifact["sequence_lengths"].numpy().astype(np.int64, copy=False)
    starts = artifact["sequence_starts"].numpy().astype(np.int64, copy=False)
    expected_starts = np.cumsum(np.r_[0, lengths[:-1]], dtype=np.int64)
    event_count = int(np.sum(lengths, dtype=np.int64))
    if not np.array_equal(starts, expected_starts):
        raise ValueError("artifact subject slices must be contiguous")
    aligned = (
        artifact["tokens"],
        artifact["continuous_tokens"],
        artifact["modalities"],
    )
    if any(tensor.ndim != 1 or len(tensor) != event_count for tensor in aligned):
        raise ValueError("artifact event tensors are not one-dimensional and aligned")
    if len(artifact["split"]) != len(lengths):
        raise ValueError("artifact split metadata is not aligned with subjects")
    if not set(artifact["split"]).issubset({"train", "tuning", "held_out"}):
        raise ValueError("artifact contains a non-canonical split label")

    subject_splits = np.array(
        [
            0 if split == "train" else 1 if split == "tuning" else -1
            for split in artifact["split"]
        ],
        dtype=np.int8,
    )
    if not np.any(subject_splits == 0) or not np.any(subject_splits == 1):
        raise ValueError("numeric-bin audit requires train and tuning subjects")
    event_splits = np.repeat(subject_splits, lengths)
    modalities = artifact["modalities"].numpy()
    tokens = artifact["tokens"].numpy()
    continuous = artifact["continuous_tokens"].numpy()
    if not np.issubdtype(modalities.dtype, np.integer) or not np.issubdtype(
        tokens.dtype, np.integer
    ):
        raise ValueError("artifact tokens and modalities must be integer tensors")
    if not np.issubdtype(continuous.dtype, np.floating):
        raise ValueError("artifact continuous values must be a floating-point tensor")

    reports: dict[str, Any] = {}
    train_events = tuning_events = 0
    for name, raw_edges in sorted(artifact["bins"].items()):
        modality_number = artifact["modality_name_to_number"][name]
        selected = (modalities == modality_number) & (event_splits >= 0)
        values = continuous[selected]
        local_bins = (
            tokens[selected] - artifact["cum_base_value_per_modality"][modality_number]
        ).astype(np.int64, copy=False)
        selected_splits = event_splits[selected]
        edges = np.asarray(raw_edges, dtype=np.float64)
        if (
            edges.ndim != 1
            or len(edges) < 2
            or not np.all(np.isfinite(edges))
            or np.any(edges[1:] < edges[:-1])
            or (len(edges) > 2 and np.any(edges[1:] == edges[:-1]))
        ):
            raise ValueError("artifact contains invalid numeric bin edges")
        report = _audit_modality(values, local_bins, selected_splits, edges)
        reports[name] = report
        train_events += report["train_events"]
        tuning_events += report["tuning_events"]

    if not reports:
        raise ValueError("artifact contains no numeric modalities")
    return {
        "schema": AUDIT_SCHEMA,
        "analysis": "oracle_bin_reconstruction",
        "artifact": str(path.resolve()),
        "numeric_modalities": len(reports),
        "privacy": {
            "contains_patient_rows": False,
            "contains_subject_identifiers": False,
            "held_out_used": False,
            "publication_safe": False,
            "handling": "restricted_local_aggregate",
        },
        "representatives_fitted_on": "train",
        "scored_on": "tuning",
        "train_numeric_events": train_events,
        "tuning_numeric_events": tuning_events,
        "modalities": reports,
    }


def write_numeric_bin_audit(
    artifact_path: str | Path,
    output: str | Path,
    *,
    overwrite: bool = False,
) -> NumericBinAuditSummary:
    """Write a deterministic, aggregate-only numeric-bin audit receipt."""
    output_path = Path(output)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output_path}")
    report = numeric_bin_audit(artifact_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            temporary.chmod(0o600)
            json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        if overwrite:
            os.replace(temporary, output_path)
        else:
            try:
                # A hard link fails atomically if another audit published output first.
                os.link(temporary, output_path)
            except FileExistsError:
                raise FileExistsError(f"output already exists: {output_path}") from None
            except OSError:
                # Without hard links, reserve the path with an exclusive create (atomic:
                # it fails if the output already exists), then replace that placeholder.
                try:
                    descriptor = os.open(
                        output_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
                    )
                except FileExistsError:
                    raise FileExistsError(f"output already exists: {output_path}") from None
                reservation = os.fstat(descriptor)
                os.close(descriptor)
                try:
                    os.replace(temporary, output_path)
                except BaseException:
                    # Remove our empty placeholder (only if it is still ours) so a
                    # retry is not refused as an existing output.
                    try:
                        if os.path.samestat(os.stat(output_path), reservation):
                            os.unlink(output_path)
                    except OSError:
                        pass
                    raise
    finally:
        if temporary.exists():
            temporary.unlink()
    return NumericBinAuditSummary(
        output=str(output_path),
        numeric_modalities=report["numeric_modalities"],
        train_numeric_events=report["train_numeric_events"],
        tuning_numeric_events=report["tuning_numeric_events"],
    )
