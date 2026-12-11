# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small MEDS label boundary for clinically anchored HealthFormer evaluation."""

from __future__ import annotations

import datetime as dt
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class BooleanLabel:
    subject_id: int
    prediction_time: dt.datetime
    value: bool
    split: str


def _datetime_us(value: dt.datetime, year_origin: int) -> int:
    if value.tzinfo is not None and value.utcoffset() is not None:
        raise ValueError("prediction_time must not contain a timezone offset")
    origin = dt.datetime(year_origin, 1, 1)  # - MEDS uses naive time
    delta = value - origin
    if delta.days < 0:
        raise ValueError("prediction_time predates calendar_year_origin")
    return delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds


def load_boolean_labels(
    labels_root: str | Path,
    artifact: Mapping[str, object],
    *,
    splits: Sequence[str] = ("train", "tuning"),
) -> list[BooleanLabel]:
    """Load MEDS Boolean LabelSchema rows and verify patient-level splits."""
    root = Path(labels_root)
    if not root.is_dir():
        raise FileNotFoundError(f"labels directory not found: {root}")

    allowed = {"train", "tuning", "held_out"}
    requested = tuple(splits)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("splits must contain unique split names")
    if invalid := set(requested) - allowed:
        raise ValueError(f"invalid label splits: {sorted(invalid)}")

    subject_ids = [int(value) for value in artifact["index"]]
    artifact_splits = artifact.get("split")
    if artifact_splits is None:
        raise ValueError("clinical evaluation requires artifact split metadata")
    split_by_subject = dict(zip(subject_ids, map(str, artifact_splits), strict=True))

    labels: list[BooleanLabel] = []
    seen: set[tuple[int, dt.datetime]] = set()
    for split in requested:
        directory = root / split
        if not directory.is_dir() or not next(directory.rglob("*.parquet"), None):
            raise FileNotFoundError(f"no label parquet files found for split {split!r}")
        table = pq.read_table(
            directory,
            columns=["subject_id", "prediction_time", "boolean_value"],
        )
        if not pa.types.is_int64(table.schema.field("subject_id").type):
            raise ValueError("subject_id must be int64")
        if table.schema.field("prediction_time").type != pa.timestamp("us"):
            raise ValueError(
                "prediction_time must be a timezone-free microsecond timestamp"
            )
        if not pa.types.is_boolean(table.schema.field("boolean_value").type):
            raise ValueError("boolean_value must be Boolean")
        if any(
            table[name].null_count
            for name in ("subject_id", "prediction_time", "boolean_value")
        ):
            raise ValueError("label keys and boolean_value must be non-null")

        for row in table.to_pylist():
            subject_id = int(row["subject_id"])
            prediction_time = row["prediction_time"]
            if split_by_subject.get(subject_id) != split:
                raise ValueError(
                    f"label split disagrees with artifact for subject {subject_id}"
                )
            key = (subject_id, prediction_time)
            if key in seen:
                raise ValueError(f"duplicate label key: {key}")
            seen.add(key)
            labels.append(
                BooleanLabel(
                    subject_id,
                    prediction_time,
                    bool(row["boolean_value"]),
                    split,
                )
            )
    return sorted(labels, key=lambda row: (row.subject_id, row.prediction_time))


class LabeledAsOfDataset(Dataset):
    """View a ragged artifact through each label's inclusive prediction time."""

    def __init__(
        self,
        artifact: Mapping[str, object],
        labels: Sequence[BooleanLabel],
        *,
        max_events: int,
    ):
        if artifact.get("artifact_schema") != "healthformer_meds.ragged.v1":
            raise ValueError("clinical evaluation requires a ragged MEDS artifact")
        if "event_time_us" not in artifact:
            raise ValueError(
                "artifact lacks exact event_time_us; rebuild it with the current "
                "prepare command"
            )
        if max_events < 2:
            raise ValueError("max_events must be at least two")

        self.artifact = artifact
        self.max_events = int(max_events)
        slices: list[dict[str, int | bool]] = []
        metadata: list[dict[str, object]] = []
        subject_ids = [int(subject_id) for subject_id in artifact["index"]]
        if len(subject_ids) != len(set(subject_ids)):
            raise ValueError("artifact subject IDs must be unique")
        artifact_splits = artifact.get("split")
        if artifact_splits is None or len(artifact_splits) != len(subject_ids):
            raise ValueError("clinical evaluation requires artifact split metadata")
        subject_row = {
            subject_id: index for index, subject_id in enumerate(subject_ids)
        }
        origin = int(artifact["calendar_year_origin"])
        starts = artifact["sequence_starts"]
        lengths = artifact["sequence_lengths"]
        event_times = artifact["event_time_us"]
        modalities = artifact["modalities"]
        modality_numbers = artifact.get("modality_name_to_number", {})
        birth_modality = modality_numbers.get("birth_event")
        if (
            not isinstance(event_times, torch.Tensor)
            or event_times.dtype != torch.int64
            or event_times.ndim != 1
            or len(event_times) != len(artifact["tokens"])
        ):
            raise ValueError("event_time_us must be an aligned int64 tensor")

        validated_rows: set[int] = set()
        # First birth-event position per subject, found once across its whole history.
        first_birth_by_row: dict[int, int] = {}
        for label in labels:
            row_index = subject_row.get(label.subject_id)
            if row_index is None:
                raise ValueError(
                    "every label subject must exist in the prepared artifact"
                )
            if str(artifact_splits[row_index]) != label.split:
                raise ValueError(
                    f"label split disagrees with artifact for subject {label.subject_id}"
                )
            start = int(starts[row_index])
            length = int(lengths[row_index])
            times = event_times[start : start + length]
            if row_index not in validated_rows:
                if bool(torch.any(times < -1)) or bool(torch.any(times[1:] < times[:-1])):
                    raise ValueError(
                        "event_time_us must have a -1 static prefix followed by "
                        "nondecreasing timed events"
                    )
                validated_rows.add(row_index)
            cutoff = _datetime_us(label.prediction_time, origin)
            stop = int(torch.searchsorted(times, cutoff, right=True))
            if stop < 2:
                raise ValueError(
                    "every label must retain at least two events at prediction_time"
                )

            static_count = int(torch.searchsorted(times[:stop], -1, right=True))
            if static_count == stop:
                raise ValueError(
                    "every label must retain at least one timed event"
                )
            if static_count > self.max_events or (
                static_count == self.max_events and stop > static_count
            ):
                raise ValueError(
                    "static events leave no context for a timed prediction query"
                )
            truncated = stop > self.max_events
            recent_start = (
                stop - (self.max_events - static_count) if truncated else 0
            )
            birth_index = -1
            if birth_modality is not None:
                if row_index not in first_birth_by_row:
                    birth_events = torch.nonzero(
                        modalities[start : start + length] == int(birth_modality),
                        as_tuple=False,
                    ).flatten()
                    first_birth_by_row[row_index] = (
                        int(birth_events[0]) if len(birth_events) else -1
                    )
                first_birth = first_birth_by_row[row_index]
                # Treat a birth event at or after the cutoff as absent.
                if 0 <= first_birth < stop:
                    birth_index = first_birth
            reserved_birth_index = -1
            if truncated and static_count <= birth_index < recent_start:
                if static_count + 2 > self.max_events:
                    raise ValueError(
                        "static events and the birth anchor leave no recent context"
                    )
                reserved_birth_index = birth_index
                recent_start = stop - (self.max_events - static_count - 1)
            last_query_time_us = int(times[stop - 1])
            slices.append(
                {
                    "start": start,
                    "stop": stop,
                    "static_count": static_count,
                    "reserved_birth_index": reserved_birth_index,
                    "recent_start": recent_start,
                    "truncated": truncated,
                }
            )
            metadata.append(
                {
                    "subject_id": label.subject_id,
                    "prediction_time": label.prediction_time,
                    "boolean_value": label.value,
                    "split": label.split,
                    "history_events": stop,
                    "retained_events": min(stop, self.max_events),
                    "truncated": truncated,
                    "birth_anchor_reserved": reserved_birth_index >= 0,
                    "last_query_gap_hours": (
                        None
                        if last_query_time_us < 0
                        else (cutoff - last_query_time_us) / 3_600_000_000
                    ),
                }
            )
        self._slices = tuple(slices)
        self._metadata = tuple(metadata)

    def __len__(self) -> int:
        return len(self._slices)

    @property
    def metadata(self) -> Sequence[Mapping[str, object]]:
        return self._metadata

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        row = self._slices[index]
        start = int(row["start"])
        stop = int(row["stop"])
        static_count = int(row["static_count"])
        reserved_birth_index = int(row["reserved_birth_index"])
        recent_start = int(row["recent_start"])

        def select(field: str) -> torch.Tensor:
            values = self.artifact[field]
            if not row["truncated"]:
                return values[start : start + stop]
            parts = [values[start : start + static_count]]
            if reserved_birth_index >= 0:
                parts.append(
                    values[
                        start + reserved_birth_index : start + reserved_birth_index + 1
                    ]
                )
            parts.append(values[start + recent_start : start + stop])
            return torch.cat(parts)

        return (
            select("tokens"),
            select("continuous_tokens"),
            select("modalities").long(),
            select("time_expanded").long(),
            index,
        )


def export_frozen_representations(
    model: torch.nn.Module,
    batches: Iterable[tuple[torch.Tensor, ...]],
    rows: Sequence[Mapping[str, object]],
    *,
    device: torch.device,
) -> tuple[list[dict[str, object]], torch.Tensor]:
    """Export released-code-compatible shifted-query representations.

    The final retained event supplies the last modality/time query. Its value is
    therefore not an input, matching the public no-sink model interface.
    """
    config = getattr(model, "config", None)
    if bool(getattr(config, "use_dedicated_sink_token", False)):
        raise ValueError(
            "the MVP representation exporter does not support dedicated sink tokens"
        )
    model.eval()
    exported: list[dict[str, object]] = []
    exported_indices: list[int] = []
    representations: list[torch.Tensor] = []
    with torch.inference_mode():
        for tokens, continuous, modalities, times, indices in batches:
            tokens = tokens.to(device)
            continuous = continuous.to(device)
            modalities = modalities.to(device)
            times = times.to(device)
            hidden = model(
                tokens[:, :-1].long().contiguous(),
                continuous[:, :-1].contiguous(),
                modalities,
                times,
                embeddings_only=True,
            )
            valid = modalities[:, 1:] != model.mask_modality_val
            pooled = (hidden.float() * valid.unsqueeze(-1)).sum(dim=1)
            pooled /= valid.sum(dim=1).clamp_min(1).unsqueeze(1)
            representations.append(pooled.cpu())
            for index in indices:
                row_index = int(index)
                if not 0 <= row_index < len(rows):
                    raise ValueError("batch row index is outside representation metadata")
                exported_indices.append(row_index)
                exported.append(dict(rows[row_index]))
    if not representations:
        raise ValueError("no representations were exported")
    if sorted(exported_indices) != list(range(len(rows))):
        raise ValueError("each representation metadata row must be exported exactly once")
    return exported, torch.cat(representations)


def write_representations(
    output: str | Path,
    metadata: Sequence[Mapping[str, object]],
    representations: torch.Tensor,
) -> None:
    """Write protected frozen representations without embedding them in MEDS events."""
    if (
        not metadata
        or representations.ndim != 2
        or len(metadata) != len(representations)
    ):
        raise ValueError("representation rows and metadata are misaligned")
    columns = {key: [row[key] for row in metadata] for key in metadata[0]}
    values = representations.detach().cpu().float().contiguous()
    flat = pa.array(values.numpy().reshape(-1), type=pa.float32())
    columns["representation"] = pa.FixedSizeListArray.from_arrays(
        flat, values.shape[1]
    )
    table = pa.table(columns).replace_schema_metadata(
        {
            b"representation_mode": b"released_no_sink_shifted_prefix_mean_v1",
        }
    )
    _write_table(table, output)


def _write_table(table: pa.Table, output: str | Path) -> None:
    destination = Path(output)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        descriptor = os.open(
            destination,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        raise FileExistsError(f"refusing to overwrite {destination}") from None
    try:
        with os.fdopen(descriptor, "wb") as handle:
            pq.write_table(table, handle)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def write_binary_predictions(
    output: str | Path,
    labels: Sequence[BooleanLabel],
    probabilities: Sequence[float],
) -> None:
    """Write the MEDS-Evaluation 0.0.3 binary prediction contract."""
    if len(labels) != len(probabilities):
        raise ValueError("labels and probabilities are misaligned")
    values = [float(value) for value in probabilities]
    if any(not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("predicted probabilities must be in [0, 1]")
    table = pa.table(
        {
            "subject_id": pa.array(
                [row.subject_id for row in labels], type=pa.int64()
            ),
            "prediction_time": pa.array(
                [row.prediction_time for row in labels], type=pa.timestamp("us")
            ),
            "boolean_value": pa.array(
                [row.value for row in labels], type=pa.bool_()
            ),
            # MEDS-Evaluation 0.0.3 reads both prediction columns even though
            # its validator permits either one. Null means no hard-thresholded
            # prediction was supplied.
            "predicted_boolean_value": pa.nulls(len(labels), type=pa.bool_()),
            "predicted_boolean_probability": pa.array(values, type=pa.float64()),
        }
    )
    _write_table(table, output)
