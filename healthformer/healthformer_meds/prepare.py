# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare standard MEDS Parquet data for the original HealthFormer trainer."""

from __future__ import annotations

import importlib
import json
import math
import os
import stat
import tempfile
import uuid
from array import array
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

from .adapter import Adapter, AdapterError, MappedEvent, MissingNumericValue
from .medication import DRUG_NAME_PREFIX, MEDICATION_COLUMNS, ORDER_PREFIX

TIME_DIM_ORDER = [
    "day_of_week",
    "hour",
    "minute",
    "month",
    "year",
    "day_of_month",
    "sleep",
]

TOKENIZER_SCHEMA = "healthformer_meds.tokenizer.v3"
ARTIFACT_SCHEMA = "healthformer_meds.ragged.v1"
# Token + continuous value + modality + seven calendar fields + exact timestamp.
DENSE_TENSOR_BYTES_PER_POSITION = 8 + 4 + 8 + 7 * 8 + 8
MAX_PATIENT_TIME_GAP_YEARS = 200


class PreparationError(ValueError):
    """MEDS data cannot be converted into a HealthFormer artifact."""


@dataclass(frozen=True, slots=True)
class PreparationSummary:
    """Aggregate result returned by :func:`prepare`."""

    output: str
    subjects: int
    events: int
    unmatched_events: int
    skipped_numeric_events: int
    removed_numeric_outlier_events: int
    clipped_numeric_events: int
    capped_numeric_events: int
    disabled_numeric_events: int
    dropped_short_subjects: int
    modalities: int
    vocabulary_size: int
    sequence_length: int


@dataclass(frozen=True, slots=True)
class TokenizerFitSummary:
    """Aggregate result returned by :func:`fit_tokenizer`."""

    output: str
    scanned_events: int
    mapped_events: int
    unmatched_events: int
    skipped_numeric_events: int
    removed_numeric_outlier_events: int
    clipped_numeric_events: int
    capped_numeric_events: int
    modalities: int
    vocabulary_size: int
    scratch_bytes: int


@dataclass(frozen=True, slots=True)
class InspectionSummary:
    """Aggregate local MEDS preflight report."""

    subjects_by_split: Mapping[str, int]
    scanned_events: int
    mapped_events: int
    unmatched_events: int
    skipped_numeric_events: int
    skipped_numeric_events_by_code: Mapping[str, int]
    mapped_events_by_split: Mapping[str, int]
    mapped_events_by_modality: Mapping[str, int]
    subjects_with_2_mapped_events: int
    sequence_lengths: Mapping[str, int]
    projected_dense_tensor_bytes: int
    tokenizer_scratch_bytes: int
    timestamp_year_min: int | None
    timestamp_year_max: int | None


@dataclass(frozen=True, slots=True)
class _NumericTransform:
    mean: float
    standard_deviation: float
    percentile_99: float
    training_events: int
    removed_events: int
    clipped_events: int
    capped_events: int

    @property
    def remove_lower(self) -> float:
        return self.mean - 6 * self.standard_deviation

    @property
    def remove_upper(self) -> float:
        return self.mean + 6 * self.standard_deviation

    @property
    def clip_lower(self) -> float:
        return self.mean - 4 * self.standard_deviation

    @property
    def clip_upper(self) -> float:
        return self.mean + 4 * self.standard_deviation

    def apply(self, value: float) -> tuple[float | None, bool, bool]:
        if value < self.remove_lower or value > self.remove_upper:
            return None, False, False
        clipped = value < self.clip_lower or value > self.clip_upper
        value = min(max(value, self.clip_lower), self.clip_upper)
        capped = value > self.percentile_99
        value = min(value, self.percentile_99)
        return (0.0 if value == 0.0 else value), clipped, capped

    def to_dict(self) -> dict[str, float | int]:
        return {
            "mean": self.mean,
            "standard_deviation": self.standard_deviation,
            "percentile_99": self.percentile_99,
            "training_events": self.training_events,
            "removed_events": self.removed_events,
            "clipped_events": self.clipped_events,
            "capped_events": self.capped_events,
        }


@dataclass(frozen=True, slots=True)
class _FittedModality:
    name: str
    kind: str
    number: int
    offset: int
    categories: Mapping[str, int]
    edges: tuple[float, ...]
    transform: _NumericTransform | None

    @property
    def token_count(self) -> int:
        if self.kind == "categorical":
            return len(self.categories) + 1
        return len(self.edges) - 1

    def encode(self, event: MappedEvent) -> tuple[int, float] | None:
        if self.kind == "categorical":
            assert event.category is not None
            return self.offset + self.categories.get(event.category, 0), 0.0
        assert event.numeric_value is not None
        assert self.transform is not None
        value, _, _ = self.transform.apply(event.numeric_value)
        if value is None:
            return None
        local_id = bisect_right(self.edges[1:-1], value)
        return self.offset + local_id, value


@dataclass(frozen=True, slots=True)
class _Tokenizer:
    adapter_name: str
    adapter_contents: str
    source_train_split: str
    numeric_bins: int
    modalities: tuple[_FittedModality, ...]

    @property
    def vocabulary_size(self) -> int:
        last = self.modalities[-1]
        return last.offset + last.token_count

    def to_dict(self) -> dict[str, object]:
        modalities: list[dict[str, object]] = []
        for modality in self.modalities:
            item: dict[str, object] = {
                "name": modality.name,
                "kind": modality.kind,
            }
            if modality.kind == "categorical":
                item["categories"] = sorted(modality.categories)
            else:
                item["edges"] = list(modality.edges)
                assert modality.transform is not None
                item["transform"] = modality.transform.to_dict()
            modalities.append(item)
        return {
            "schema": TOKENIZER_SCHEMA,
            "adapter": {"name": self.adapter_name, "contents": self.adapter_contents},
            "source_train_split": self.source_train_split,
            "numeric_bins": self.numeric_bins,
            "modalities": modalities,
        }


def _dependency(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except (ImportError, OSError) as error:
        package = module.partition(".")[0]
        raise PreparationError(
            f"MEDS preparation requires {package}; install it in the training environment"
        ) from error


def _split_labels(train: str, tuning: str, held_out: str) -> dict[str, str]:
    labels = {"train": train, "tuning": tuning, "held_out": held_out}
    if any(
        not isinstance(value, str) or not value.strip() for value in labels.values()
    ):
        raise PreparationError("split labels must be non-empty strings")
    if len(set(labels.values())) != 3:
        raise PreparationError(
            "train, tuning, and held-out split labels must be distinct"
        )
    return {source: canonical for canonical, source in labels.items()}


def _read_subject_splits(parquet: Any, path: Path) -> dict[int, str]:
    if not path.is_file():
        raise PreparationError(f"MEDS split metadata not found: {path}")
    file = parquet.ParquetFile(path)
    required = {"subject_id", "split"}
    if not required.issubset(file.schema_arrow.names):
        raise PreparationError(
            "subject_splits.parquet must contain subject_id and split"
        )

    result: dict[int, str] = {}
    for batch in file.iter_batches(columns=["subject_id", "split"]):
        for row in batch.to_pylist():
            subject_id = row["subject_id"]
            split = row["split"]
            if isinstance(subject_id, bool) or not isinstance(subject_id, int):
                raise PreparationError(
                    "subject_splits.parquet contains a non-integer subject_id"
                )
            if not isinstance(split, str) or not split:
                raise PreparationError(
                    "subject_splits.parquet contains an invalid split"
                )
            if subject_id in result:
                raise PreparationError(
                    "subject_splits.parquet contains a duplicate subject_id"
                )
            result[subject_id] = split
    if not result:
        raise PreparationError("subject_splits.parquet is empty")
    return result


def _iter_event_rows(
    parquet: Any,
    root: Path,
    source_splits: Mapping[int, str],
    selected_labels: Mapping[str, str],
) -> Iterator[tuple[int, str, dict[str, object], Path]]:
    data_root = root / "data"
    shards = sorted(data_root.rglob("*.parquet")) if data_root.is_dir() else []
    if not shards:
        raise PreparationError(f"no MEDS event shards found beneath {data_root}")

    required = {"subject_id", "time", "code"}
    for shard in shards:
        file = parquet.ParquetFile(shard)
        names = set(file.schema_arrow.names)
        if not required.issubset(names):
            relative = shard.relative_to(root)
            raise PreparationError(
                f"MEDS shard {relative} lacks subject_id, time, or code"
            )
        columns = ["subject_id", "time", "code"]
        if "numeric_value" in names:
            columns.append("numeric_value")

        columns.extend(name for name in MEDICATION_COLUMNS if name in names)

        relative = shard.relative_to(root)
        for batch in file.iter_batches(columns=columns, batch_size=65_536):
            for row in batch.to_pylist():
                subject_id = row["subject_id"]
                if isinstance(subject_id, bool) or not isinstance(subject_id, int):
                    raise PreparationError(
                        "a MEDS event contains a non-integer subject_id"
                    )
                if subject_id not in source_splits:
                    raise PreparationError(
                        "a MEDS event has no subject split assignment"
                    )
                source_split = source_splits[subject_id]
                if source_split not in selected_labels:
                    continue
                if "numeric_value" not in row:
                    row["numeric_value"] = None
                yield subject_id, selected_labels[source_split], row, relative


def _adapter_contents(path: str | Path) -> str:
    """Keep the exact UTF-8 source, including its original line endings."""
    return Path(path).read_bytes().decode("utf-8")


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise PreparationError("tokenizer manifest contains a duplicate key")
        result[key] = value
    return result


def _assemble_tokenizer(
    adapter: Adapter,
    adapter_contents: str,
    source_train_split: str,
    numeric_bins: int,
    categorical: Mapping[str, set[str]],
    numeric_edges: Mapping[str, tuple[float, ...]],
    numeric_transforms: Mapping[str, _NumericTransform],
) -> _Tokenizer:
    fitted: list[_FittedModality] = []
    next_token = 1
    for name in sorted(adapter.modalities):
        kind = adapter.modalities[name]
        if kind == "numeric" and name not in numeric_edges:
            continue
        if kind == "numeric" and name not in numeric_transforms:
            raise PreparationError("numeric tokenizer transform is missing")
        categories = (
            {
                value: local_id
                for local_id, value in enumerate(sorted(categorical[name]), start=1)
            }
            if kind == "categorical"
            else {}
        )
        edges = numeric_edges.get(name, ())
        modality = _FittedModality(
            name=name,
            kind=kind,
            number=len(fitted),
            offset=next_token,
            categories=categories,
            edges=edges,
            transform=numeric_transforms.get(name),
        )
        fitted.append(modality)
        next_token += modality.token_count

    if not fitted:
        raise PreparationError("the adapter produced no train-fitted modalities")
    return _Tokenizer(
        adapter_name=adapter.name,
        adapter_contents=adapter_contents,
        source_train_split=source_train_split,
        numeric_bins=numeric_bins,
        modalities=tuple(fitted),
    )


def _type7_quantile(values: Any, probability: float) -> float:
    location = (len(values) - 1) * probability
    lower = math.floor(location)
    fraction = location - lower
    if lower == len(values) - 1:
        result = float(values[-1])
    else:
        low = float(values[lower])
        high = float(values[lower + 1])
        result = low * (1 - fraction) + high * fraction
        # Rounding can land just outside [low, high], e.g. when low == high.
        result = min(max(result, low), high)
    return 0.0 if result == 0.0 else result


def _numeric_edges(numpy: Any, values: Any, requested_bins: int) -> tuple[float, ...]:
    count = len(values)
    distinct = 1
    previous = float(values[0])
    for start in range(1, count, 1_000_000):
        chunk = values[start : min(start + 1_000_000, count)]
        distinct += int(float(chunk[0]) != previous)
        distinct += int(numpy.count_nonzero(chunk[1:] != chunk[:-1]))
        previous = float(chunk[-1])
        if distinct >= requested_bins:
            distinct = requested_bins
            break

    target = min(requested_bins, distinct)
    if target == 1:
        return (float(values[0]), float(values[-1]))

    raw = [_type7_quantile(values, index / target) for index in range(target + 1)]
    edges = [raw[0]]
    edges.extend(edge for edge in raw[1:] if edge > edges[-1])
    if len(edges) == 1:
        edges.append(edges[0])
    return tuple(edges)


def _mean_and_population_sd(numpy: Any, values: Any) -> tuple[float, float]:
    """Compute population statistics without loading the file-backed array."""
    chunk_size = 1_000_000
    mean = math.fsum(
        float(numpy.sum(values[start : start + chunk_size], dtype=numpy.float64))
        for start in range(0, len(values), chunk_size)
    ) / len(values)
    squared_deviations = math.fsum(
        float(numpy.dot(delta, delta))
        for start in range(0, len(values), chunk_size)
        for delta in (numpy.asarray(values[start : start + chunk_size]) - mean,)
    )
    return mean, math.sqrt(squared_deviations / len(values))


def _fit_numeric_modality(
    numpy: Any, path: Path, requested_bins: int
) -> tuple[tuple[float, ...], _NumericTransform]:
    count = path.stat().st_size // 8
    values = numpy.memmap(path, dtype=numpy.float64, mode="r+", shape=(count,))
    try:
        values.sort(kind="heapsort")
        mean, standard_deviation = _mean_and_population_sd(numpy, values)
        derived = (mean, standard_deviation)
        if not all(math.isfinite(item) for item in derived):
            raise PreparationError("numeric tokenizer statistics must be finite")

        remove_lower = mean - 6 * standard_deviation
        remove_upper = mean + 6 * standard_deviation
        clip_lower = mean - 4 * standard_deviation
        clip_upper = mean + 4 * standard_deviation
        if not all(
            math.isfinite(item)
            for item in (remove_lower, remove_upper, clip_lower, clip_upper)
        ):
            raise PreparationError("numeric tokenizer thresholds must be finite")
        survivor_start = int(numpy.searchsorted(values, remove_lower, side="left"))
        survivor_stop = int(numpy.searchsorted(values, remove_upper, side="right"))
        retained = values[survivor_start:survivor_stop]
        if len(retained) == 0:
            raise PreparationError("numeric preprocessing removed every training value")

        lower_clip_stop = int(numpy.searchsorted(retained, clip_lower, side="left"))
        upper_clip_start = int(numpy.searchsorted(retained, clip_upper, side="right"))
        clipped_events = lower_clip_stop + len(retained) - upper_clip_start
        retained[:lower_clip_stop] = clip_lower
        retained[upper_clip_start:] = clip_upper

        percentile_99 = _type7_quantile(retained, 0.99)
        cap_start = int(numpy.searchsorted(retained, percentile_99, side="right"))
        capped_events = len(retained) - cap_start
        retained[cap_start:] = percentile_99

        transform = _NumericTransform(
            mean=0.0 if mean == 0.0 else mean,
            standard_deviation=standard_deviation,
            percentile_99=percentile_99,
            training_events=count,
            removed_events=count - len(retained),
            clipped_events=clipped_events,
            capped_events=capped_events,
        )
        return _numeric_edges(numpy, retained, requested_bins), transform
    finally:
        del values


def _fit_tokenizer(
    parquet: Any,
    numpy: Any,
    root: Path,
    adapter: Adapter,
    adapter_contents: str,
    source_splits: Mapping[int, str],
    *,
    source_train_split: str,
    numeric_bins: int,
    scratch_dir: str | Path | None,
    strict_numeric_values: bool,
    allow_large_time_gaps: bool,
) -> tuple[_Tokenizer, int, int, int, int, int]:
    categorical: dict[str, set[str]] = {
        name: set()
        for name, kind in adapter.modalities.items()
        if kind == "categorical"
    }
    for name in {"gender", "gender_at_birth"} & categorical.keys():
        categorical[name].update(("0", "1"))
    numeric_names = sorted(
        name for name, kind in adapter.modalities.items() if kind == "numeric"
    )
    if array("d").itemsize != 8:
        raise PreparationError("numeric tokenizer fitting requires 8-byte doubles")

    scratch = None if scratch_dir is None else Path(scratch_dir)
    with tempfile.TemporaryDirectory(
        prefix="healthformer-tokenizer-", dir=scratch
    ) as tmp:
        paths = {
            name: Path(tmp) / f"numeric-{index}.f64"
            for index, name in enumerate(numeric_names)
        }
        buffers = {name: array("d") for name in numeric_names}
        scanned = 0
        mapped_count = 0
        unmatched = 0
        skipped_numeric = 0
        time_gap_guard = _PatientTimeGapGuard(allow_large_time_gaps)
        try:
            for subject_id, _, row, relative in _iter_event_rows(
                parquet, root, source_splits, {source_train_split: "train"}
            ):
                scanned += 1
                mapped, skipped = _map_event(
                    adapter, row, relative, strict_numeric_values
                )
                time_gap_guard.observe(subject_id, mapped)
                if skipped:
                    skipped_numeric += 1
                    continue
                if mapped is None:
                    unmatched += 1
                    continue

                mapped_count += 1
                if mapped.kind == "categorical":
                    assert mapped.category is not None
                    categorical[mapped.modality].add(mapped.category)
                else:
                    assert mapped.numeric_value is not None
                    value = 0.0 if mapped.numeric_value == 0.0 else mapped.numeric_value
                    buffer = buffers[mapped.modality]
                    buffer.append(value)
                    if len(buffer) == 8192:
                        with paths[mapped.modality].open("ab") as handle:
                            buffer.tofile(handle)
                        del buffer[:]
            time_gap_guard.finish()
        finally:
            for name, buffer in buffers.items():
                with paths[name].open("ab") as handle:
                    buffer.tofile(handle)

        if scanned == 0:
            raise PreparationError("no events belong to the training split")

        if mapped_count == 0:
            raise PreparationError("the adapter mapped no training events")
        numeric_edges: dict[str, tuple[float, ...]] = {}
        numeric_transforms: dict[str, _NumericTransform] = {}
        scratch_bytes = 0
        for name, path in paths.items():
            size = path.stat().st_size
            scratch_bytes += size
            if size:
                edges, transform = _fit_numeric_modality(numpy, path, numeric_bins)
                numeric_edges[name] = edges
                numeric_transforms[name] = transform

        tokenizer = _assemble_tokenizer(
            adapter,
            adapter_contents,
            source_train_split,
            numeric_bins,
            categorical,
            numeric_edges,
            numeric_transforms,
        )
        return (
            tokenizer,
            scanned,
            mapped_count,
            unmatched,
            skipped_numeric,
            scratch_bytes,
        )


def _open_private(temporary: Path, mode: str, **kwargs: Any) -> Any:
    """Create a new temporary file readable only by its owner while it is written."""
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    return os.fdopen(descriptor, mode, **kwargs)


def _default_file_mode() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


def _publish(temporary: Path, output: Path, overwrite: bool) -> None:
    """Move a finished temporary file into place, replacing output only on request."""
    # New outputs get the usual umask-derived mode; an overwrite keeps the
    # replaced file's mode, so an owner-only artifact stays owner-only.
    if overwrite and output.exists():
        os.chmod(temporary, stat.S_IMODE(output.stat().st_mode))
    else:
        os.chmod(temporary, _default_file_mode())
    if overwrite:
        os.replace(temporary, output)
        return
    try:
        # A hard link fails atomically if another producer published output first.
        os.link(temporary, output)
    except FileExistsError:
        raise PreparationError(f"output already exists: {output}") from None
    except OSError:
        # Without hard links, reserve the path with an exclusive create (atomic: it
        # fails if output already exists), then replace that placeholder.
        try:
            descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise PreparationError(f"output already exists: {output}") from None
        reservation = os.fstat(descriptor)
        os.close(descriptor)
        try:
            os.replace(temporary, output)
        except BaseException:
            # Remove our empty placeholder (only if it is still ours) so a retry
            # is not refused as an existing output.
            try:
                if os.path.samestat(os.stat(output), reservation):
                    os.unlink(output)
            except OSError:
                pass
            raise
        return
    temporary.unlink()


def _save_tokenizer(tokenizer: _Tokenizer, output: Path, overwrite: bool) -> None:
    if output.exists() and not overwrite:
        raise PreparationError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    try:
        with _open_private(temporary, "w", encoding="utf-8") as handle:
            json.dump(tokenizer.to_dict(), handle, indent=2, sort_keys=True)
            handle.write("\n")
        _publish(temporary, output, overwrite)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_tokenizer(
    path: str | Path,
    adapter: Adapter,
    adapter_path: str | Path,
    source_train_split: str,
) -> _Tokenizer:
    try:
        with Path(path).open(encoding="utf-8") as handle:
            value = json.load(handle, object_pairs_hook=_unique_json_object)
    except (json.JSONDecodeError, OSError) as error:
        raise PreparationError(f"cannot read tokenizer manifest: {error}") from error

    adapter_contents = _adapter_contents(adapter_path)
    if (
        not isinstance(value, dict)
        or set(value)
        != {"schema", "adapter", "source_train_split", "numeric_bins", "modalities"}
        or value.get("schema") != TOKENIZER_SCHEMA
    ):
        raise PreparationError(f"tokenizer schema must be {TOKENIZER_SCHEMA!r}")
    if value.get("adapter") != {"name": adapter.name, "contents": adapter_contents}:
        raise PreparationError("tokenizer was fitted with different adapter contents")
    if value.get("source_train_split") != source_train_split:
        raise PreparationError("tokenizer was fitted with a different training split")

    try:
        numeric_bins = value["numeric_bins"]
        raw_modalities = value["modalities"]
        if (
            isinstance(numeric_bins, bool)
            or not isinstance(numeric_bins, int)
            or numeric_bins < 1
            or not isinstance(raw_modalities, list)
        ):
            raise ValueError

        categories: dict[str, set[str]] = {}
        numeric_edges: dict[str, tuple[float, ...]] = {}
        numeric_transforms: dict[str, _NumericTransform] = {}
        names: list[str] = []
        for raw in raw_modalities:
            if not isinstance(raw, dict):
                raise TypeError
            name, kind = raw["name"], raw["kind"]
            expected = (
                {"name", "kind", "categories"}
                if kind == "categorical"
                else {"name", "kind", "edges", "transform"}
            )
            if adapter.modalities.get(name) != kind or set(raw) != expected:
                raise ValueError
            names.append(name)
            if kind == "categorical":
                values = raw["categories"]
                if (
                    not isinstance(values, list)
                    or values != sorted(set(values))
                    or any(not isinstance(item, str) or not item for item in values)
                ):
                    raise ValueError
                categories[name] = set(values)
            else:
                values = raw["edges"]
                if (
                    not isinstance(values, list)
                    or len(values) < 2
                    or any(
                        isinstance(item, bool) or not isinstance(item, (int, float))
                        for item in values
                    )
                ):
                    raise ValueError
                edges = tuple(float(item) for item in values)
                if not all(math.isfinite(item) for item in edges):
                    raise ValueError
                if (
                    any(right <= left for left, right in pairwise(edges))
                    and not (len(edges) == 2 and edges[0] == edges[1])
                ) or len(edges) - 1 > numeric_bins:
                    raise ValueError
                numeric_edges[name] = edges

                raw_transform = raw["transform"]
                float_fields = {
                    "mean",
                    "standard_deviation",
                    "percentile_99",
                }
                count_fields = {
                    "training_events",
                    "removed_events",
                    "clipped_events",
                    "capped_events",
                }
                if not isinstance(raw_transform, dict) or set(raw_transform) != (
                    float_fields | count_fields
                ):
                    raise ValueError
                if any(
                    isinstance(raw_transform[field], bool)
                    or not isinstance(raw_transform[field], (int, float))
                    or not math.isfinite(float(raw_transform[field]))
                    for field in float_fields
                ):
                    raise ValueError
                if any(
                    isinstance(raw_transform[field], bool)
                    or not isinstance(raw_transform[field], int)
                    or raw_transform[field] < 0
                    for field in count_fields
                ):
                    raise ValueError
                transform = _NumericTransform(
                    **{field: float(raw_transform[field]) for field in float_fields},
                    **{field: raw_transform[field] for field in count_fields},
                )
                retained = transform.training_events - transform.removed_events
                if (
                    transform.standard_deviation < 0
                    or transform.training_events < 1
                    or retained < 1
                    or transform.clipped_events > retained
                    or transform.capped_events > retained
                    or not all(
                        math.isfinite(bound)
                        for bound in (
                            transform.remove_lower,
                            transform.remove_upper,
                            transform.clip_lower,
                            transform.clip_upper,
                        )
                    )
                    or not (
                        transform.remove_lower
                        <= transform.clip_lower
                        <= transform.percentile_99
                        <= transform.clip_upper
                        <= transform.remove_upper
                    )
                    or not (
                        transform.remove_lower
                        <= transform.mean
                        <= transform.remove_upper
                    )
                    or edges[0] < transform.clip_lower
                    or edges[-1] != transform.percentile_99
                ):
                    raise ValueError
                numeric_transforms[name] = transform

        if names != sorted(set(names)):
            raise ValueError
        expected_categories = {
            name for name, kind in adapter.modalities.items() if kind == "categorical"
        }
        if set(categories) != expected_categories:
            raise ValueError
        for name in {"gender", "gender_at_birth"} & categories.keys():
            if not {"0", "1"}.issubset(categories[name]):
                raise ValueError
    except (KeyError, TypeError, ValueError) as error:
        raise PreparationError("invalid tokenizer manifest") from error

    return _assemble_tokenizer(
        adapter,
        adapter_contents,
        source_train_split,
        numeric_bins,
        categories,
        numeric_edges,
        numeric_transforms,
    )


def fit_tokenizer(
    meds_root: str | Path,
    adapter_path: str | Path,
    output: str | Path,
    *,
    numeric_bins: int = 20,
    train_split: str = "train",
    scratch_dir: str | Path | None = None,
    strict_numeric_values: bool = False,
    allow_large_time_gaps: bool = False,
    overwrite: bool = False,
) -> TokenizerFitSummary:
    """Fit the HealthFormer tokenizer from training subjects and write JSON."""
    if (
        isinstance(numeric_bins, bool)
        or not isinstance(numeric_bins, int)
        or numeric_bins < 1
    ):
        raise PreparationError("numeric_bins must be a positive integer")
    if not isinstance(train_split, str) or not train_split.strip():
        raise PreparationError("train_split must be a non-empty string")

    output_path = Path(output)
    if output_path.exists() and not overwrite:
        raise PreparationError(f"output already exists: {output_path}")
    root = Path(meds_root)
    if not root.is_dir():
        raise PreparationError(f"MEDS root is not a directory: {root}")

    adapter = Adapter.load(adapter_path)
    parquet = _dependency("pyarrow.parquet")
    numpy = _dependency("numpy")
    source_splits = _read_subject_splits(
        parquet, root / "metadata" / "subject_splits.parquet"
    )
    tokenizer, scanned, mapped, unmatched, skipped_numeric, scratch_bytes = (
        _fit_tokenizer(
            parquet,
            numpy,
            root,
            adapter,
            _adapter_contents(adapter_path),
            source_splits,
            source_train_split=train_split,
            numeric_bins=numeric_bins,
            scratch_dir=scratch_dir,
            strict_numeric_values=strict_numeric_values,
            allow_large_time_gaps=allow_large_time_gaps,
        )
    )
    _save_tokenizer(tokenizer, output_path, overwrite)
    transforms = [
        modality.transform
        for modality in tokenizer.modalities
        if modality.transform is not None
    ]
    return TokenizerFitSummary(
        output=str(output_path),
        scanned_events=scanned,
        mapped_events=mapped,
        unmatched_events=unmatched,
        skipped_numeric_events=skipped_numeric,
        removed_numeric_outlier_events=sum(
            transform.removed_events for transform in transforms
        ),
        clipped_numeric_events=sum(
            transform.clipped_events for transform in transforms
        ),
        capped_numeric_events=sum(transform.capped_events for transform in transforms),
        modalities=len(tokenizer.modalities),
        vocabulary_size=tokenizer.vocabulary_size,
        scratch_bytes=scratch_bytes,
    )


def inspect_dataset(
    meds_root: str | Path,
    adapter_path: str | Path,
    *,
    calendar_year_origin: int = 1880,
    train_split: str = "train",
    tuning_split: str = "tuning",
    held_out_split: str = "held_out",
    strict_numeric_values: bool = False,
    allow_large_time_gaps: bool = False,
) -> InspectionSummary:
    """Scan MEDS once and return aggregate coverage and size estimates."""
    if (
        isinstance(calendar_year_origin, bool)
        or not isinstance(calendar_year_origin, int)
        or not 1 <= calendar_year_origin <= 9999
    ):
        raise PreparationError("calendar_year_origin must be a valid calendar year")

    root = Path(meds_root)
    if not root.is_dir():
        raise PreparationError(f"MEDS root is not a directory: {root}")
    adapter = Adapter.load(adapter_path)
    selected_labels = _split_labels(train_split, tuning_split, held_out_split)
    parquet = _dependency("pyarrow.parquet")
    source_splits = _read_subject_splits(
        parquet, root / "metadata" / "subject_splits.parquet"
    )

    subjects_by_split = {name: 0 for name in ("train", "tuning", "held_out")}
    for split in source_splits.values():
        if split in selected_labels:
            subjects_by_split[selected_labels[split]] += 1

    subject_lengths: dict[int, int] = defaultdict(int)
    split_events: dict[str, int] = defaultdict(int)
    modality_events: dict[str, int] = defaultdict(int)
    scanned = mapped_count = unmatched = skipped_numeric = scratch_bytes = 0
    skipped_by_code: dict[str, int] = defaultdict(int)
    minimum_year: int | None = None
    maximum_year: int | None = None
    time_gap_guard = _PatientTimeGapGuard(allow_large_time_gaps)

    for subject_id, split, row, relative in _iter_event_rows(
        parquet, root, source_splits, selected_labels
    ):
        scanned += 1
        mapped, skipped = _map_event(adapter, row, relative, strict_numeric_values)
        time_gap_guard.observe(subject_id, mapped)
        if skipped:
            skipped_numeric += 1
            skipped_by_code[str(row["code"])] += 1
            continue
        if mapped is None:
            unmatched += 1
            continue
        _calendar_fields(mapped.time, calendar_year_origin)
        mapped_count += 1
        subject_lengths[subject_id] += 1
        split_events[split] += 1
        modality_events[mapped.modality] += 1
        if mapped.kind == "numeric" and split == "train":
            scratch_bytes += 8
        if mapped.time is not None:
            year = mapped.time.year
            minimum_year = year if minimum_year is None else min(minimum_year, year)
            maximum_year = year if maximum_year is None else max(maximum_year, year)

    time_gap_guard.finish()

    if scanned == 0:
        raise PreparationError("no events belong to the selected MEDS splits")

    lengths = sorted(length for length in subject_lengths.values() if length >= 2)

    def percentile(probability: float) -> int:
        if not lengths:
            return 0
        return lengths[math.ceil(probability * len(lengths)) - 1]

    sequence_lengths = {
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": lengths[-1] if lengths else 0,
    }
    dense_bytes = (
        len(lengths) * sequence_lengths["max"] * DENSE_TENSOR_BYTES_PER_POSITION
    )
    return InspectionSummary(
        subjects_by_split=subjects_by_split,
        scanned_events=scanned,
        mapped_events=mapped_count,
        unmatched_events=unmatched,
        skipped_numeric_events=skipped_numeric,
        skipped_numeric_events_by_code=dict(sorted(skipped_by_code.items())),
        mapped_events_by_split={
            name: split_events.get(name, 0) for name in ("train", "tuning", "held_out")
        },
        mapped_events_by_modality=dict(sorted(modality_events.items())),
        subjects_with_2_mapped_events=len(lengths),
        sequence_lengths=sequence_lengths,
        projected_dense_tensor_bytes=dense_bytes,
        tokenizer_scratch_bytes=scratch_bytes,
        timestamp_year_min=minimum_year,
        timestamp_year_max=maximum_year,
    )


def _calendar_fields(timestamp: datetime | None, year_origin: int) -> tuple[int, ...]:
    if timestamp is None:
        return (0, 0, 0, 0, 0, 0, 0)
    if timestamp.utcoffset() is not None:
        raise PreparationError("MEDS timestamps must not contain timezone offsets")
    year = timestamp.year - year_origin
    if year < 0:
        raise PreparationError("a MEDS timestamp predates calendar_year_origin")
    return (
        timestamp.weekday(),
        timestamp.hour,
        timestamp.minute,
        timestamp.month - 1,
        year,
        timestamp.day - 1,
        0,
    )


def _timestamp_microseconds(timestamp: datetime | None, origin: datetime) -> int:
    """Encode a timestamp exactly relative to the configured calendar origin."""
    if timestamp is None:
        return -1
    if timestamp.utcoffset() is not None:
        raise PreparationError("MEDS timestamps must not contain timezone offsets")
    elapsed = timestamp - origin
    if elapsed.days < 0:
        raise PreparationError("a MEDS timestamp predates calendar_year_origin")
    return (
        elapsed.days * 86_400_000_000
        + elapsed.seconds * 1_000_000
        + elapsed.microseconds
    )


def _event_sort_key(event: MappedEvent) -> tuple[object, ...]:
    if event.time is not None and event.time.utcoffset() is not None:
        raise PreparationError("MEDS timestamps must not contain timezone offsets")
    return (
        event.time is not None,
        event.time or datetime.min,
        event.modality,
        event.source_code,
        event.category or "",
        event.numeric_value if event.numeric_value is not None else 0.0,
    )


def _map_event(
    adapter: Adapter,
    row: Mapping[str, object],
    relative: Path,
    strict_numeric_values: bool,
) -> tuple[MappedEvent | None, bool]:
    try:
        return adapter.map_event(row), False
    except MissingNumericValue as error:
        if not strict_numeric_values:
            return None, True
        raise PreparationError(
            f"invalid matched code {row['code']!r} in {relative}: {error}"
        ) from error
    except AdapterError as error:
        raise PreparationError(
            f"invalid matched code {row['code']!r} in {relative}: {error}"
        ) from error


def _validate_patient_time_gaps(
    timestamps: list[datetime], allow_large_time_gaps: bool
) -> None:
    """Reject impossible human timelines without changing any timestamps."""
    if allow_large_time_gaps or len(timestamps) < 2:
        return
    if any(timestamp.utcoffset() is not None for timestamp in timestamps):
        raise PreparationError("MEDS timestamps must not contain timezone offsets")
    for earlier, later in pairwise(sorted(timestamps)):
        boundary_year = earlier.year + MAX_PATIENT_TIME_GAP_YEARS
        if boundary_year > 9999:
            continue
        try:
            boundary = earlier.replace(year=boundary_year)
        except ValueError:  # February 29 has no anniversary in most years.
            boundary = earlier.replace(year=boundary_year, day=28)
        if later > boundary:
            raise PreparationError(
                "a subject has adjacent mapped timestamps more than "
                f"{MAX_PATIENT_TIME_GAP_YEARS} years apart; fix or exclude the "
                "source event, or use --allow-large-time-gaps only for an "
                "intentional synthetic or non-human timeline"
            )


class _PatientTimeGapGuard:
    """Validate one streaming MEDS subject at a time with bounded memory."""

    def __init__(self, allow_large_time_gaps: bool) -> None:
        self.allow_large_time_gaps = allow_large_time_gaps
        self.current_subject: int | None = None
        self.timestamps: list[datetime] = []
        self.completed: set[int] = set()

    def observe(self, subject_id: int, event: MappedEvent | None) -> None:
        if event is None or event.time is None:
            return
        if event.time.utcoffset() is not None:
            raise PreparationError("MEDS timestamps must not contain timezone offsets")
        if self.allow_large_time_gaps:
            return
        if self.current_subject is None:
            self.current_subject = subject_id
        elif subject_id != self.current_subject:
            self._finish_subject()
            if subject_id in self.completed:
                raise PreparationError(
                    "mapped events for one MEDS subject are not contiguous"
                )
            self.current_subject = subject_id
        self.timestamps.append(event.time)

    def finish(self) -> None:
        if not self.allow_large_time_gaps and self.current_subject is not None:
            self._finish_subject()

    def _finish_subject(self) -> None:
        assert self.current_subject is not None
        _validate_patient_time_gaps(self.timestamps, False)
        self.completed.add(self.current_subject)
        self.timestamps = []


def _iter_mapped_subjects(
    adapter: Adapter,
    rows: Iterator[tuple[int, str, dict[str, object], Path]],
    strict_numeric_values: bool,
    allow_large_time_gaps: bool = False,
) -> Iterator[tuple[int, str, list[MappedEvent], int, int, int]]:
    """Group a standards-compliant MEDS stream without retaining prior events."""
    completed: set[int] = set()
    current_id: int | None = None
    current_split = ""
    current_shard: Path | None = None
    current_events: list[MappedEvent] = []
    source_count = unmatched_count = skipped_numeric_count = 0

    for subject_id, split, row, relative in rows:
        if current_id is None:
            current_id, current_split, current_shard = subject_id, split, relative
        elif subject_id != current_id:
            completed.add(current_id)
            _validate_patient_time_gaps(
                [event.time for event in current_events if event.time is not None],
                allow_large_time_gaps,
            )
            yield (
                current_id,
                current_split,
                current_events,
                source_count,
                unmatched_count,
                skipped_numeric_count,
            )
            if subject_id in completed:
                raise PreparationError(
                    f"MEDS subject_id {subject_id} is not contiguous"
                )
            current_id, current_split, current_shard = subject_id, split, relative
            current_events = []
            source_count = unmatched_count = skipped_numeric_count = 0
        elif relative != current_shard:
            raise PreparationError(
                f"MEDS subject_id {subject_id} appears in more than one event shard"
            )

        source_count += 1
        mapped, skipped = _map_event(adapter, row, relative, strict_numeric_values)
        if skipped:
            skipped_numeric_count += 1
        elif mapped is None:
            unmatched_count += 1
        else:
            current_events.append(mapped)

    if current_id is not None:
        _validate_patient_time_gaps(
            [event.time for event in current_events if event.time is not None],
            allow_large_time_gaps,
        )
        yield (
            current_id,
            current_split,
            current_events,
            source_count,
            unmatched_count,
            skipped_numeric_count,
        )


def _file_backed_tensor(torch: Any, path: Path, *, size: int, dtype: Any) -> Any:
    with path.open("wb") as handle:
        handle.truncate(size * torch.empty((), dtype=dtype).element_size())
    return torch.from_file(str(path), shared=True, size=size, dtype=dtype)


def _build_artifact(
    torch: Any,
    parquet: Any,
    root: Path,
    adapter: Adapter,
    tokenizer: _Tokenizer,
    source_splits: Mapping[int, str],
    selected_labels: Mapping[str, str],
    scratch: Path,
    *,
    calendar_year_origin: int,
    strict_numeric_values: bool,
    allow_large_time_gaps: bool,
) -> tuple[dict[str, object], int, int, int, int, int, int, int, int]:
    fitted = tokenizer.modalities
    by_name = {modality.name: modality for modality in fitted}
    lengths: dict[int, int] = {}
    splits: dict[int, str] = {}
    selected_count = unmatched_count = skipped_numeric_count = 0
    disabled_numeric_events = dropped_short_subjects = 0
    removed_numeric_outliers = clipped_numeric_events = capped_numeric_events = 0
    maximum_year = 0

    calendar_origin = datetime(  # - MEDS uses naive time
        calendar_year_origin, 1, 1
    )
    rows = _iter_event_rows(parquet, root, source_splits, selected_labels)
    for (
        subject_id,
        split,
        events,
        source_count,
        unmatched,
        skipped,
    ) in _iter_mapped_subjects(
        adapter, rows, strict_numeric_values, allow_large_time_gaps
    ):
        selected_count += source_count
        unmatched_count += unmatched
        skipped_numeric_count += skipped
        length = 0
        subject_maximum_year = 0
        for event in sorted(events, key=_event_sort_key):
            modality = by_name.get(event.modality)
            if modality is None:
                disabled_numeric_events += 1
                continue
            if modality.transform is not None:
                assert event.numeric_value is not None
                value, clipped, capped = modality.transform.apply(event.numeric_value)
                if value is None:
                    removed_numeric_outliers += 1
                    continue
                clipped_numeric_events += int(clipped)
                capped_numeric_events += int(capped)
            fields = _calendar_fields(event.time, calendar_year_origin)
            length += 1
            subject_maximum_year = max(subject_maximum_year, fields[4])

        if (events or skipped) and length < 2:
            dropped_short_subjects += 1
        elif length >= 2:
            lengths[subject_id] = length
            splits[subject_id] = split
            maximum_year = max(maximum_year, subject_maximum_year)

    if selected_count == 0:
        raise PreparationError("no events belong to the selected MEDS splits")
    if not lengths:
        raise PreparationError("no subjects have at least two selected events")
    if not any(splits[subject_id] == "train" for subject_id in lengths):
        raise PreparationError("no train subject has at least two selected events")

    subject_ids = sorted(lengths)
    starts: list[int] = []
    total_events = 0
    for subject_id in subject_ids:
        starts.append(total_events)
        total_events += lengths[subject_id]

    tokens = _file_backed_tensor(
        torch, scratch / "tokens.bin", size=total_events, dtype=torch.long
    )
    continuous = _file_backed_tensor(
        torch, scratch / "continuous.bin", size=total_events, dtype=torch.float32
    )
    modalities = _file_backed_tensor(
        torch, scratch / "modalities.bin", size=total_events, dtype=torch.long
    )
    calendar = _file_backed_tensor(
        torch, scratch / "calendar.bin", size=total_events * 7, dtype=torch.long
    ).view(total_events, 7)
    event_time_us = _file_backed_tensor(
        torch, scratch / "event_time_us.bin", size=total_events, dtype=torch.int64
    )
    destination = {
        subject_id: (starts[index], lengths[subject_id])
        for index, subject_id in enumerate(subject_ids)
    }

    rows = _iter_event_rows(parquet, root, source_splits, selected_labels)
    filled: set[Any] = set()
    for subject_id, _, events, _, _, _ in _iter_mapped_subjects(
        adapter, rows, strict_numeric_values, allow_large_time_gaps
    ):
        if subject_id not in destination:
            continue
        filled.add(subject_id)
        encoded: list[tuple[int, float, int, tuple[int, ...], int]] = []
        for event in sorted(events, key=_event_sort_key):
            modality = by_name.get(event.modality)
            if modality is None:
                continue
            result = modality.encode(event)
            if result is None:
                continue
            token, value = result
            encoded.append(
                (
                    token,
                    value,
                    modality.number,
                    _calendar_fields(event.time, calendar_year_origin),
                    _timestamp_microseconds(event.time, calendar_origin),
                )
            )

        start, expected_length = destination[subject_id]
        if len(encoded) != expected_length or any(
            event[3][4] > maximum_year for event in encoded
        ):
            raise PreparationError("MEDS data changed while preparing the artifact")
        stop = start + expected_length
        tokens[start:stop] = torch.tensor(
            [event[0] for event in encoded], dtype=torch.long
        )
        continuous[start:stop] = torch.tensor(
            [event[1] for event in encoded], dtype=torch.float32
        )
        modalities[start:stop] = torch.tensor(
            [event[2] for event in encoded], dtype=torch.long
        )
        calendar[start:stop] = torch.tensor(
            [event[3] for event in encoded], dtype=torch.long
        )
        event_time_us[start:stop] = torch.tensor(
            [event[4] for event in encoded], dtype=torch.int64
        )
    if len(filled) != len(destination):
        raise PreparationError("MEDS data changed while preparing the artifact")

    modality_count = len(fitted)
    modality_name_to_number = {modality.name: modality.number for modality in fitted}
    artifact: dict[str, object] = {
        "artifact_schema": ARTIFACT_SCHEMA,
        "tokens": tokens,
        "continuous_tokens": continuous,
        "modalities": modalities,
        "time_expanded": calendar,
        "event_time_us": event_time_us,
        "sequence_starts": torch.tensor(starts, dtype=torch.long),
        "sequence_lengths": torch.tensor(
            [lengths[subject_id] for subject_id in subject_ids], dtype=torch.long
        ),
        "index": [int(subject_id) for subject_id in subject_ids],
        "split": [splits[subject_id] for subject_id in subject_ids],
        "base_value_per_modality": {
            modality.name: modality.token_count - 1 for modality in fitted
        },
        "cum_base_value_per_modality": {
            modality.number: modality.offset for modality in fitted
        },
        "modality_name_to_number": modality_name_to_number,
        "number_to_modality_name": {
            number: name for name, number in modality_name_to_number.items()
        },
        "vals_per_modality": {
            modality.name: list(range(modality.token_count)) for modality in fitted
        },
        "vocab_size": tokenizer.vocabulary_size,
        "temporal_vocab_size": [8, 25, 61, 13, maximum_year + 2, 32, 2],
        "time_dim_order": list(TIME_DIM_ORDER),
        "number_of_modalities": modality_count,
        "cat_cols": [
            modality.name for modality in fitted if modality.kind == "categorical"
        ],
        "bins": {
            modality.name: list(modality.edges)
            for modality in fitted
            if modality.kind == "numeric"
        },
        "calendar_year_origin": calendar_year_origin,
        "adapter_name": tokenizer.adapter_name,
    }
    # Carry the structured train vocabulary for per-attribute evaluation. Legacy
    # artifacts need no additional metadata and retain their existing contract.
    order_categories = {
        modality.name: [None, *sorted(modality.categories)]
        for modality in fitted if modality.kind == "categorical"
        and any(c.startswith(ORDER_PREFIX) for c in modality.categories)
    }
    if order_categories:
        artifact["medication_order_categories"] = order_categories
    name_categories = {
        modality.name: [None, *sorted(modality.categories)]
        for modality in fitted if modality.kind == "categorical"
        and any(c.startswith(DRUG_NAME_PREFIX) for c in modality.categories)
    }
    if name_categories:
        artifact["medication_name_categories"] = name_categories
    return (
        artifact,
        unmatched_count,
        skipped_numeric_count,
        removed_numeric_outliers,
        clipped_numeric_events,
        capped_numeric_events,
        disabled_numeric_events,
        dropped_short_subjects,
        total_events,
    )


def _save(
    torch: Any, artifact: Mapping[str, object], output: Path, overwrite: bool
) -> None:
    if output.exists() and not overwrite:
        raise PreparationError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    try:
        with _open_private(temporary, "wb") as handle:
            torch.save(dict(artifact), handle)
        _publish(temporary, output, overwrite)
    finally:
        if temporary.exists():
            temporary.unlink()


def prepare(
    meds_root: str | Path,
    adapter_path: str | Path,
    output: str | Path,
    *,
    numeric_bins: int | None = None,
    calendar_year_origin: int = 1880,
    train_split: str = "train",
    tuning_split: str = "tuning",
    held_out_split: str = "held_out",
    tokenizer_path: str | Path | None = None,
    scratch_dir: str | Path | None = None,
    strict_numeric_values: bool = False,
    allow_large_time_gaps: bool = False,
    overwrite: bool = False,
) -> PreparationSummary:
    """Convert one MEDS dataset into the public HealthFormer tensor artifact."""
    if tokenizer_path is not None and (
        numeric_bins is not None or scratch_dir is not None
    ):
        raise PreparationError(
            "--numeric-bins and --scratch-dir cannot be used with --tokenizer"
        )
    numeric_bins = 20 if numeric_bins is None else numeric_bins
    if (
        isinstance(numeric_bins, bool)
        or not isinstance(numeric_bins, int)
        or numeric_bins < 1
    ):
        raise PreparationError("numeric_bins must be a positive integer")
    if (
        isinstance(calendar_year_origin, bool)
        or not isinstance(calendar_year_origin, int)
        or not 1 <= calendar_year_origin <= 9999
    ):
        raise PreparationError("calendar_year_origin must be a valid calendar year")

    output_path = Path(output)
    if output_path.exists() and not overwrite:
        raise PreparationError(f"output already exists: {output_path}")
    root = Path(meds_root)
    if not root.is_dir():
        raise PreparationError(f"MEDS root is not a directory: {root}")
    adapter = Adapter.load(adapter_path)
    selected_labels = _split_labels(train_split, tuning_split, held_out_split)
    parquet = _dependency("pyarrow.parquet")
    source_splits = _read_subject_splits(
        parquet, root / "metadata" / "subject_splits.parquet"
    )
    if tokenizer_path is None:
        tokenizer, _, _, _, _, _ = _fit_tokenizer(
            parquet,
            _dependency("numpy"),
            root,
            adapter,
            _adapter_contents(adapter_path),
            source_splits,
            source_train_split=train_split,
            numeric_bins=numeric_bins,
            scratch_dir=scratch_dir,
            strict_numeric_values=strict_numeric_values,
            allow_large_time_gaps=allow_large_time_gaps,
        )
    else:
        tokenizer = _load_tokenizer(tokenizer_path, adapter, adapter_path, train_split)

    torch = _dependency("torch")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_path.name}.prepare-", dir=output_path.parent
    ) as temporary:
        (
            artifact,
            unmatched,
            skipped_numeric,
            removed_numeric_outliers,
            clipped_numeric,
            capped_numeric,
            disabled_numeric,
            dropped_short,
            event_count,
        ) = _build_artifact(
            torch,
            parquet,
            root,
            adapter,
            tokenizer,
            source_splits,
            selected_labels,
            Path(temporary),
            calendar_year_origin=calendar_year_origin,
            strict_numeric_values=strict_numeric_values,
            allow_large_time_gaps=allow_large_time_gaps,
        )
        _save(torch, artifact, output_path, overwrite)
    padding = int(artifact["number_of_modalities"])
    return PreparationSummary(
        output=str(output_path),
        subjects=len(artifact["index"]),
        events=event_count,
        unmatched_events=unmatched,
        skipped_numeric_events=skipped_numeric,
        removed_numeric_outlier_events=removed_numeric_outliers,
        clipped_numeric_events=clipped_numeric,
        capped_numeric_events=capped_numeric,
        disabled_numeric_events=disabled_numeric,
        dropped_short_subjects=dropped_short,
        modalities=padding,
        vocabulary_size=int(artifact["vocab_size"]),
        sequence_length=int(artifact["sequence_lengths"].max()),
    )
