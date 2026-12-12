# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fit full-cohort frozen HealthFormer probes with train-only selection."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from healthformer_meds.evaluation import BooleanLabel, write_binary_predictions

os.umask(0o077)

ROOT = Path(os.environ.get("HEALTHFORMER_PROBE_ROOT", "."))
TASK = os.environ.get("HEALTHFORMER_PROBE_TASK", "")
ARMS = ("random_init", "pretrained")
CS = (0.001, 0.01, 0.1, 1.0, 10.0)
ASSIGNMENTS = Path(
    os.environ.get("HEALTHFORMER_PROBE_ASSIGNMENTS", "assignments.parquet")
)
EXPECTED_TASK_COMMIT = "60b678c4b19c5075c6f134dee28ec4d4896ce703"
SEED = 20261017


@dataclass(frozen=True)
class ProbeInputs:
    """One validated in-memory snapshot; fitting never reopens input files."""

    root: Path
    assignments_path: Path
    manifest: dict
    assignments: pa.Table
    tables: dict[str, pa.Table]


def load_inputs(root, assignments, *, assignment_table=None, manifest=None):
    root, assignments = Path(root).resolve(), Path(assignments).resolve()
    if manifest is None:
        manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema") != "healthformer.workflow.representations.v2":
        raise RuntimeError("Unsupported representation manifest; re-export with the current workflow")
    if manifest.get("held_out_used") is not False:
        raise RuntimeError("representation export did not exclude held_out")
    reference_root = root / "references"
    if (reference_root.is_symlink() or not reference_root.is_dir()
            or stat.S_IMODE(reference_root.stat().st_mode) != 0o700):
        raise RuntimeError("Representation references need a private ordinary references directory")
    tables = {}
    for name in ARMS:
        reference = manifest.get("exports", {}).get(name, {}).get("reference")
        if reference != f"references/{name}.parquet":
            raise RuntimeError(f"Missing independent reference for {name}; re-export the representations")
        path, reference_path = root / f"{name}.parquet", root / reference
        if reference_path.is_symlink() or not reference_path.is_file():
            raise RuntimeError(f"{name} representation reference must be an ordinary file")
        if path.samefile(reference_path):
            raise RuntimeError(f"{name} representation reference is not an independent copy")
        tables[name] = pq.read_table(path)
        expected = pq.read_table(reference_path)
        if not tables[name].equals(expected, check_metadata=True):
            raise RuntimeError(f"{name} representation disagrees with its preserved reference")
    if assignment_table is None:
        assignment_table = pq.read_table(assignments)
    return ProbeInputs(root, assignments, manifest, assignment_table, tables)


def read_arm(table: pa.Table) -> tuple[pa.Table, np.ndarray]:
    values = table["representation"].combine_chunks().values.to_numpy()
    width = table.schema.field("representation").type.list_size
    return table, values.reshape(table.num_rows, width).astype(np.float32, copy=False)


def metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    return {
        "average_precision": float(average_precision_score(y, probability)),
        "auroc": float(roc_auc_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability)),
    }


def output_labels(table: pa.Table, selected: np.ndarray) -> list[BooleanLabel]:
    rows = (
        table.select(["subject_id", "prediction_time", "boolean_value", "split"])
        .filter(pa.array(selected))
        .to_pylist()
    )
    return [
        BooleanLabel(
            int(row["subject_id"]),
            row["prediction_time"],
            bool(row["boolean_value"]),
            str(row["split"]),
        )
        for row in rows
    ]


def main(*, inputs: ProbeInputs | None = None) -> None:
    if "HEALTHFORMER_PROBE_ASSIGNMENTS_SHA256" in os.environ:
        raise RuntimeError("Legacy expected-assignment setting is unsupported; use the explicit assignment file")
    manifest_path = ROOT / "probe_results.json"
    protocol_path = ROOT / "protocol" / "healthformer_full_probe.py"
    destinations = [
        manifest_path,
        ROOT / "prevalence_predictions.parquet",
        protocol_path,
    ]
    destinations.extend(ROOT / f"{name}_probe_predictions.parquet" for name in ARMS)
    if existing := [str(path) for path in destinations if path.exists()]:
        raise FileExistsError(f"refusing to overwrite {existing}")
    export_manifest_path = ROOT / "manifest.json"
    if inputs is None:
        inputs = load_inputs(ROOT, ASSIGNMENTS)
    if inputs.root != ROOT.resolve() or inputs.assignments_path != ASSIGNMENTS.resolve():
        raise RuntimeError("Validated probe inputs refer to different source paths")
    export_manifest = inputs.manifest
    if export_manifest.get("task") != TASK:
        raise RuntimeError("probe task disagrees with representation manifest")
    if export_manifest.get("task_definition_commit") != EXPECTED_TASK_COMMIT:
        raise RuntimeError("representation manifest has the wrong task commit")
    if export_manifest.get("held_out_used") is not False:
        raise RuntimeError("representation export did not exclude held_out")
    protocol_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    shutil.copy2(__file__, protocol_path)
    os.chmod(protocol_path, 0o600)

    tables: dict[str, pa.Table] = {}
    matrices: dict[str, np.ndarray] = {}
    for name in ARMS:
        tables[name], matrices[name] = read_arm(inputs.tables[name])
    reference = tables[ARMS[0]].drop(["representation"])
    if not reference.equals(tables[ARMS[1]].drop(["representation"])):
        raise RuntimeError("representation arms contain different label rows")
    keys = list(
        zip(
            reference["subject_id"].to_pylist(),
            reference["prediction_time"].to_pylist(),
            strict=True,
        )
    )
    if len(keys) != len(set(keys)):
        raise RuntimeError("representation input contains duplicate prediction keys")
    if any(not np.isfinite(matrix).all() for matrix in matrices.values()):
        raise RuntimeError("representation input contains non-finite values")

    splits = np.asarray(reference["split"].to_pylist())
    if set(splits) != {"train", "tuning"}:
        raise RuntimeError("the probe input must contain only train and tuning")
    train = splits == "train"
    tuning = splits == "tuning"
    y = np.asarray(reference["boolean_value"].to_pylist(), dtype=np.int64)
    subject_ids = np.asarray(reference["subject_id"].to_pylist(), dtype=np.int64)
    train_subjects = set(subject_ids[train].tolist())
    tuning_subjects = set(subject_ids[tuning].tolist())
    if train_subjects & tuning_subjects:
        raise RuntimeError("train and tuning subjects overlap")
    assignment_table = inputs.assignments
    assignment = dict(
        zip(
            assignment_table["subject_id"].to_pylist(),
            assignment_table["inner_split"].to_pylist(),
            strict=True,
        )
    )
    if len(assignment) != assignment_table.num_rows or set(map(int, assignment)) != train_subjects:
        raise RuntimeError("shared assignment does not exactly cover train subjects")
    if set(assignment.values()) != {"inner_train", "inner_tuning"}:
        raise RuntimeError("shared assignment must use inner_train and inner_tuning only")
    inner_split = np.asarray(
        [assignment.get(int(subject), "canonical_tuning") for subject in subject_ids]
    )
    inner_train = train & (inner_split == "inner_train")
    inner_tuning = train & (inner_split == "inner_tuning")
    if not inner_train.any() or not inner_tuning.any():
        raise RuntimeError("shared assignment produced an empty inner split")
    if set(subject_ids[inner_train]) & set(subject_ids[inner_tuning]):
        raise RuntimeError("inner train and tuning subjects overlap")
    labels = output_labels(reference, tuning)

    train_prevalence = float(y[train].mean())
    prevalence_probability = np.full(tuning.sum(), train_prevalence)
    write_binary_predictions(
        ROOT / "prevalence_predictions.parquet", labels, prevalence_probability
    )
    report = {
        "schema_version": 2,
        "purpose": "Frozen full-cohort development probes; tuning only",
        "task": TASK,
        "task_definition_commit": EXPECTED_TASK_COMMIT,
        "held_out_used": False,
        "canonical_tuning_used_for_model_selection": False,
        "selection_protocol": (
            "Select C independently for each arm by AUPRC on the shared "
            "patient-group inner-tuning subset of canonical train; refit on "
            "all canonical train, then evaluate canonical tuning once"
        ),
        "selection_metric": "sklearn average precision",
        "candidate_c": CS,
        "assignment": {
            "path": str(ASSIGNMENTS),
            "rows": assignment_table.num_rows,
            "validation": "single validated in-memory assignment snapshot",
        },
        "seed": SEED,
        "rows": {"train": int(train.sum()), "tuning": int(tuning.sum())},
        "subjects": {
            "train": len(train_subjects),
            "tuning": len(tuning_subjects),
        },
        "positives": {
            "train": int(y[train].sum()),
            "tuning": int(y[tuning].sum()),
        },
        "inner_selection": {
            "rows": {
                "train": int(inner_train.sum()),
                "tuning": int(inner_tuning.sum()),
            },
            "subjects": {
                "train": len(set(subject_ids[inner_train].tolist())),
                "tuning": len(set(subject_ids[inner_tuning].tolist())),
            },
            "positives": {
                "train": int(y[inner_train].sum()),
                "tuning": int(y[inner_tuning].sum()),
            },
        },
        "prevalence": {
            "train": train_prevalence,
            "tuning_metrics": metrics(y[tuning], prevalence_probability),
        },
        "arms": {},
        "representation_manifest": {
            "path": str(export_manifest_path),
            "schema": export_manifest["schema"],
            "validation": "exact Arrow content comparison against independent private references",
        },
        "protocol": {
            "path": str(protocol_path),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pyarrow": importlib.metadata.version("pyarrow"),
            "scipy": importlib.metadata.version("scipy"),
            "scikit-learn": importlib.metadata.version("scikit-learn"),
        },
    }
    for name in ARMS:
        candidates = {}
        for c in CS:
            selector = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, max_iter=5_000, random_state=SEED),
            )
            selector.fit(matrices[name][inner_train], y[inner_train])
            if int(selector[-1].n_iter_[0]) >= selector[-1].max_iter:
                raise RuntimeError(f"{name} selector did not converge for C={c}")
            probability = selector.predict_proba(matrices[name][inner_tuning])[:, 1]
            candidates[str(c)] = metrics(y[inner_tuning], probability)
        selected_c = max(
            CS, key=lambda c: (candidates[str(c)]["average_precision"], -c)
        )
        estimator = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=selected_c, max_iter=5_000, random_state=SEED),
        )
        estimator.fit(matrices[name][train], y[train])
        if int(estimator[-1].n_iter_[0]) >= estimator[-1].max_iter:
            raise RuntimeError(f"{name} logistic regression did not converge")
        probability = estimator.predict_proba(matrices[name][tuning])[:, 1]
        write_binary_predictions(
            ROOT / f"{name}_probe_predictions.parquet", labels, probability
        )
        report["arms"][name] = {
            "input": str(ROOT / f"{name}.parquet"),
            "selection_candidates": candidates,
            "logistic_regression_c": selected_c,
            "tuning_metrics": metrics(y[tuning], probability),
            "iterations": int(estimator[-1].n_iter_[0]),
        }

    manifest_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.chmod(manifest_path, 0o600)
    print(json.dumps(report["arms"], sort_keys=True))


if __name__ == "__main__":
    main()
