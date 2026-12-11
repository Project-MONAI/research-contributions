#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public MEDS training and frozen-probe workflow; all generated inputs stay local."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import stat
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
TASK_COMMIT = "60b678c4b19c5075c6f134dee28ec4d4896ce703"


def preserve_representation(path, directory):
    """Keep an independent private reference for exact content validation."""
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or stat.S_IMODE(directory.stat().st_mode) != 0o700:
        raise ValueError("Representation reference directory must be a private ordinary directory")
    reference = directory / path.name
    created = False
    try:
        with path.open("rb") as source, reference.open("xb") as target:
            created = True
            shutil.copyfileobj(source, target)
        reference.chmod(0o400)
    except Exception:
        if created:
            reference.unlink(missing_ok=True)
        raise
    return reference


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def initialize(config):
    import torch
    from lightning.fabric import Fabric
    from omegaconf import OmegaConf

    import model
    import runtime
    import trainer_data
    from trainer import Trainer

    cfg = OmegaConf.create(config)
    if int(cfg.num_gpus) != 1 or str(cfg.precision) != "bf16":
        raise ValueError("This workflow supports one GPU with precision=bf16")
    if cfg.get("compile") or cfg.get("use_dedicated_sink_token"):
        raise ValueError("This workflow requires compile=false and no dedicated sink")
    if cfg.evaluation_split != "tuning" or cfg.max_samples is not None:
        raise ValueError("Use evaluation_split=tuning and max_samples=null")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("Training/export requires a CUDA GPU with BF16 support")
    fabric = Fabric(accelerator="cuda", devices=1, precision="bf16")
    runtime.fabric = trainer_data.fabric = model.fabric = fabric
    trainer_data.seed = cfg.seed
    fabric.launch()
    fabric.seed_everything(cfg.seed)
    runtime.configure_metrics(cfg.metrics_dir)
    return Trainer(cfg, fabric, augment_all=False), fabric


def train(args):
    import torch
    from omegaconf import OmegaConf

    from config import config as defaults

    cfg = OmegaConf.merge(OmegaConf.create(defaults), OmegaConf.load(args.config))
    cfg.update(
        data_path=str(args.artifact.resolve()),
        stats_dir=str(args.output / "stats"),
        metrics_dir=str(args.output / "logs"),
        checkpoint_dir=str(args.output / "checkpoints"),
    )
    if cfg.evaluate:
        raise ValueError(
            "Set evaluate=false; this wrapper runs native evaluation explicitly"
        )
    trainer, _ = initialize(cfg)

    # Preserve the actual initialization, rather than reconstructing it from a seed later.
    def save_weights(name):
        torch.save(
            {k: v.detach().cpu() for k, v in trainer.model.state_dict().items()},
            args.output / name,
        )

    save_weights("initial.pt")
    write_json(
        args.output / "config.json",
        OmegaConf.to_container(trainer.config, resolve=True),
    )
    trainer.train()
    save_weights("weights.pt")
    # Native next-value evaluation is separate from optional longitudinal experiments.
    trainer.evaluate()
    write_json(
        args.output / "run.json",
        {
            "schema": "healthformer.workflow.run.v2",
            "artifact": str(args.artifact.resolve()),
            "config": "config.json",
            "initial_weights": "initial.pt",
            "weights": "weights.pt",
            "workflow_source": str(Path(__file__).resolve()),
            "purpose": "Epoch-based MEDS training example",
        },
    )


def export(args):
    from functools import partial

    import torch
    from torch.utils.data import DataLoader, Subset

    from dataset import collate_sequences
    from healthformer_meds.evaluation import (
        LabeledAsOfDataset,
        export_frozen_representations,
        load_boolean_labels,
        write_representations,
    )

    cfg = json.loads(args.config.read_text())
    if "config" in cfg:  # Nested configuration wrapper.
        cfg = cfg["config"]
    cfg.update(
        data_path=str(args.artifact.resolve()),
        stats_dir=str(args.stats.resolve()),
        metrics_dir=str(args.output / "logs"),
        compile=False,
        data_stats_only=False,
    )
    for kind in ("modality_stats", "min_max_stats"):
        path = (
            args.stats
            / kind
            / f"{kind}_{cfg['dataset_version']}_pct_{cfg['percent_test']}.pt"
        )
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing training statistics; refusing to refit for export: {path}"
            )
    trainer, fabric = initialize(cfg)
    data = torch.load(args.artifact, map_location="cpu", mmap=True, weights_only=False)
    labels = load_boolean_labels(args.labels, data, splits=("train", "tuning"))
    view = LabeledAsOfDataset(data, labels, max_events=cfg["max_seq_length"])
    order = sorted(
        range(len(view)), key=lambda i: (view.metadata[i]["retained_events"], i)
    )
    loader = DataLoader(
        Subset(view, order),
        batch_size=args.batch_size,
        num_workers=0,
        collate_fn=partial(
            collate_sequences, modality_padding_value=trainer.mask_modality_val
        ),
    )
    for name, path in [
        ("random_init", args.initial_weights),
        ("pretrained", args.weights),
    ]:
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        trainer.model.load_state_dict(state, strict=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rows, values = export_frozen_representations(
                trainer.model, loader, view.metadata, device=fabric.device
            )
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite exported representations")
        write_representations(args.output / f"{name}.parquet", rows, values)
        preserve_representation(
            args.output / f"{name}.parquet", args.output / "references"
        )
    write_json(
        args.output / "manifest.json",
        {
            "schema": "healthformer.workflow.representations.v2",
            "task": args.task,
            "task_definition_commit": args.task_commit,
            "held_out_used": False,
            "representation_mode": "released_no_sink_shifted_prefix_mean_v1",
            "input_artifact": str(args.artifact.resolve()),
            "config": str(args.config.resolve()),
            "checkpoint": str(args.weights.resolve()),
            "initial_weights": str(args.initial_weights.resolve()),
            "context": cfg["max_seq_length"],
            "batch_size": args.batch_size,
            "labels": [
                str(p.relative_to(args.labels))
                for split in ("train", "tuning")
                for p in sorted((args.labels / split).rglob("*.parquet"))
            ],
            "stats": [
                str(p.relative_to(args.stats))
                for p in sorted(args.stats.rglob("*.pt"))
            ],
            "exports": {
                name: {"reference": f"references/{name}.parquet"}
                for name in ("random_init", "pretrained")
            },
            "availability_caveat": "Retrospective occurrence-time cutoffs, not prospective validation",
        },
    )


def fit(args):
    import pyarrow.parquet as pq

    root = args.representations.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("held_out_used") is not False:
        raise ValueError("Probe manifest must explicitly exclude held_out")
    table = pq.read_table(
        root / "random_init.parquet", columns=["subject_id", "split", "boolean_value"]
    )
    rows = table.to_pylist()
    if {r["split"] for r in rows} != {"train", "tuning"}:
        raise ValueError("Clinical probes require exactly train and tuning")
    for split in ("train", "tuning"):
        if {r["boolean_value"] for r in rows if r["split"] == split} != {False, True}:
            raise ValueError(
                f"Both label classes are required in {split}; no fallback is substituted"
            )
    if args.assignments is None:
        raise ValueError("Explicit --assignments is required; reuse the archived train-only split")
    assignments = args.assignments.resolve()
    assignment_table = pq.read_table(assignments)
    assignment_rows = assignment_table.to_pylist()
    assigned = {r["subject_id"]: r["inner_split"] for r in assignment_rows}
    subjects = {r["subject_id"] for r in rows if r["split"] == "train"}
    if len(assigned) != len(assignment_rows) or set(assigned) != subjects:
        raise ValueError("Assignments must cover each training patient exactly once")
    if set(assigned.values()) != {"inner_train", "inner_tuning"}:
        raise ValueError("Assignments must use inner_train and inner_tuning only")
    for split in ("inner_train", "inner_tuning"):
        if {
            r["boolean_value"]
            for r in rows
            if r["split"] == "train" and assigned[r["subject_id"]] == split
        } != {False, True}:
            raise ValueError(
                f"Both label classes are required in {split}; no fallback is substituted"
            )
    # Reuse the fitter's patient isolation, C grid, convergence checks,
    # prevalence arm, refit, and metrics with one validated input snapshot.
    path = REPO / "experiments/clinical_probe.py"
    spec = importlib.util.spec_from_file_location("healthformer_public_probe", path)
    probe = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = probe
    spec.loader.exec_module(probe)
    probe.ROOT, probe.TASK = root, manifest["task"]
    probe.EXPECTED_TASK_COMMIT = manifest["task_definition_commit"]
    probe.ASSIGNMENTS = assignments
    inputs = probe.load_inputs(
        root, assignments, assignment_table=assignment_table, manifest=manifest
    )
    probe.main(inputs=inputs)


def labels(args):
    """Apply caller-supplied ACES definitions to canonical train/tuning only."""
    import copy
    from tempfile import TemporaryDirectory

    import pyarrow as pa
    import pyarrow.parquet as pq
    from aces.config import TaskExtractorConfig
    from aces.predicates import get_predicates_df
    from aces.query import query
    from omegaconf import DictConfig

    split_table = pq.read_table(args.meds / "metadata/subject_splits.parquet")
    split_rows = split_table.select(["subject_id", "split"]).to_pylist()
    split_by_id = {r["subject_id"]: r["split"] for r in split_rows}
    if len(split_by_id) != len(split_rows):
        raise ValueError("Duplicate patients in source split metadata")
    allowed = {s for s, split in split_by_id.items() if split in {"train", "tuning"}}
    task = TaskExtractorConfig.load(args.task_config, args.predicates)
    schema = pa.schema(
        [
            ("subject_id", pa.int64()),
            ("prediction_time", pa.timestamp("us")),
            ("boolean_value", pa.bool_()),
        ]
    )
    seen = set()
    counts = {split: 0 for split in ("train", "tuning")}
    for split in counts:
        (args.output / split).mkdir()
    # Subjects must occupy one complete shard, as for HealthFormer preparation.
    with TemporaryDirectory(dir=args.output) as scratch:
        for number, shard in enumerate(sorted((args.meds / "data").rglob("*.parquet"))):
            source = pq.ParquetFile(shard).read(columns=["subject_id"])
            ids = set(source["subject_id"].to_pylist()) & allowed
            if ids & seen:
                raise ValueError("A patient occurs in multiple MEDS shards")
            seen.update(ids)
            if not ids:
                continue
            selected = pq.read_table(shard, filters=[("subject_id", "in", sorted(ids))])
            temporary = Path(scratch) / "events.parquet"
            pq.write_table(selected, temporary)
            local_task = copy.deepcopy(task)
            predicates = get_predicates_df(
                local_task, DictConfig({"standard": "meds", "path": str(temporary)})
            )
            result = query(local_task, predicates)
            rows = (
                []
                if result.is_empty()
                else result.select(
                    ["subject_id", "index_timestamp", "label"]
                ).to_dicts()
            )
            if any(r["label"] is None for r in rows):
                raise ValueError("ACES produced a null label")
            for split in counts:
                values = [
                    {
                        "subject_id": r["subject_id"],
                        "prediction_time": r["index_timestamp"],
                        "boolean_value": bool(r["label"]),
                    }
                    for r in rows
                    if split_by_id[r["subject_id"]] == split
                ]
                table = pa.Table.from_pylist(values, schema=schema)
                pq.write_table(table, args.output / split / f"{number}.parquet")
                counts[split] += len(values)
    if not all(counts.values()):
        raise ValueError(
            "Task produced an empty train or tuning cohort; no fallback cohort is substituted"
        )
    write_json(
        args.output / "labels.json",
        {
            "schema": "healthformer.workflow.labels.v2",
            "task_config": str(args.task_config.resolve()),
            "predicates": str(args.predicates.resolve()),
            "subject_splits": str(args.meds / "metadata/subject_splits.parquet"),
            "source_shards": [
                str(p.relative_to(args.meds))
                for p in sorted((args.meds / "data").rglob("*.parquet"))
            ],
            "rows": counts,
            "held_out_used": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser(
        "train", help="Train a local example and save initial/final weights"
    )
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser(
        "export", help="Export random/pretrained train+tuning representations"
    )
    for flag in [
        "config",
        "artifact",
        "stats",
        "labels",
        "weights",
        "initial-weights",
        "output",
    ]:
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--task-commit", default=TASK_COMMIT)
    p.add_argument("--batch-size", type=int, default=2)
    p = commands.add_parser(
        "fit", help="Fit the reviewed frozen logistic probes on CPU"
    )
    p.add_argument("--representations", type=Path, required=True)
    p.add_argument(
        "--assignments", type=Path, required=True,
        help="Reuse explicit archived train-only assignments; no automatic split is generated"
    )
    p = commands.add_parser(
        "labels", help="Run external ACES task definitions on train+tuning MEDS"
    )
    for flag in ["meds", "task-config", "predicates", "output"]:
        p.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command in {"train", "export", "labels"}:
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    {"train": train, "export": export, "fit": fit, "labels": labels}[args.command](args)


if __name__ == "__main__":
    main()
