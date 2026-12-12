# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native metrics for the MEDS training workflow.

Training orchestration supplies the trainer, split, baseline and output paths.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from healthformer_meds.targets import prediction_target_mask
from healthformer_meds.medication import ORDER_FIELDS, order_attribute_counts

CONTEXT = 2048

# Runtime interfaces used by training orchestration.
from lightning.fabric import Fabric  # noqa: F401
from lightning.fabric.strategies import DDPStrategy  # noqa: F401

import model as healthformer_model  # noqa: F401
import runtime as healthformer_runtime  # noqa: F401
import trainer_data as healthformer_trainer_data  # noqa: F401
from trainer import Trainer  # noqa: F401


def json_number(value):
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.detach().item()
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = float(value)
        return value if math.isfinite(value) else None
    return None


def modality_specs(trainer):
    specs = {}
    for name, mod_num in trainer.modality_name_to_number.items():
        local_ids = sorted(int(x) for x in trainer.vals_per_modality[name])
        if local_ids != list(range(len(local_ids))):
            raise RuntimeError(f"Non-contiguous local vocabulary for {name}")
        specs[name] = {
            "modality": int(mod_num),
            "offset": int(trainer.cum_base_value_per_modality[mod_num]),
            "size": len(local_ids),
            "categorical": name in trainer.cat_cols,
            "numeric": name in trainer.mod2bininfo,
        }
    return specs


def fit_naive_baseline(trainer, specs):
    started = time.perf_counter()
    counts = {
        name: torch.zeros(spec["size"], dtype=torch.int64)
        for name, spec in specs.items()
    }
    numeric_chunks = {name: [] for name, spec in specs.items() if spec["numeric"]}
    target_count = 0

    for row_number, dataset_index in enumerate(trainer.train_dataset_index, start=1):
        tokens, continuous, modalities, _, _ = trainer.dataset.get_subject(
            dataset_index, augment=False
        )
        if tokens.numel() <= 1:
            continue
        tokens = tokens[1:]
        continuous = continuous[1:]
        modalities = modalities[1:]
        eligible = prediction_target_mask(
            modalities, trainer.modality_name_to_number, trainer.mask_modality_val, trainer.config, tokens=tokens)
        tokens, continuous, modalities = tokens[eligible], continuous[eligible], modalities[eligible]
        target_count += int(tokens.numel())
        for name, spec in specs.items():
            selected = modalities == spec["modality"]
            if not selected.any():
                continue
            local = tokens[selected].long() - spec["offset"]
            if int(local.min()) < 0 or int(local.max()) >= spec["size"]:
                raise RuntimeError(f"Out-of-range target for {name}")
            counts[name] += torch.bincount(local, minlength=spec["size"])
            if spec["numeric"]:
                values = continuous[selected].float()
                values = values[torch.isfinite(values)]
                if values.numel():
                    numeric_chunks[name].append(values.cpu())
        if row_number % 1000 == 0:
            print(f"BASELINE_SCAN subjects={row_number}", flush=True)

    params = {}
    for name, spec in specs.items():
        count = counts[name]
        smoothed = count.double() + 1.0
        probability = smoothed / smoothed.sum()
        order = torch.argsort(count, descending=True, stable=True)
        item = {
            "counts": count,
            "log_probability": probability.log(),
            "top1": order[:1],
            "top5": order[: min(5, spec["size"])],
            "training_targets": int(count.sum()),
        }
        if spec["numeric"]:
            values = (
                torch.cat(numeric_chunks[name])
                if numeric_chunks[name]
                else torch.empty(0)
            )
            if values.numel() == 0:
                raise RuntimeError(f"No numeric training values for {name}")
            item.update(
                {
                    "median": float(values.median()),
                    "mean": float(values.mean()),
                    "std": float(values.std(unbiased=True).clamp_min(1e-8)),
                }
            )
        params[name] = item

    elapsed = time.perf_counter() - started
    print(
        "BASELINE_FIT_DONE "
        + json.dumps({"targets": target_count, "seconds": elapsed}, sort_keys=True),
        flush=True,
    )
    return params, {"training_targets": target_count, "fit_seconds": elapsed}


def empty_modality_metrics():
    return defaultdict(float)


def safe_ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def safe_perplexity(cross_entropy):
    return (
        float(math.exp(cross_entropy))
        if cross_entropy is not None and cross_entropy < 80
        else None
    )


def finish_eval(raw, specs, baseline_params, seconds, phase):
    total = int(raw["total_count"])
    model_global_ce = safe_ratio(raw["global_ce_sum"], total)
    model_cond_ce = safe_ratio(raw["conditional_ce_sum"], total)
    baseline_cond_ce = safe_ratio(raw["baseline_ce_sum"], total)

    result = {
        "phase": phase,
        "subjects": int(raw["subjects"]),
        "targets": total,
        "seconds": seconds,
        "targets_per_second": safe_ratio(total, seconds),
        "model": {
            "global_cross_entropy": model_global_ce,
            "global_perplexity": safe_perplexity(model_global_ce),
            "global_top1": safe_ratio(raw["global_top1"], total),
            "global_top5": safe_ratio(raw["global_top5"], total),
            "modality_conditioned_cross_entropy": model_cond_ce,
            "modality_conditioned_perplexity": safe_perplexity(model_cond_ce),
        },
        "baseline": {
            "modality_conditioned_cross_entropy": baseline_cond_ce,
            "modality_conditioned_perplexity": safe_perplexity(baseline_cond_ce),
        },
        "categorical": {"modalities": {}},
        "numeric": {"modalities": {}},
    }

    categorical_names = [name for name, spec in specs.items() if spec["categorical"]]
    nontrivial_names = [
        name
        for name in categorical_names
        if name not in {"birth_event", "hospital_admission"}
    ]
    numeric_names = [name for name, spec in specs.items() if spec["numeric"]]

    cat_sums = defaultdict(float)
    nontrivial_model_top1 = []
    nontrivial_model_top5 = []
    nontrivial_baseline_top1 = []
    nontrivial_baseline_top5 = []
    for name in categorical_names:
        metric = raw["per_modality"][name]
        count = int(metric["count"])
        known_count = int(metric["known_count"])
        seen_count = int(metric["pilot_seen_count"])
        unseen_count = int(metric["pilot_unseen_count"])
        unknown_count = int(metric["unknown_count"])
        item = {
            "targets": count,
            "tokenizer_unknown_count": unknown_count,
            "tokenizer_unknown_rate": safe_ratio(unknown_count, count),
            "pilot_unseen_count": unseen_count,
            "pilot_unseen_rate": safe_ratio(unseen_count, known_count),
            "model": {
                "conditional_cross_entropy": safe_ratio(
                    metric["conditional_ce_sum"], count
                ),
                "top1": safe_ratio(metric["model_top1"], count),
                "top5": safe_ratio(metric["model_top5"], count),
                "known_top1": safe_ratio(metric["model_known_top1"], known_count),
                "known_top5": safe_ratio(metric["model_known_top5"], known_count),
                "pilot_seen_top1": safe_ratio(metric["model_seen_top1"], seen_count),
                "pilot_unseen_top1": safe_ratio(
                    metric["model_unseen_top1"], unseen_count
                ),
            },
            "baseline": {
                "conditional_cross_entropy": safe_ratio(
                    metric["baseline_ce_sum"], count
                ),
                "top1": safe_ratio(metric["baseline_top1"], count),
                "top5": safe_ratio(metric["baseline_top5"], count),
                "known_top1": safe_ratio(metric["baseline_known_top1"], known_count),
                "known_top5": safe_ratio(metric["baseline_known_top5"], known_count),
            },
        }
        result["categorical"]["modalities"][name] = item
        for key in (
            "count",
            "known_count",
            "model_top1",
            "model_top5",
            "model_known_top1",
            "model_known_top5",
            "baseline_top1",
            "baseline_top5",
            "baseline_known_top1",
            "baseline_known_top5",
            "unknown_count",
            "pilot_unseen_count",
        ):
            cat_sums[key] += metric[key]
        if name in nontrivial_names and count:
            nontrivial_model_top1.append(item["model"]["top1"])
            nontrivial_model_top5.append(item["model"]["top5"])
            nontrivial_baseline_top1.append(item["baseline"]["top1"])
            nontrivial_baseline_top5.append(item["baseline"]["top5"])

    cat_count = int(cat_sums["count"])
    cat_known = int(cat_sums["known_count"])
    result["categorical"].update(
        {
            "targets": cat_count,
            "model_micro_top1": safe_ratio(cat_sums["model_top1"], cat_count),
            "model_micro_top5": safe_ratio(cat_sums["model_top5"], cat_count),
            "model_known_micro_top1": safe_ratio(
                cat_sums["model_known_top1"], cat_known
            ),
            "model_known_micro_top5": safe_ratio(
                cat_sums["model_known_top5"], cat_known
            ),
            "baseline_micro_top1": safe_ratio(cat_sums["baseline_top1"], cat_count),
            "baseline_micro_top5": safe_ratio(cat_sums["baseline_top5"], cat_count),
            "baseline_known_micro_top1": safe_ratio(
                cat_sums["baseline_known_top1"], cat_known
            ),
            "baseline_known_micro_top5": safe_ratio(
                cat_sums["baseline_known_top5"], cat_known
            ),
            "model_nontrivial_macro_top1": mean_or_none(nontrivial_model_top1),
            "model_nontrivial_macro_top5": mean_or_none(nontrivial_model_top5),
            "baseline_nontrivial_macro_top1": mean_or_none(nontrivial_baseline_top1),
            "baseline_nontrivial_macro_top5": mean_or_none(nontrivial_baseline_top5),
            "tokenizer_unknown_rate": safe_ratio(cat_sums["unknown_count"], cat_count),
            "pilot_unseen_rate_known_targets": safe_ratio(
                cat_sums["pilot_unseen_count"], cat_known
            ),
        }
    )

    model_z_maes = []
    baseline_z_maes = []
    for name in numeric_names:
        metric = raw["per_modality"][name]
        count = int(metric["count"])
        std = baseline_params[name]["std"]
        model_mae = safe_ratio(metric["model_abs_error"], count)
        baseline_mae = safe_ratio(metric["baseline_abs_error"], count)
        model_mse = safe_ratio(metric["model_squared_error"], count)
        baseline_mse = safe_ratio(metric["baseline_squared_error"], count)
        correlation = None
        if count:
            covariance = (
                metric["sum_pred_true"] - metric["sum_pred"] * metric["sum_true"] / count
            )
            pred_var = metric["sum_pred_sq"] - metric["sum_pred"] ** 2 / count
            true_var = metric["sum_true_sq"] - metric["sum_true"] ** 2 / count
            denominator = math.sqrt(max(pred_var, 0.0) * max(true_var, 0.0))
            correlation = covariance / denominator if denominator > 0 else None
        item = {
            "targets": count,
            "train_median_baseline": baseline_params[name]["median"],
            "train_std": std,
            "model": {
                "mae": model_mae,
                "mse": model_mse,
                "z_mae": None if model_mae is None else model_mae / std,
                "pearson": correlation,
                "conditional_cross_entropy": safe_ratio(
                    metric["conditional_ce_sum"], count
                ),
            },
            "baseline": {
                "median_mae": baseline_mae,
                "median_mse": baseline_mse,
                "median_z_mae": None if baseline_mae is None else baseline_mae / std,
                "conditional_cross_entropy": safe_ratio(
                    metric["baseline_ce_sum"], count
                ),
            },
        }
        result["numeric"]["modalities"][name] = item
        # Labs without evaluation targets are reported but left out of macro averages.
        if count:
            model_z_maes.append(item["model"]["z_mae"])
            baseline_z_maes.append(item["baseline"]["median_z_mae"])

    result["numeric"].update(
        {
            "targets": int(
                sum(raw["per_modality"][name]["count"] for name in numeric_names)
            ),
            "model_macro_z_mae": (
                float(np.mean(model_z_maes)) if model_z_maes else None
            ),
            "baseline_median_macro_z_mae": (
                float(np.mean(baseline_z_maes)) if baseline_z_maes else None
            ),
        }
    )
    if "medication_attributes" in raw:
        attrs = raw["medication_attributes"]
        result["medication_orders"] = {
            "targets": attrs["targets"],
            "known_target_orders": attrs["known_target_orders"],
            "whole_order_accuracy": safe_ratio(attrs["whole_order_correct"], attrs["targets"]),
            "whole_order_correct": attrs["whole_order_correct"],
            "scope": ("attributes: known train-vocabulary target orders, missing attributes "
                      "unscored; whole_order_accuracy: all medication targets, "
                      "out-of-vocabulary orders counted as misses"),
            "attributes": {name: {**attrs[name], "accuracy": safe_ratio(
                attrs[name]["correct"], attrs[name]["count"])} for name in ORDER_FIELDS},
        }
    return result


@torch.inference_mode()
def evaluate(trainer, specs, baseline_params, phase):
    trainer.model.eval()
    started = time.perf_counter()
    raw = {
        "subjects": 0,
        "total_count": 0,
        "global_ce_sum": 0.0,
        "global_top1": 0,
        "global_top5": 0,
        "conditional_ce_sum": 0.0,
        "baseline_ce_sum": 0.0,
        "per_modality": {name: empty_modality_metrics() for name in specs},
    }

    order_categories = getattr(trainer, "medication_order_categories", {})
    if order_categories:
        raw["medication_attributes"] = {"known_target_orders": 0, "targets": 0, "whole_order_correct": 0,
            **{name: {"correct": 0, "count": 0} for name in ORDER_FIELDS}}

    for batch_index, batch in enumerate(trainer.test_dataloader):
        tokens, continuous, modalities, time_expanded, _ = batch
        raw["subjects"] += int(tokens.shape[0])
        tokens = tokens[:, :CONTEXT].to(trainer.device)
        continuous = continuous[:, :CONTEXT].to(trainer.device)
        modalities = modalities[:, :CONTEXT].to(trainer.device)
        time_expanded = time_expanded[:, :CONTEXT].to(trainer.device)

        is_padding = modalities == trainer.mask_modality_val
        first_padding = torch.argmax(is_padding.int(), dim=1)
        effective = torch.where(
            is_padding.any(dim=1), first_padding, modalities.shape[1]
        )
        batch_length = int(effective.max())
        tokens = tokens[:, :batch_length].contiguous()
        continuous = continuous[:, :batch_length].contiguous()
        modalities = modalities[:, :batch_length].contiguous()
        time_expanded = time_expanded[:, :batch_length].contiguous()

        inputs = tokens[:, :-1].long().contiguous()
        continuous_inputs = continuous[:, :-1].contiguous()
        targets = tokens[:, 1:].long().contiguous()
        target_continuous = continuous[:, 1:].contiguous()
        target_modalities = modalities[:, 1:].contiguous()

        with torch.autocast(device_type="cuda", dtype=trainer.autocast_dtype):
            logits = trainer.model(
                inputs,
                continuous_inputs,
                modalities,
                time_expanded,
                eval_=True,
            )

        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_targets = targets.reshape(-1)
        flat_modalities = target_modalities.reshape(-1)
        flat_continuous = target_continuous.reshape(-1)
        valid = prediction_target_mask(
            flat_modalities, trainer.modality_name_to_number, trainer.mask_modality_val, trainer.config, tokens=flat_targets)
        flat_logits = flat_logits[valid]
        flat_targets = flat_targets[valid]
        flat_modalities = flat_modalities[valid]
        flat_continuous = flat_continuous[valid]
        count = int(flat_targets.numel())
        raw["total_count"] += count

        global_loss = F.cross_entropy(
            flat_logits.float(), flat_targets, reduction="none"
        )
        if not torch.isfinite(global_loss).all():
            raise RuntimeError(f"Non-finite evaluation loss during {phase}")
        raw["global_ce_sum"] += float(global_loss.sum())
        global_top5 = torch.topk(flat_logits, k=5, dim=-1).indices
        raw["global_top1"] += int((global_top5[:, 0] == flat_targets).sum())
        raw["global_top5"] += int(
            (global_top5 == flat_targets[:, None]).any(dim=1).sum()
        )

        for name, spec in specs.items():
            selected = flat_modalities == spec["modality"]
            if not selected.any():
                continue
            metric = raw["per_modality"][name]
            selected_logits = flat_logits[
                selected, spec["offset"] : spec["offset"] + spec["size"]
            ]
            selected_targets = flat_targets[selected] - spec["offset"]
            selected_continuous = flat_continuous[selected]
            mod_count = int(selected_targets.numel())
            metric["count"] += mod_count

            conditional_loss = F.cross_entropy(
                selected_logits.float(), selected_targets, reduction="sum"
            )
            conditional_loss_value = float(conditional_loss)
            metric["conditional_ce_sum"] += conditional_loss_value
            raw["conditional_ce_sum"] += conditional_loss_value

            k = min(5, spec["size"])
            predicted = torch.topk(selected_logits, k=k, dim=-1).indices
            if name in order_categories:
                known, attributes = order_attribute_counts(
                    order_categories[name], selected_targets.tolist(), predicted[:, 0].tolist())
                raw["medication_attributes"]["known_target_orders"] += known
                raw["medication_attributes"]["targets"] += mod_count
                raw["medication_attributes"]["whole_order_correct"] += int(
                    ((predicted[:, 0] == selected_targets) & (selected_targets != 0)).sum())
                for field in ORDER_FIELDS:
                    for key in ("correct", "count"):
                        raw["medication_attributes"][field][key] += attributes[field][key]
            model_top1 = predicted[:, 0] == selected_targets
            model_top5 = (predicted == selected_targets[:, None]).any(dim=1)
            metric["model_top1"] += int(model_top1.sum())
            metric["model_top5"] += int(model_top5.sum())

            baseline = baseline_params[name]
            target_cpu = selected_targets.cpu()
            baseline_ce = float((-baseline["log_probability"][target_cpu]).sum())
            metric["baseline_ce_sum"] += baseline_ce
            raw["baseline_ce_sum"] += baseline_ce
            baseline_top1 = torch.isin(target_cpu, baseline["top1"])
            baseline_top5 = torch.isin(target_cpu, baseline["top5"])
            metric["baseline_top1"] += int(baseline_top1.sum())
            metric["baseline_top5"] += int(baseline_top5.sum())

            if spec["categorical"]:
                known = selected_targets != 0
                train_counts = baseline["counts"].to(selected_targets.device)
                pilot_seen = known & (train_counts[selected_targets] > 0)
                pilot_unseen = known & ~pilot_seen
                metric["unknown_count"] += int((~known).sum())
                metric["known_count"] += int(known.sum())
                metric["pilot_seen_count"] += int(pilot_seen.sum())
                metric["pilot_unseen_count"] += int(pilot_unseen.sum())
                metric["model_known_top1"] += int((model_top1 & known).sum())
                metric["model_known_top5"] += int((model_top5 & known).sum())
                metric["model_seen_top1"] += int((model_top1 & pilot_seen).sum())
                metric["model_unseen_top1"] += int((model_top1 & pilot_unseen).sum())
                known_cpu = known.cpu()
                metric["baseline_known_top1"] += int((baseline_top1 & known_cpu).sum())
                metric["baseline_known_top5"] += int((baseline_top5 & known_cpu).sum())

            if spec["numeric"]:
                _, midpoints = trainer.mod2bininfo[name]
                midpoint_tensor = torch.as_tensor(
                    midpoints, dtype=torch.float32, device=selected_logits.device
                )
                prediction = (
                    torch.softmax(selected_logits.float(), dim=-1) @ midpoint_tensor
                )
                truth = selected_continuous.float()
                difference = prediction - truth
                metric["model_abs_error"] += float(difference.abs().sum())
                metric["model_squared_error"] += float(difference.square().sum())
                median = baseline["median"]
                baseline_difference = truth - median
                metric["baseline_abs_error"] += float(baseline_difference.abs().sum())
                metric["baseline_squared_error"] += float(
                    baseline_difference.square().sum()
                )
                metric["sum_pred"] += float(prediction.sum())
                metric["sum_true"] += float(truth.sum())
                metric["sum_pred_true"] += float((prediction * truth).sum())
                metric["sum_pred_sq"] += float(prediction.square().sum())
                metric["sum_true_sq"] += float(truth.square().sum())

        if (batch_index + 1) % 50 == 0:
            print(
                f"EVAL_PROGRESS phase={phase} batches={batch_index + 1} "
                f"subjects={raw['subjects']} targets={raw['total_count']}",
                flush=True,
            )

    seconds = time.perf_counter() - started
    result = finish_eval(raw, specs, baseline_params, seconds, phase)
    print(
        "EVAL_DONE "
        + json.dumps(
            {
                "phase": phase,
                "subjects": result["subjects"],
                "targets": result["targets"],
                "seconds": seconds,
                "global_ce": result["model"]["global_cross_entropy"],
                "conditional_ce": result["model"]["modality_conditioned_cross_entropy"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    trainer.model.train()
    return result


def mean_or_none(values):
    return float(np.mean(values)) if values else None
