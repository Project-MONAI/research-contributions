# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluation and top-k metric behavior for the HealthFormer trainer."""

from runtime import log_metrics

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from healthformer_meds.targets import prediction_target_mask

from runtime import original_print, print_rank_zero as print


class TrainerEvaluationMixin:
    def np_top_k_correct(self, logits_np, targets_np, k=1):
        """
        Returns how many samples in `targets_np` are in the top-k of `logits_np`.
        logits_np: shape [num_samples, vocab_size]
        targets_np: shape [num_samples]
        """
        # A NaN target logit is never a hit, even when ties among -inf would rank it in.
        target_is_nan = np.isnan(logits_np[np.arange(len(targets_np)), targets_np])
        # Rank NaN logits last; a descending argsort would otherwise put them first.
        logits_np = np.where(np.isnan(logits_np), -np.inf, logits_np)
        # Sort descending along last axis
        sorted_indices = np.argsort(logits_np, axis=-1)[:, ::-1]  # [num_samples, vocab_size]
        topk = sorted_indices[:, :k]  # [num_samples, k]
        in_topk = [(t in row) and not nan for (t, row, nan) in zip(targets_np, topk, target_is_nan)]
        return np.count_nonzero(in_topk)

    def topk_counts_for_indices(self, logits_np, targets_np, indices, klist=(1, 5, 10)):
        """
        Return a dict:
          {1: top1_hits, 5: top5_hits, 10: top10_hits}
        for the subset of rows in `indices`.
        """
        if len(indices) == 0:
            return {1: 0, 5: 0, 10: 0}
        sub_logits = logits_np[indices]  # shape [X, vocab_size]
        sub_targets = targets_np[indices]  # shape [X]
        out = {}
        for k in klist:
            hits = self.np_top_k_correct(sub_logits, sub_targets, k=k)
            out[k] = hits
        return out

    @torch.no_grad()
    def evaluate(self):
        """
        Evaluate on self.test_dataloader in a memory efficient (batched) manner.
        Computes:
          - Overall cross entropy
          - Per-modality cross entropy
          - For categorical modalities (those not in self.bins): top-1, top-5, top-10 accuracy
          - For continuous modalities (i.e. in self.bins): real-valued MSE, MAE, and Pearson correlation

        Batches are processed one at a time. Cross-entropy and top-k counts are kept as
        running sums; for continuous modalities, each target's expected value and true
        value are kept for the whole split and concatenated at the end to compute MSE,
        MAE and Pearson correlation.
        """

        print("Starting evaluation..." * 5)
        self.model.eval()

        # Global accumulators
        total_ce_sum = 0.0
        total_ce_count = 0
        total_count = 0
        total_rejected_ce_count = 0

        rank = self.fabric.global_rank
        original_print(f"rank:{rank} evaluate() init start", flush=True)

        mod_metrics = {}
        if getattr(self.dataset, "is_ragged", False):
            unique_mods = sorted(self.number_to_modality_name)
        else:
            unique_mods = self.dataset.modalities.unique().cpu().tolist()
        for m in unique_mods:
            mod_metrics[m] = {
                'ce_sum': 0.0,
                'ce_count': 0,
                'count': 0,
                'rejected_ce_count': 0,
                'top1_correct': 0,
                'top5_correct': 0,
                'top10_correct': 0,
                'expected_vals': [],
                'real_vals': []
            }

        continuous_mod_nums = set()
        for mod_name in self.bins.keys():
            if mod_name not in self.modality_name_to_number:
                print(f"Warning: Modality '{mod_name}' not found in modality_name_to_number. Skipping.")
                continue
            mod_num = self.modality_name_to_number[mod_name]
            continuous_mod_nums.add(mod_num)

        original_print(f"rank:{rank} evaluate() init done, entering barrier", flush=True)
        self.fabric.barrier()
        original_print(f"rank:{rank} evaluate() barrier passed, entering batch loop", flush=True)

        max_eval_batches = self.config.get('max_eval_batches')
        for batch_idx, batch in enumerate(self.test_dataloader):

            # original_print(f"rank:{rank} Doing NOW bbatch {batch_idx}", flush=True)

            if max_eval_batches is not None and batch_idx >= int(max_eval_batches):
                break

            tokens, conts, mods, time_exp, index = batch
            tokens = tokens.to(self.device)
            conts = conts.to(self.device)
            mods = mods.to(self.device)
            time_exp = time_exp.to(self.device)

            cut_off = self.config.eval_len_cut_off
            tokens = tokens[:, :cut_off]
            conts = conts[:, :cut_off]
            mods = mods[:, :cut_off]
            time_exp = time_exp[:, :cut_off]

            if self.config.reduce_context_in_train:
                T_orig = mods.shape[1]
                is_pad_mask = (mods == self.mask_modality_val)
                first_pad_indices = torch.argmax(is_pad_mask.int(), dim=1)
                effective_lengths = torch.where(is_pad_mask.any(dim=1), first_pad_indices, T_orig)
                local_max_len = effective_lengths.max().item()
                if local_max_len < T_orig:
                    tokens, conts, mods, time_exp = (
                        tokens[:, :local_max_len],
                        conts[:, :local_max_len],
                        mods[:, :local_max_len],
                        time_exp[:, :local_max_len]
                    )
                    tokens, conts, mods, time_exp = (
                        tokens.contiguous(), conts.contiguous(), mods.contiguous(), time_exp.contiguous()
                    )

            # For next-token prediction, shift tokens:
            # Input to model: tokens[:, :-1]
            # Targets: tokens[:, 1:]
            tokens_in = tokens[:, :-1].long().contiguous()
            conts_in = conts[:, :-1].contiguous()
            if not self.config.use_dedicated_sink_token:
                targets = tokens[:, 1:].long().contiguous()  # Shift targets to match logits
                cont_targets = conts[:, 1:].contiguous()

            else:
                targets = tokens.clone().long().contiguous()
                cont_targets = conts.contiguous()

            # The corresponding continuous targets (for continuous modalities) should align:

            # Forward pass.
            with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
                logits = self.model(tokens_in, conts_in, mods, time_exp, eval_=True)
            B, T_pred, vocab_size = logits.shape

            # Flatten predictions and targets to 2D vectors:
            logits_2d = logits.reshape(-1, vocab_size)  # [B*(T-1), vocab_size]
            targets_1d = targets.reshape(-1)  # [B*(T-1)]
            if not self.config.use_dedicated_sink_token:
                mods_1d = mods[:, 1:].reshape(-1)  # corresponding modality per token
            else:
                mods_1d = mods.reshape(-1)  # corresponding modality per token
            cont_targets_1d = cont_targets.reshape(-1)  # real continuous values

            # Build a mask of valid tokens (exclude any padded token positions using your mask_modality_val)
            valid_mask = prediction_target_mask(
                mods_1d, self.modality_name_to_number, self.mask_modality_val, self.config, tokens=targets_1d)
            logits_valid = logits_2d[valid_mask]
            targets_valid = targets_1d[valid_mask]
            mods_valid = mods_1d[valid_mask]
            cont_valid = cont_targets_1d[valid_mask]

            # Compute per-token cross entropy on GPU (batched)
            loss_per_token = F.cross_entropy(logits_valid, targets_valid, reduction='none')
            finite_loss_mask = torch.isfinite(loss_per_token)
            finite_loss_count = int(finite_loss_mask.sum().item())
            valid_target_count = int(logits_valid.shape[0])
            total_ce_sum += loss_per_token[finite_loss_mask].sum().item()
            total_ce_count += finite_loss_count
            total_count += valid_target_count
            total_rejected_ce_count += valid_target_count - finite_loss_count

            logits_np = logits_valid.detach().cpu().numpy()
            targets_np = targets_valid.detach().cpu().numpy()
            mods_np = mods_valid.detach().cpu().numpy()
            cont_np = cont_valid.detach().cpu().numpy()
            loss_np = loss_per_token.detach().cpu().numpy()

            # Per-modality CE, count, and top-k (vectorized by modality)
            for m in np.unique(mods_np):
                mask = (mods_np == m)
                finite_mod_mask = mask & np.isfinite(loss_np)
                mod_count = int(mask.sum())
                finite_mod_count = int(finite_mod_mask.sum())
                mod_metrics[m]['ce_sum'] += float(loss_np[finite_mod_mask].sum())
                mod_metrics[m]['ce_count'] += finite_mod_count
                mod_metrics[m]['count'] += mod_count
                mod_metrics[m]['rejected_ce_count'] += mod_count - finite_mod_count
                if m not in continuous_mod_nums:
                    idxs = np.where(mask)[0]
                    tk_counts = self.topk_counts_for_indices(logits_np, targets_np, idxs)
                    mod_metrics[m]['top1_correct'] += tk_counts[1]
                    mod_metrics[m]['top5_correct'] += tk_counts[5]
                    mod_metrics[m]['top10_correct'] += tk_counts[10]

            # For continuous modalities, compute expected values from bin probabilities
            for m in np.unique(mods_np):
                if m not in continuous_mod_nums:
                    continue
                idxs = np.where(mods_np == m)[0]
                if len(idxs) == 0:
                    continue
                mod_name = self.number_to_modality_name[m]
                if mod_name not in self.mod2bininfo:
                    print(f"Warning: No bin info for continuous modality '{mod_name}'.")
                    continue
                token_indices, bin_midpoints = self.mod2bininfo[mod_name]
                sub_logits = logits_np[idxs]
                sub_cont = cont_np[idxs]

                # Build a mask vector for valid columns: set non-bin columns to a big negative value.
                mask_vocab = np.zeros((sub_logits.shape[1],), dtype=bool)
                mask_vocab[token_indices] = True
                mod_logits = sub_logits.copy()
                mod_logits[:, ~mask_vocab] = -1e9

                # Apply a stable softmax along the last axis.
                max_vals = np.max(mod_logits, axis=-1, keepdims=True)
                exp_vals = np.exp(mod_logits - max_vals)
                sums = np.sum(exp_vals, axis=-1, keepdims=True)
                sums = np.clip(sums, 1e-12, None)
                probs = exp_vals / sums  # shape [K, vocab_size]
                probs_bins = probs[:, token_indices]  # shape [K, num_bins]

                if probs_bins.shape[1] != len(bin_midpoints):
                    # Mismatch in bin counts
                    continue

                # Compute the expected values via a weighted sum.
                weighted_preds = probs_bins.dot(bin_midpoints)  # shape [K]

                # Append these predictions and ground-truth continuous targets for this batch.
                mod_metrics[m]['expected_vals'].append(weighted_preds)
                mod_metrics[m]['real_vals'].append(sub_cont)

        original_print(f"rank:{rank} evaluate() batch loop done, computing continuous stats, entering barrier", flush=True)
        self.fabric.barrier()
        original_print(f"rank:{rank} evaluate() barrier passed, computing continuous stats", flush=True)


        dev = self.device
        continuous_mod_list = sorted(m for m in continuous_mod_nums if m in mod_metrics)
        n_cont = len(continuous_mod_list)
        cont_mod_to_idx = {m: i for i, m in enumerate(continuous_mod_list)}
        cont_stats = torch.zeros(n_cont, 8, dtype=torch.float64, device=dev)
        for m in continuous_mod_list:
            ev_list = mod_metrics[m]["expected_vals"]
            rv_list = mod_metrics[m]["real_vals"]
            if ev_list:
                ev = np.concatenate(ev_list).astype(np.float64)
                rv = np.concatenate(rv_list).astype(np.float64)
                idx = cont_mod_to_idx[m]
                diff = ev - rv
                cont_stats[idx, 0] = len(ev)
                cont_stats[idx, 1] = ev.sum()
                cont_stats[idx, 2] = rv.sum()
                cont_stats[idx, 3] = (ev * rv).sum()
                cont_stats[idx, 4] = (ev ** 2).sum()
                cont_stats[idx, 5] = (rv ** 2).sum()
                cont_stats[idx, 6] = np.abs(diff).sum()
                cont_stats[idx, 7] = (diff ** 2).sum()

        if self.fabric.world_size > 1:
            torch.cuda.set_device(rank)

            sorted_mod_keys = sorted(mod_metrics.keys())
            n_mods = len(sorted_mod_keys)

            flat_size = 4 + n_mods * 7 + n_cont * 8
            flat = torch.zeros(flat_size, dtype=torch.float64, device=dev)
            flat[0] = total_ce_sum
            flat[1] = total_ce_count
            flat[2] = total_count
            flat[3] = total_rejected_ce_count
            offset = 4
            for i, m in enumerate(sorted_mod_keys):
                metrics = mod_metrics[m]
                base = offset + i * 7
                flat[base] = metrics['ce_sum']
                flat[base + 1] = metrics['ce_count']
                flat[base + 2] = metrics['count']
                flat[base + 3] = metrics['rejected_ce_count']
                flat[base + 4] = metrics['top1_correct']
                flat[base + 5] = metrics['top5_correct']
                flat[base + 6] = metrics['top10_correct']
            offset += n_mods * 7
            flat[offset:offset + n_cont * 8] = cont_stats.view(-1)

            original_print(f"rank:{rank} evaluate() pre barrier before all_reduce (flat_size={flat_size}, n_mods={n_mods}, n_cont={n_cont})", flush=True)
            self.fabric.barrier()
            original_print(f"rank:{rank} evaluate() post barrier, calling all_reduce", flush=True)
            torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM)
            original_print(f"rank:{rank} evaluate() post all_reduce", flush=True)

            # Unpack
            total_ce_sum = flat[0].item()
            total_ce_count = int(flat[1].item())
            total_count = int(flat[2].item())
            total_rejected_ce_count = int(flat[3].item())
            offset = 4
            for i, m in enumerate(sorted_mod_keys):
                metrics = mod_metrics[m]
                base = offset + i * 7
                metrics['ce_sum'] = flat[base].item()
                metrics['ce_count'] = int(flat[base + 1].item())
                metrics['count'] = int(flat[base + 2].item())
                metrics['rejected_ce_count'] = int(flat[base + 3].item())
                metrics['top1_correct'] = int(flat[base + 4].item())
                metrics['top5_correct'] = int(flat[base + 5].item())
                metrics['top10_correct'] = int(flat[base + 6].item())
            offset += n_mods * 7
            cont_stats = flat[offset:offset + n_cont * 8].view(n_cont, 8)

        # ---------------------------------------------------------------------------------------

        original_print(f"rank:{rank} evaluate() sync done, rank0 will log metrics", flush=True)

        if total_ce_count == 0:
            self.model.train()
            if total_count == 0:
                raise RuntimeError("Evaluation found no valid target tokens.")
            raise RuntimeError(
                "Evaluation found valid targets but no finite cross-entropy values: "
                f"rejected {total_rejected_ce_count} value(s)."
            )

        if rank != 0:
            self.model.train()
            original_print(f"rank:{rank} evaluate() returning (non-rank0)", flush=True)
            return

        # End of all batches. Now aggregate global statistics.
        overall_avg_ce = total_ce_sum / total_ce_count
        print(
            f"Validation Overall cross-entropy: {overall_avg_ce:.4f} "
            f"(finite_count={total_ce_count}, rejected={total_rejected_ce_count})"
        )
        log_metrics({
            "Validation/CE Overall Loss": overall_avg_ce,
            "Validation/CE Rejected Count": total_rejected_ce_count,
        })

        over_all_continuous_stats = {}

        # Compute and log per-modality metrics.
        for m in unique_mods:
            info = mod_metrics[m]
            count = info['count']
            if count == 0:
                continue
            ce_count = info['ce_count']
            ce_mod = info['ce_sum'] / ce_count if ce_count > 0 else float('nan')
            mod_name = self.number_to_modality_name[m]
            if m in continuous_mod_nums:
                idx = cont_mod_to_idx[m]
                n = int(cont_stats[idx, 0].item())
                if n > 0:
                    s_e = cont_stats[idx, 1].item()
                    s_r = cont_stats[idx, 2].item()
                    s_er = cont_stats[idx, 3].item()
                    s_e2 = cont_stats[idx, 4].item()
                    s_r2 = cont_stats[idx, 5].item()
                    mae = cont_stats[idx, 6].item() / n
                    mse = cont_stats[idx, 7].item() / n

                    mean_val = self.mod2stats.get(mod_name, {}).get("mean", 0.0)
                    std_val = self.mod2stats.get(mod_name, {}).get("std", 1.0)
                    z_mae = mae / std_val
                    z_mse = mse / (std_val ** 2)

                    # Pearson from sufficient statistics
                    m_e, m_r = s_e / n, s_r / n
                    var_e = max(s_e2 / n - m_e ** 2, 0.0)
                    var_r = max(s_r2 / n - m_r ** 2, 0.0)
                    cov = s_er / n - m_e * m_r
                    denom = (var_e * var_r) ** 0.5
                    pear_corr = (cov / denom) if denom > 1e-12 else float('nan')

                    over_all_continuous_stats[mod_name] = {
                        "mse": mse, "mae": mae,
                        "z_mse": z_mse, "z_mae": z_mae,
                        "pear_corr": pear_corr, "count": n,
                    }

                    log_metrics({
                        f"Validation CE/ {mod_name}": ce_mod,
                        f"Validation MSE/ {mod_name}": mse,
                        f"Validation MAE/ {mod_name}": mae,
                        f"Validation Z_MSE/ {mod_name}": z_mse,
                        f"Validation Z_MAE/ {mod_name}": z_mae,
                        f"Validation PearsonCorr/{mod_name}": pear_corr,
                        f"Validation count/ {mod_name}": count,
                        f"Validation CE rejected/ {mod_name}": info['rejected_ce_count'],
                    })
                else:
                    log_metrics({
                        f"Validation CE/ {mod_name}": ce_mod,
                        f"Validation count/ {mod_name}": count,
                        f"Validation CE rejected/ {mod_name}": info['rejected_ce_count'],
                    })
            else:
                top1_acc = info['top1_correct'] / count
                top5_acc = info['top5_correct'] / count
                top10_acc = info['top10_correct'] / count
                log_metrics({
                    f"Validation CE/ {mod_name}": ce_mod,
                    f"Validation Top1/ {mod_name}": top1_acc,
                    f"Validation Top5/ {mod_name}": top5_acc,
                    f"Validation Top10/ {mod_name}": top10_acc,
                    f"Validation count/ {mod_name}": count,
                    f"Validation CE rejected/ {mod_name}": info['rejected_ce_count'],
                })

        # log overall continuous stats
        if over_all_continuous_stats:
            mean_mae = np.mean([v["mae"] for v in over_all_continuous_stats.values()])
            mean_mse = np.mean([v["mse"] for v in over_all_continuous_stats.values()])
            mean_z_mse = np.mean([v["z_mse"] for v in over_all_continuous_stats.values()])
            mean_z_mae = np.mean([v["z_mae"] for v in over_all_continuous_stats.values()])
            pear_vals = [v["pear_corr"] for v in over_all_continuous_stats.values() if not np.isnan(v["pear_corr"])]
            mean_pear_corr = np.mean(pear_vals) if pear_vals else float('nan')

            log_metrics({
                "Validation_Overall/Mean_MAE": mean_mae,
                "Validation_Overall/Mean_MSE": mean_mse,
                "Validation_Overall/Mean_Z_MAE": mean_z_mae,
                "Validation_Overall/Mean_Z_MSE": mean_z_mse,
                "Validation_Overall/Mean_PearsonCorr": mean_pear_corr,
            })

        suffixes = [
            "_BloodTestsLoader",
            "_questionires",
            "_ItamarSleepLoader",
            "_BodyMeasuresLoader",
            "_ECGTextLoader",
            "_ABILoader",
            "_UltrasoundLoader",
            "_DEXALoader",
            "_NightingaleLoader",
            "RetinaScanLoader",
            "sleep_event",
            "GlucoseValue",
            "_locations",
            "medication",
            "medical_condition_code",
            "_MicroStats"
        ]

        # Create a mapping from suffix to a list of correlations
        group_correlations = defaultdict(list)

        for mod_name, stats in over_all_continuous_stats.items():
            pear_corr = stats.get("pear_corr")
            # Skip if correlation is NaN or not available
            if pear_corr is None or np.isnan(pear_corr):
                continue

            assigned_group = None
            # Check exact matches first (like 'sleep_event', 'GlucoseValue')
            if mod_name in suffixes:
                assigned_group = mod_name
            else:
                # Check suffixes
                for suffix in suffixes:
                    if mod_name.endswith(suffix):
                        assigned_group = suffix  # Use the suffix as the group name
                        break

            # If mod_name starts with bt_ or urine_
            if assigned_group is None:
                if mod_name.startswith("bt_") or mod_name.startswith("urine_"):
                    assigned_group = "_BloodTestsLoader"

            if assigned_group:
                group_correlations[assigned_group].append(pear_corr)

        # Calculate and log the mean correlation for each group
        for group_name, correlations in group_correlations.items():
            if correlations:  # Ensure there are correlations to average
                pear_corr_mean = np.mean(correlations)
                # Clean group name for local metrics key (remove leading '_')
                clean_group_name = group_name.lstrip('_') if group_name.startswith('_') else group_name
                metric_key = f"Validation Group PearsonCorr/{clean_group_name}"
                log_metrics({metric_key: pear_corr_mean})
                # print(
                #         f"Logged Mean Pearson Correlation for group '{clean_group_name}': {pear_corr_mean:.4f} (from {len(correlations)} modalities)")

        # --- END: Aggregate Pearson correlations by modality group ---

        original_print(f"rank:0 evaluate() metric logging done, returning", flush=True)
        self.model.train()
