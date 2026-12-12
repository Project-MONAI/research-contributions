# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Longitudinal prompting, trajectory inference, and related evaluations."""

from runtime import log_metrics

import datetime
import time
from collections import defaultdict
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

from model import _stable_softmax_over_token_ids
from runtime import print_rank_zero as print



class TrainerLongitudinalMixin:
    def _get_subject_rows(self, global_subject_idx, *, to_cpu=False):
        """Return aligned rows from the base dataset for a global subject-row index."""
        base_dataset = self.dataset
        while isinstance(base_dataset, torch.utils.data.Subset):
            base_dataset = base_dataset.dataset

        if not (0 <= global_subject_idx < len(base_dataset)):
            return None, None, None, None

        if getattr(base_dataset, "is_ragged", False):
            tokens, continuous_tokens, modalities, time_expanded, _ = (
                base_dataset.get_subject(global_subject_idx, augment=False)
            )
            rows = modalities, continuous_tokens, tokens, time_expanded
        else:
            required_fields = ('modalities', 'continuous_tokens', 'tokens', 'time_expanded')
            if any(not hasattr(base_dataset, field) for field in required_fields):
                return None, None, None, None
            rows = tuple(
                getattr(base_dataset, field)[global_subject_idx]
                for field in required_fields
            )
        if any(not isinstance(tensor, torch.Tensor) or tensor.numel() == 0 for tensor in rows):
            return None, None, None, None

        modalities, continuous_tokens, tokens, time_expanded = rows
        if to_cpu:
            modalities = modalities.cpu()
            continuous_tokens = continuous_tokens.cpu()
            tokens = tokens.cpu()
            time_expanded = time_expanded.cpu().long()
        return modalities, continuous_tokens, tokens, time_expanded

    def _get_subject_data_tensors(self, i_subject):
        """Compatibility wrapper returning modality, continuous, and time rows."""
        mods_row, cont_row, _, time_row = self._get_subject_rows(i_subject)
        return mods_row, cont_row, time_row

    def get_first_value_for_subject_any_time(self, i_subject, mod_num):
        """Gets the first recorded value for a modality, irrespective of time."""
        mods_row, cont_row, _ = self._get_subject_data_tensors(i_subject)
        if mods_row is None:
            return None

        # Consider only non-masked tokens
        actual_sequence_mask = (mods_row != self.mask_modality_val)
        if not actual_sequence_mask.any():
            return None

        masked_mods = mods_row[actual_sequence_mask]
        masked_conts = cont_row[actual_sequence_mask]

        for i in range(len(masked_mods)):
            if masked_mods[i].item() == mod_num:
                return float(masked_conts[i].item())
        return None

    def get_latest_value_on_or_before_year(self, i_subject, mod_num, reference_year):
        """
        Gets the value for a modality that occurred in the latest possible year,
        up to and including reference_year. If multiple in that latest year,
        takes the one appearing last in the sequence.
        """
        mods_row, cont_row, time_row = self._get_subject_data_tensors(i_subject)
        if mods_row is None:
            return None

        valid_mask = (mods_row == mod_num) & (time_row[:, self.year_idx] <= reference_year) & (
                mods_row != self.mask_modality_val)
        candidate_indices_in_seq = valid_mask.nonzero(as_tuple=True)[0]

        if not len(candidate_indices_in_seq):
            return None

        candidate_years = time_row[candidate_indices_in_seq, self.year_idx]
        max_year_val = candidate_years.max()

        # Filter candidates to only those in the max_year_val
        indices_in_max_year_mask = (candidate_years == max_year_val)
        indices_in_seq_with_max_year = candidate_indices_in_seq[indices_in_max_year_mask]

        if not len(indices_in_seq_with_max_year):  # Should not happen if candidate_indices_in_seq was not empty
            return None

        chosen_index_in_seq = indices_in_seq_with_max_year.max()  # Latest original index among those in max_year
        return float(cont_row[chosen_index_in_seq].item())

    def get_earliest_value_after_year(self, i_subject, mod_num, reference_year):
        """
        Gets the value for a modality that occurred in the earliest possible year
        after reference_year. If multiple in that earliest year,
        takes the one appearing first in the sequence.
        """
        mods_row, cont_row, time_row = self._get_subject_data_tensors(i_subject)
        if mods_row is None:
            return None

        valid_mask = (mods_row == mod_num) & (time_row[:, self.year_idx] > reference_year) & (
                mods_row != self.mask_modality_val)
        candidate_indices_in_seq = valid_mask.nonzero(as_tuple=True)[0]

        if not len(candidate_indices_in_seq):
            return None

        candidate_years = time_row[candidate_indices_in_seq, self.year_idx]
        min_year_val = candidate_years.min()

        # Filter candidates to only those in the min_year_val
        indices_in_min_year_mask = (candidate_years == min_year_val)
        indices_in_seq_with_min_year = candidate_indices_in_seq[indices_in_min_year_mask]

        if not len(indices_in_seq_with_min_year):  # Should not happen
            return None

        chosen_index_in_seq = indices_in_seq_with_min_year.min()  # Earliest original index among those in min_year
        return float(cont_row[chosen_index_in_seq].item())

    def _create_default_metric_dict(self):
        return {
            "ce_sum": 0.0,
            "ce_count": 0,
            "count": 0,
            "correct_top1": 0,
            "correct_top5": 0,
            "correct_top10": 0,
            "expected_vals": [],  # Will store lists of scalars
            "real_vals": [],  # Will store lists of scalars
            "pids": [],
            "nan_ce_inputs": 0,  # Track non-finite CE values under the existing key.
            "nan_cont_preds": 0,  # Optional: track NaN continuous predictions.
        }

    def _stable_softmax_for_bins(self, logits_for_token, token_indices_np):
        """
        Helper to compute softmax only over relevant bin tokens for a single token's logits.
        Args:
            logits_for_token (Tensor): 1D tensor of logits [vocab_size].
            token_indices_np (np.ndarray): Numpy array of token indices for bins.
        Returns:
            Tensor: 1D tensor of probabilities for the specified bin tokens.
        """
        return _stable_softmax_over_token_ids(logits_for_token, token_indices_np)

    def _prepare_longitudinal_prompt_sample(
            self,
            tokens,
            continuous_tokens,
            modalities,
            time_expanded,
            pid,
            *,
            batch_index,
            sample_index,
    ) -> Optional[Dict[str, Any]]:
        """Construct one synthetic longitudinal prompt sequence and its aligned targets."""
        device = self.device
        tokens_orig_cpu = tokens.cpu()
        conts_orig_cpu = continuous_tokens.cpu()
        mods_orig_cpu = modalities.cpu()
        time_orig_cpu = time_expanded.cpu()

        non_pad_mask = (mods_orig_cpu != self.mask_modality_val)
        if not non_pad_mask.any():
            return None

        tokens_s = tokens_orig_cpu[non_pad_mask]
        conts_s = conts_orig_cpu[non_pad_mask]
        mods_s = mods_orig_cpu[non_pad_mask]
        times_s = time_orig_cpu[non_pad_mask]

        seq_len_orig_s = tokens_s.shape[0]
        if seq_len_orig_s < 2:
            return None

        visit_marker_indices = (mods_s == self.visit_marking).nonzero(as_tuple=True)[0]
        if len(visit_marker_indices) < 2:
            return None

        year_of_first_visit_marker = times_s[visit_marker_indices[0], self.year_idx].item()
        is_year_of_first_visit = (times_s[:, self.year_idx] == year_of_first_visit_marker)
        if not is_year_of_first_visit.any():
            return None
        pos_T_end_V1 = is_year_of_first_visit.nonzero(as_tuple=True)[0][-1].item()

        pos_F_start_V2 = pos_T_end_V1 + 1

        year_of_second_visit_marker = times_s[visit_marker_indices[1], self.year_idx].item()
        is_year_of_second_visit = (times_s[:, self.year_idx] == year_of_second_visit_marker)
        if not is_year_of_second_visit.any():
            return None

        potential_pos_F_end_V2 = is_year_of_second_visit.nonzero(as_tuple=True)[0]
        if len(potential_pos_F_end_V2) == 0 or potential_pos_F_end_V2[-1].item() < pos_F_start_V2:
            if self.fabric.global_rank == 0 and batch_index < 1:
                print(f"Warning: Sample {sample_index} has ambiguous V2 boundaries. Skipping sample.")
            return None

        pos_F_end_V2 = potential_pos_F_end_V2[-1].item() + 1

        V1_tokens = tokens_s[:pos_T_end_V1 + 1]
        V1_conts = conts_s[:pos_T_end_V1 + 1]
        V1_mods = mods_s[:pos_T_end_V1 + 1]
        V1_time = times_s[:pos_T_end_V1 + 1]

        if V1_tokens.shape[0] == 0:
            return None

        prompter_token_val = V1_tokens[-1]
        prompter_cont_val = V1_conts[-1]
        prompter_mod_val = V1_mods[-1]
        prompter_time_val = V1_time[-1]

        F_tokens_all_orig = tokens_s[pos_F_start_V2:pos_F_end_V2]
        F_conts_all_orig = conts_s[pos_F_start_V2:pos_F_end_V2]
        F_mods_all_orig = mods_s[pos_F_start_V2:pos_F_end_V2]
        F_time_all_orig = times_s[pos_F_start_V2:pos_F_end_V2]

        if F_tokens_all_orig.shape[0] == 0:
            return None

        S_new_tokens_sample_parts = [V1_tokens.clone().detach()]
        S_new_conts_sample_parts = [V1_conts.clone().detach()]
        S_new_mods_sample_parts = [V1_mods.clone().detach()]
        S_new_time_sample_parts = [V1_time.clone().detach()]

        target_indices_in_S_new_input_sample = []
        actual_F_tokens_sample = []
        actual_F_conts_sample = []
        actual_F_mods_sample = []

        target_indices_in_S_new_input_sample.append(V1_tokens.shape[0] - 1)

        for i_f in range(F_tokens_all_orig.shape[0]):
            actual_F_tokens_sample.append(F_tokens_all_orig[i_f].clone().detach())
            actual_F_conts_sample.append(F_conts_all_orig[i_f].clone().detach())
            actual_F_mods_sample.append(F_mods_all_orig[i_f].clone().detach())

            S_new_tokens_sample_parts.append(F_tokens_all_orig[i_f].unsqueeze(0).clone().detach())
            S_new_conts_sample_parts.append(F_conts_all_orig[i_f].unsqueeze(0).clone().detach())
            S_new_mods_sample_parts.append(F_mods_all_orig[i_f].unsqueeze(0).clone().detach())
            S_new_time_sample_parts.append(F_time_all_orig[i_f].unsqueeze(0).clone().detach())

            if i_f < F_tokens_all_orig.shape[0] - 1:
                S_new_tokens_sample_parts.append(prompter_token_val.unsqueeze(0).clone().detach())
                S_new_conts_sample_parts.append(prompter_cont_val.unsqueeze(0).clone().detach())
                S_new_mods_sample_parts.append(prompter_mod_val.unsqueeze(0).clone().detach())
                S_new_time_sample_parts.append(prompter_time_val.unsqueeze(0).clone().detach())
                # V1 plus one future event and one prompter per completed step.
                target_indices_in_S_new_input_sample.append(V1_tokens.shape[0] + 2 * i_f + 1)

        final_S_new_tokens_s = torch.cat(S_new_tokens_sample_parts).to(device)
        final_S_new_conts_s = torch.cat(S_new_conts_sample_parts).to(device)
        final_S_new_mods_s = torch.cat(S_new_mods_sample_parts).to(device)
        final_S_new_time_s = torch.cat(S_new_time_sample_parts).to(device)

        L_new = final_S_new_tokens_s.shape[0]

        num_f_to_consider = len(actual_F_tokens_sample)
        if L_new > self.config.max_seq_length:
            final_S_new_tokens_s = final_S_new_tokens_s[:self.config.max_seq_length]
            final_S_new_conts_s = final_S_new_conts_s[:self.config.max_seq_length]
            final_S_new_mods_s = final_S_new_mods_s[:self.config.max_seq_length]
            final_S_new_time_s = final_S_new_time_s[:self.config.max_seq_length]
            L_new = final_S_new_tokens_s.shape[0]

            valid_target_indices = []
            new_num_f_to_consider = 0
            for prompter_idx in target_indices_in_S_new_input_sample:
                if prompter_idx < L_new - 1:
                    valid_target_indices.append(prompter_idx)
                    new_num_f_to_consider += 1
                else:
                    break
            target_indices_in_S_new_input_sample = valid_target_indices
            num_f_to_consider = new_num_f_to_consider

        if num_f_to_consider == 0:
            return None

        actual_F_tokens_s = torch.stack(actual_F_tokens_sample[:num_f_to_consider]).to(
            device) if num_f_to_consider > 0 else torch.empty(0, dtype=torch.long, device=device)
        actual_F_conts_s = torch.stack(actual_F_conts_sample[:num_f_to_consider]).to(
            device) if num_f_to_consider > 0 else torch.empty(0, dtype=torch.float, device=device)
        actual_F_mods_s = torch.stack(actual_F_mods_sample[:num_f_to_consider]).to(
            device) if num_f_to_consider > 0 else torch.empty(0, dtype=torch.long, device=device)

        L_in_s = L_new - 1
        if L_in_s <= 0:
            return None

        attn_mask_sample = torch.zeros(L_in_s, L_in_s, dtype=torch.bool, device=device)
        len_V1_tokens = V1_tokens.shape[0]

        v1_block_len_in_input = min(len_V1_tokens, L_in_s)
        for q_idx in range(v1_block_len_in_input):
            attn_mask_sample[q_idx, :q_idx + 1] = True

        for i_prompt_group, prompter_input_idx in enumerate(target_indices_in_S_new_input_sample):
            if prompter_input_idx >= L_in_s:
                continue
            if prompter_input_idx >= len_V1_tokens:
                attn_mask_sample[prompter_input_idx, :len_V1_tokens] = True
                attn_mask_sample[prompter_input_idx, prompter_input_idx] = True
                if prompter_input_idx > len_V1_tokens:
                    attn_mask_sample[prompter_input_idx, len_V1_tokens:prompter_input_idx] = False

        return {
            'tokens': final_S_new_tokens_s,
            'continuous_tokens': final_S_new_conts_s,
            'modalities': final_S_new_mods_s,
            'time_expanded': final_S_new_time_s,
            'attention_mask': attn_mask_sample,
            'target_logit_indices': target_indices_in_S_new_input_sample,
            'target_tokens': actual_F_tokens_s,
            'target_continuous': actual_F_conts_s,
            'target_modalities': actual_F_mods_s,
            'num_targets': num_f_to_consider,
            'pid': pid,
            'sequence_length': L_new,
        }

    def _log_longitudinal_metrics(
            self,
            *,
            mode,
            metrics_by_mod,
            total_ce_sum,
            total_ce_count,
            total_nonfinite_ce_count,
            total_count,
            correct_top1,
            correct_top5,
            correct_top10,
            overall_expected_vals,
            overall_real_vals,
    ):
        """Log rank-zero longitudinal metrics and return the aggregated metric mapping."""
        if total_count > 0:
            top1_acc = correct_top1 / total_count
            top5_acc = correct_top5 / total_count
            top10_acc = correct_top10 / total_count

            log_metrics({f"Longitudinal_{mode}_Tops/Top1": top1_acc})
            log_metrics({f"Longitudinal_{mode}_Tops/Top5": top5_acc})
            log_metrics({f"Longitudinal_{mode}_Tops/Top10": top10_acc})
            if total_nonfinite_ce_count > 0:
                log_metrics({f"Longitudinal_{mode}_NaN_CE_Inputs/Overall": total_nonfinite_ce_count})

            if total_ce_count > 0:
                ce_overall = total_ce_sum / total_ce_count
                log_metrics({f"Longitudinal_{mode}_Loss/": ce_overall})
                ce_summary = f"{ce_overall:.4f}"
            else:
                ce_summary = "unavailable (no finite CE values)"

            print(f"[Longitudinal SynthPrompt {mode}] total_count={total_count}, CE={ce_summary}, "
                  f"Top1={top1_acc:.3f}, Top5={top5_acc:.3f}, Top10={top10_acc:.3f}")
        else:
            print(
                f"[Longitudinal SynthPrompt {mode}] No interesting target events found "
                "after visit 1 through the end of visit 2!"
            )
            # self.model.train() # Set back to train before returning
            # return {}

        # Then per-modality
        for m_log_key in sorted(metrics_by_mod.keys()):  # Use sorted keys from the collected metrics
            info = metrics_by_mod[m_log_key]
            c = info["count"]
            if c == 0: continue

            mod_name_log = self.number_to_modality_name.get(m_log_key, f"Mod{m_log_key}")
            t1_acc_mod = info["correct_top1"] / c
            t5_acc_mod = info["correct_top5"] / c
            t10_acc_mod = info["correct_top10"] / c

            if info["ce_count"] > 0:
                ce_mod = info["ce_sum"] / info["ce_count"]
                log_metrics({f"Longitudinal_{mode}_CE/{mod_name_log}": ce_mod})
            log_metrics({f"Longitudinal_{mode}_Top1/{mod_name_log}": t1_acc_mod})
            log_metrics({f"Longitudinal_{mode}_Top5/{mod_name_log}": t5_acc_mod})
            log_metrics({f"Longitudinal_{mode}_Top10/{mod_name_log}": t10_acc_mod})
            log_metrics({f"Longitudinal_{mode}_count/{mod_name_log}": c})
            if info.get("nan_ce_inputs", 0) > 0: log_metrics(
                {f"Longitudinal_{mode}_NaN_CE_Inputs/{mod_name_log}": info["nan_ce_inputs"]})
            if info.get("nan_cont_preds", 0) > 0: log_metrics(
                {f"Longitudinal_{mode}_NaN_Cont_Preds/{mod_name_log}": info["nan_cont_preds"]})

            # Real-valued stats for continuous modalities
            # info["expected_vals"] is now a list of scalars
            if info["expected_vals"] and len(info["expected_vals"]) > 0:
                exp_all_np = np.array(info["expected_vals"])
                real_all_np = np.array(info["real_vals"])
                pids_all_np = np.array(info["pids"])

                # Filter NaNs that might have occurred if _stable_softmax_for_bins returned NaN-like or if actuals were NaN
                valid_mask_mod = ~np.isnan(exp_all_np) & ~np.isnan(real_all_np)
                exp_all_valid = exp_all_np[valid_mask_mod]
                real_all_valid = real_all_np[valid_mask_mod]

                if len(exp_all_valid) > 0:  # Need at least one valid point for MSE/MAE
                    mse_mod = np.mean((exp_all_valid - real_all_valid) ** 2)
                    mae_mod = np.mean(np.abs(exp_all_valid - real_all_valid))
                    log_metrics({f"Longitudinal_{mode}_MSE/{mod_name_log}": mse_mod})
                    log_metrics({f"Longitudinal_{mode}_MAE/{mod_name_log}": mae_mod})

                    if len(exp_all_valid) > 1:  # Need at least two points for correlation
                        # Check for constant series to avoid Pearson/Spearman warning/error
                        if len(np.unique(real_all_valid)) > 1 and len(np.unique(exp_all_valid)) > 1:
                            pear_corr, pear_p = pearsonr(real_all_valid, exp_all_valid)
                            spear_corr, spear_p = spearmanr(real_all_valid, exp_all_valid)
                            log_metrics({
                                f"Longitudinal_{mode}_PearsonCorr/{mod_name_log}": pear_corr if not np.isnan(
                                    pear_corr) else 0.0})
                            log_metrics({
                                f"Longitudinal_{mode}_SpearmanCorr/{mod_name_log}": spear_corr if not np.isnan(
                                    spear_corr) else 0.0})
                            log_metrics({f"Longitudinal_{mode}_PearsonP/{mod_name_log}": pear_p if not np.isnan(
                                pear_p) else 1.0})
                            log_metrics({f"Longitudinal_{mode}_SpearmanP/{mod_name_log}": spear_p if not np.isnan(
                                spear_p) else 1.0})
                        else:  # Log 0 for correlations if data is constant
                            log_metrics({f"Longitudinal_{mode}_PearsonCorr/{mod_name_log}": 0.0})
                            log_metrics({f"Longitudinal_{mode}_SpearmanCorr/{mod_name_log}": 0.0})

        # The single *overall* correlation across all continuous F-tokens:
        if len(overall_expected_vals) > 0:
            all_preds_np = np.array(overall_expected_vals)
            all_gts_np = np.array(overall_real_vals)

            valid_mask_overall = ~np.isnan(all_preds_np) & ~np.isnan(all_gts_np)
            all_preds_valid = all_preds_np[valid_mask_overall]
            all_gts_valid = all_gts_np[valid_mask_overall]

            if len(all_preds_valid) > 1:  # Min 2 for stats
                overall_mse = np.mean((all_preds_valid - all_gts_valid) ** 2)
                overall_mae = np.mean(np.abs(all_preds_valid - all_gts_valid))
                log_metrics({f"Longitudinal_{mode}_allacross/MSE": overall_mse})
                log_metrics({f"Longitudinal_{mode}_allacross/MAE": overall_mae})

                if len(np.unique(all_gts_valid)) > 1 and len(np.unique(all_preds_valid)) > 1:
                    pear, pear_p_overall = pearsonr(all_gts_valid, all_preds_valid)
                    spear, spear_p_overall = spearmanr(all_gts_valid, all_preds_valid)
                    log_metrics({f"Longitudinal_{mode}_allacross/Pearson": pear if not np.isnan(pear) else 0.0})
                    log_metrics(
                        {f"Longitudinal_{mode}_allacross/Spearman": spear if not np.isnan(spear) else 0.0})
                    log_metrics({f"Longitudinal_{mode}_allacross/PearsonP": pear_p_overall})  # Optional
                    log_metrics({f"Longitudinal_{mode}_allacross/SpearmanP": spear_p_overall})  # Optional
                    print(f"[Longitudinal SynthPrompt {mode}] ALL continuous F-tokens: "
                          f"Count={len(all_preds_valid)}, MSE={overall_mse:.3f}, MAE={overall_mae:.3f}, Pearson={pear:.3f}, Spearman={spear:.3f}")
                else:
                    log_metrics({f"Longitudinal_{mode}_allacross/Pearson": 0.0})
                    log_metrics({f"Longitudinal_{mode}_allacross/Spearman": 0.0})
                    print(
                        f"[Longitudinal SynthPrompt {mode}] ALL continuous F-tokens (constant series): Count={len(all_preds_valid)}, MSE={overall_mse:.3f}, MAE={overall_mae:.3f}, Corr=0.0")

            else:
                print(
                    f"[Longitudinal SynthPrompt {mode}] Not enough valid continuous F-token data for overall correlation ({len(all_preds_valid)} points).")
        else:
            print(f"[Longitudinal SynthPrompt {mode}] No continuous F-token data for overall correlation.")

        # Mean across modalities for continuous ones (from infer_longitudinal)
        cont_mod_summaries = []
        for m_summary_key in sorted(metrics_by_mod.keys()):
            info_summary = metrics_by_mod[m_summary_key]
            count_summary = info_summary["count"]
            mod_name_summary = self.number_to_modality_name.get(m_summary_key)

            if not mod_name_summary or mod_name_summary not in self.mod2bininfo: continue  # Not a continuous mod we have bins for
            if count_summary == 0 or not info_summary["expected_vals"]: continue

            exp_all_s = np.array(info_summary["expected_vals"])
            real_all_s = np.array(info_summary["real_vals"])

            valid_mask_s = ~np.isnan(exp_all_s) & ~np.isnan(real_all_s)
            exp_all_valid_s = exp_all_s[valid_mask_s]
            real_all_valid_s = real_all_s[valid_mask_s]

            if len(exp_all_valid_s) < 2: continue  # Min 2 for correlations

            mse_mod_s = np.mean((exp_all_valid_s - real_all_valid_s) ** 2)
            mae_mod_s = np.mean(np.abs(exp_all_valid_s - real_all_valid_s))

            mean_stat = self.mod2stats.get(mod_name_summary, {}).get("mean", 0.0)
            std_stat = self.mod2stats.get(mod_name_summary, {}).get("std", 1.0)
            std_stat = max(std_stat, 1e-8)  # Avoid division by zero

            exp_norm_s = (exp_all_valid_s - mean_stat) / std_stat
            real_norm_s = (real_all_valid_s - mean_stat) / std_stat
            mae_z_score_s = np.mean(np.abs(exp_norm_s - real_norm_s))

            pear_s, spear_s = np.nan, np.nan
            if len(np.unique(real_all_valid_s)) > 1 and len(np.unique(exp_all_valid_s)) > 1:
                pear_s = pearsonr(real_all_valid_s, exp_all_valid_s)[0]
                spear_s = spearmanr(real_all_valid_s, exp_all_valid_s)[0]

            cont_mod_summaries.append(
                (m_summary_key, len(exp_all_valid_s), mse_mod_s, mae_mod_s, mae_z_score_s, pear_s, spear_s))

        # This average_metrics helper is defined in infer_longitudinal, assuming it's available or define it here.
        # For brevity, I'll assume self.average_metrics exists and works like in original.
        # If not, it needs to be copied or defined.
        # def average_metrics_local(records): ... (copy from original if needed)

        # Using a simplified local version of average_metrics for clarity
        def average_metrics_local_for_synth(records):
            if not records: return None
            num_modalities = len(records)
            avg_mse = np.nanmean([r[2] for r in records if not np.isnan(r[2])])
            avg_mae = np.nanmean([r[3] for r in records if not np.isnan(r[3])])
            avg_mae_z = np.nanmean([r[4] for r in records if not np.isnan(r[4])])
            avg_pear = np.nanmean([r[5] for r in records if not np.isnan(r[5])])
            avg_spear = np.nanmean([r[6] for r in records if not np.isnan(r[6])])
            return (num_modalities, avg_mse, avg_mae, avg_mae_z, avg_pear, avg_spear)

        over_100_recs = [rec for rec in cont_mod_summaries if rec[1] >= 100]
        over_1000_recs = [rec for rec in cont_mod_summaries if rec[1] >= 1000]

        # Log for over_100
        result_100 = average_metrics_local_for_synth(over_100_recs)
        if result_100:
            n, mse, mae, maez, p, s = result_100
            log_metrics({f"Longitudinal_{mode}_>100/Count": n})
            if not np.isnan(mse): log_metrics({f"Longitudinal_{mode}_>100/MSE": mse})
            if not np.isnan(mae): log_metrics({f"Longitudinal_{mode}_>100/MAE": mae})
            if not np.isnan(maez): log_metrics({f"Longitudinal_{mode}_>100/MAEZScore": maez})
            if not np.isnan(p): log_metrics({f"Longitudinal_{mode}_>100/Pearson": p})
            if not np.isnan(s): log_metrics({f"Longitudinal_{mode}_>100/Spearman": s})
            self._update_best_metrics({
                f"Longitudinal_{mode}_>100/MSE": mse,
                f"Longitudinal_{mode}_>100/MAE": mae,
                f"Longitudinal_{mode}_>100/MAEZScore": maez,
                f"Longitudinal_{mode}_>100/Pearson": p,
                f"Longitudinal_{mode}_>100/Spearman": s,
            })

        # Log for over_1000
        result_1000 = average_metrics_local_for_synth(over_1000_recs)
        if result_1000:
            n, mse, mae, maez, p, s = result_1000
            log_metrics({f"Longitudinal_{mode}_>1000/Count": n})
            if not np.isnan(mse): log_metrics({f"Longitudinal_{mode}_>1000/MSE": mse})
            if not np.isnan(mae): log_metrics({f"Longitudinal_{mode}_>1000/MAE": mae})
            if not np.isnan(maez): log_metrics({f"Longitudinal_{mode}_>1000/MAEZScore": maez})
            if not np.isnan(p): log_metrics({f"Longitudinal_{mode}_>1000/Pearson": p})
            if not np.isnan(s): log_metrics({f"Longitudinal_{mode}_>1000/Spearman": s})

        # Group correlations (from infer_longitudinal)
        # Define suffixes for grouping
        group_suffixes = [
            "_BloodTestsLoader", "_questionires", "_ItamarSleepLoader", "_BodyMeasuresLoader",
            "_ECGTextLoader", "_ABILoader", "_UltrasoundLoader", "_DEXALoader", "_RetinaScanLoader", "_MicroStats",
            "_NightingaleLoader", "sleep_event", "GlucoseValue", "_locations",
            "medication", "medical_condition_code"
        ]
        group_correlations_longitudinal = defaultdict(list)
        for m_gc, count_gc, mse_gc, mae_gc, maez_gc, pear_gc, spear_gc in cont_mod_summaries:
            if pear_gc is None or np.isnan(pear_gc): continue
            mod_name_gc = self.number_to_modality_name.get(m_gc)
            if not mod_name_gc: continue

            assigned_group = None
            if mod_name_gc in group_suffixes:
                assigned_group = mod_name_gc
            else:
                for sfx_gc in group_suffixes:
                    if mod_name_gc.endswith(sfx_gc):
                        assigned_group = sfx_gc
                        break
            if assigned_group is None and (mod_name_gc.startswith("bt_") or mod_name_gc.startswith("urine_")):
                assigned_group = "_BloodTestsLoader"

            if assigned_group:
                group_correlations_longitudinal[assigned_group].append(pear_gc)

        for group_name_log, corrs_log in group_correlations_longitudinal.items():
            if corrs_log:
                pear_mean_log = np.mean(corrs_log)
                clean_group_name_log = group_name_log.lstrip('_') if group_name_log.startswith(
                    '_') else group_name_log
                metric_key_log = f"Longitudinal_{mode}_Group_PearsonCorr/{clean_group_name_log}"
                log_metrics({metric_key_log: pear_mean_log})
                # print(f"Logged Mean Longitudinal SynthPrompt Pearson for group '{clean_group_name_log}': {pear_mean_log:.4f}")

        return metrics_by_mod

    @torch.no_grad()
    def infer_longitudinal_synthetic_prompt(self, loader, mode: str = "Test"):
        """
        Evaluate the model in a 'longitudinal' fashion using synthetic prompter tokens.
        The target contains every event after visit 1 through the end of visit 2,
        including events in intervening years. These future events (F-tokens) are
        predicted from visit-1 tokens (V1-tokens) and a prompting strategy.

        Key aspects:
        1.  Data Preparation: For each sample, V1 tokens are identified. A new sequence S_new is
            constructed: [V1_tokens, F_1, P_1, F_2, P_2, ..., F_n], where P_i is a prompter token
            (copy of the last V1 token) used to predict F_{i+1}.
        2.  Attention Mask: A parallel-prompt mask is used. V1 tokens attend causally.
            Prompter tokens P_i attend to all of V1 and P_i itself, but not to preceding F_j or P_j.
        3.  Prediction & Evaluation: Logits from prompter token positions are used to predict
            the subsequent F-tokens. Metrics (CE, Top-K, MSE, correlations for continuous)
            are computed for these F-tokens, focusing on "interesting" modalities.
        4.  Aggregation & Logging: Metrics are aggregated per modality and overall, similar to
            the original `infer_longitudinal` method, including DDP synchronization.
        """
        print(f"\t\tWe are in infer_longitudinal_synthetic_prompt ({mode})! Rank {self.fabric.global_rank}\n" * 2)
        self.model.eval()
        device = self.device  # Use the device from self

        # --- Start: Definitions from infer_longitudinal ---
        interesting_suffixes = [
            "_BloodTestsLoader", "_ItamarSleepLoader",
            "_BodyMeasuresLoader", "_ECGTextLoader",
            "_UltrasoundLoader", "_DEXALoader",
            "_NightingaleLoader", "_ABILoader", "_RetinaScanLoader", "_MicroStats",
            "_questionires", "_locations",
            "medication", "medical_condition_code"
        ]
        # exact_interesting_names = {} # Can be added if needed

        interesting_mods = set()
        for mod_name, mod_num in self.modality_name_to_number.items():
            if any(sfx in mod_name for sfx in interesting_suffixes):  # or mod_name in exact_interesting_names
                interesting_mods.add(mod_num)

        if not interesting_mods and self.fabric.global_rank == 0:
            print(
                "Warning: No interesting modalities defined for longitudinal_synthetic_prompt. Evaluation might be limited.")

        # Overall accumulators (rank-local until DDP)
        total_ce_sum = 0.0
        total_ce_count = 0
        total_nonfinite_ce_count = 0
        total_count = 0
        correct_top1 = 0
        correct_top5 = 0
        correct_top10 = 0

        overall_expected_vals = []  # List of scalars
        overall_real_vals = []  # List of scalars

        # Per-modality metrics (rank-local until DDP)
        metrics_by_mod = defaultdict(self._create_default_metric_dict)
        # --- End: Definitions from infer_longitudinal ---

        # [1] BATCH LOOP
        for batch_idx, batch_data_tuple in enumerate(
                loader):
            try:
                tokens_batch_orig, conts_batch_orig, mods_batch_orig, time_batch_orig, pids_batch_orig = batch_data_tuple

                # --- START: Per-sample processing to build S_new sequences ---
                B_orig = tokens_batch_orig.shape[0]

                current_batch_S_new_tokens_list = []
                current_batch_S_new_conts_list = []
                current_batch_S_new_mods_list = []
                current_batch_S_new_time_list = []
                current_batch_attn_masks_list = []
                current_batch_target_logit_indices_list = []  # Indices of prompters in S_new_input
                current_batch_actual_F_tokens_list = []  # Ground truth F tokens
                current_batch_actual_F_conts_list = []  # Ground truth F continuous values
                current_batch_actual_F_mods_list = []  # Ground truth F modalities
                current_batch_num_F_tokens_list = []  # Number of F tokens per sample
                current_batch_pids_list = []

                max_S_new_len_in_batch = 0

                for b_in_batch in range(B_orig):
                    prepared_sample = self._prepare_longitudinal_prompt_sample(
                        tokens_batch_orig[b_in_batch],
                        conts_batch_orig[b_in_batch],
                        mods_batch_orig[b_in_batch],
                        time_batch_orig[b_in_batch],
                        pids_batch_orig[b_in_batch],
                        batch_index=batch_idx,
                        sample_index=b_in_batch,
                    )
                    if prepared_sample is None:
                        continue

                    current_batch_S_new_tokens_list.append(prepared_sample['tokens'])
                    current_batch_S_new_conts_list.append(prepared_sample['continuous_tokens'])
                    current_batch_S_new_mods_list.append(prepared_sample['modalities'])
                    current_batch_S_new_time_list.append(prepared_sample['time_expanded'])
                    current_batch_attn_masks_list.append(prepared_sample['attention_mask'])
                    current_batch_target_logit_indices_list.append(prepared_sample['target_logit_indices'])
                    current_batch_actual_F_tokens_list.append(prepared_sample['target_tokens'])
                    current_batch_actual_F_conts_list.append(prepared_sample['target_continuous'])
                    current_batch_actual_F_mods_list.append(prepared_sample['target_modalities'])
                    current_batch_num_F_tokens_list.append(prepared_sample['num_targets'])
                    current_batch_pids_list.append(prepared_sample['pid'])
                    max_S_new_len_in_batch = max(
                        max_S_new_len_in_batch,
                        prepared_sample['sequence_length'],
                    )
                # --- END: Per-sample processing ---

                if not current_batch_S_new_tokens_list: continue  # No valid samples in this batch

                L_proc_padded = max_S_new_len_in_batch  # Max length of S_new in batch
                L_in_proc_padded = L_proc_padded - 1  # Max length of S_new_input
                if L_in_proc_padded <= 0: continue

                B_proc = len(current_batch_S_new_tokens_list)  # Number of samples actually processed

                # Padding for batching
                # Initialize with pad values or zeros
                # Assuming self.pad_token_id for tokens, self.mask_modality_val for mods
                pad_token_id = 0  # Or your specific pad token ID
                padded_S_new_tokens_b = torch.full((B_proc, L_proc_padded), pad_token_id, dtype=torch.long,
                                                   device=device)
                padded_S_new_conts_b = torch.zeros((B_proc, L_proc_padded), dtype=torch.float, device=device)
                padded_S_new_mods_b = torch.full((B_proc, L_proc_padded), self.mask_modality_val, dtype=torch.long,
                                                 device=device)

                time_feat_dim = current_batch_S_new_time_list[0].shape[-1] if B_proc > 0 and \
                                                                              current_batch_S_new_time_list[
                                                                                  0].numel() > 0 else \
                    time_batch_orig.shape[-1]
                padded_S_new_time_b = torch.zeros((B_proc, L_proc_padded, time_feat_dim), dtype=time_batch_orig.dtype,
                                                  device=device)

                # Attention mask: PyTorch expects (N, L, S) or (N, H, L, S) where N is batch, H is heads, L is target len, S is source len.
                # For self-attention L=S. Our mask is (B, 1, L_in, L_in)
                padded_attn_mask_b = torch.zeros(B_proc, 1, L_in_proc_padded, L_in_proc_padded, dtype=torch.bool,
                                                 device=device)

                for i in range(B_proc):
                    len_s_new_actual = current_batch_S_new_tokens_list[i].shape[0]
                    padded_S_new_tokens_b[i, :len_s_new_actual] = current_batch_S_new_tokens_list[i]
                    padded_S_new_conts_b[i, :len_s_new_actual] = current_batch_S_new_conts_list[i]
                    padded_S_new_mods_b[i, :len_s_new_actual] = current_batch_S_new_mods_list[i]
                    padded_S_new_time_b[i, :len_s_new_actual, :] = current_batch_S_new_time_list[i]

                    len_s_in_actual = current_batch_attn_masks_list[i].shape[0]  # This is L_in_s for sample i
                    if len_s_in_actual > 0:
                        padded_attn_mask_b[i, 0, :len_s_in_actual, :len_s_in_actual] = current_batch_attn_masks_list[i]

                # Ensure rows in attention mask that are all False (due to padding effects or L_in_s=0)
                # still have self-attention for stability if model expects it.
                # A token should always be able to attend to itself if it's a real token.
                # Add self-attention if a row sum is 0.
                row_sums = padded_attn_mask_b.sum(dim=3, keepdim=True)  # Sum over key dimension
                self_attention_fix = torch.eye(L_in_proc_padded, device=device, dtype=torch.bool).unsqueeze(
                    0).unsqueeze(0)
                padded_attn_mask_b = torch.where(row_sums == 0, self_attention_fix, padded_attn_mask_b)

                # Model Call
                # The original infer_longitudinal passes modalities[:,:-1] if tokens are tokens[:,:-1]
                # Pass full modalities/time for S_new even when tokens are S_new[:, :-1].
                with torch.autocast(device_type=str(device).split(":")[0],
                                    dtype=self.autocast_dtype):
                    logits_batch = self.model(
                        padded_S_new_tokens_b[:, :-1],  # Input S_new sequence (Tokens), (B_proc, L_in_proc_padded)
                        padded_S_new_conts_b[:, :-1],  # Input S_new sequence (Continuous values)
                        padded_S_new_mods_b,  # Input S_new sequence (Modalities)
                        padded_S_new_time_b,  # Input S_new sequence (Time)
                        mask=padded_attn_mask_b,  # (B_proc, 1, L_in_proc_padded, L_in_proc_padded)
                        eval_=True,
                    )  # Logits: (B_proc, L_in_proc_padded, vocab_size)

                    del padded_S_new_tokens_b
                    del padded_S_new_conts_b
                    del padded_S_new_mods_b
                    del padded_S_new_time_b
                    del padded_attn_mask_b
                    del row_sums
                    del self_attention_fix
                    del current_batch_S_new_tokens_list
                    del current_batch_S_new_conts_list
                    del current_batch_S_new_mods_list
                    del current_batch_S_new_time_list

                # --- Accumulate metrics for this batch (rank-local) ---
                # These will be added to the global rank-local accumulators after the loop.
                batch_total_ce_sum_contrib = 0.0
                batch_total_ce_count_contrib = 0
                batch_nonfinite_ce_count_contrib = 0
                batch_total_count_contrib = 0
                batch_correct_top1_contrib = 0
                batch_correct_top5_contrib = 0
                batch_correct_top10_contrib = 0
                batch_overall_expected_vals_contrib = []
                batch_overall_real_vals_contrib = []
                batch_metrics_by_mod_contrib = defaultdict(self._create_default_metric_dict)

                for i_sample in range(B_proc):
                    num_f_for_sample = current_batch_num_F_tokens_list[i_sample]
                    if num_f_for_sample == 0: continue

                    target_logit_indices_s = current_batch_target_logit_indices_list[i_sample]
                    actual_F_tokens_s = current_batch_actual_F_tokens_list[i_sample]
                    actual_F_conts_s = current_batch_actual_F_conts_list[i_sample]
                    actual_F_mods_s = current_batch_actual_F_mods_list[i_sample]

                    for f_idx in range(num_f_for_sample):
                        if f_idx >= len(target_logit_indices_s): continue  # Should not happen with truncation logic

                        logit_input_idx = (
                                target_logit_indices_s[f_idx]
                                + int(self.config.use_dedicated_sink_token)
                        )  # Index in model output, including the optional prepended sink.
                        if logit_input_idx >= logits_batch.shape[1]:
                            continue  # Index out of bounds for logits time dim

                        pred_logits_for_F = logits_batch[i_sample, logit_input_idx, :]  # [vocab_size]
                        actual_F_token_val = actual_F_tokens_s[f_idx]
                        actual_F_cont_val = actual_F_conts_s[f_idx]
                        actual_F_mod_val = actual_F_mods_s[f_idx]

                        current_mod_num = actual_F_mod_val.item()
                        if current_mod_num not in interesting_mods:
                            continue  # Only evaluate interesting modalities, matching original infer_longitudinal

                        # Cross-entropy
                        ce_loss_token = F.cross_entropy(pred_logits_for_F.unsqueeze(0),
                                                        actual_F_token_val.unsqueeze(0).long())
                        if torch.isfinite(ce_loss_token):
                            ce_loss_value = ce_loss_token.item()
                            batch_total_ce_sum_contrib += ce_loss_value
                            batch_total_ce_count_contrib += 1
                            batch_metrics_by_mod_contrib[current_mod_num]["ce_sum"] += ce_loss_value
                            batch_metrics_by_mod_contrib[current_mod_num]["ce_count"] += 1
                        else:
                            batch_nonfinite_ce_count_contrib += 1
                            batch_metrics_by_mod_contrib[current_mod_num]["nan_ce_inputs"] += 1

                        batch_total_count_contrib += 1
                        batch_metrics_by_mod_contrib[current_mod_num]["count"] += 1

                        # Top-K Accuracy (on single logit vector)
                        pred_token_id_top1 = pred_logits_for_F.argmax().item()
                        if pred_token_id_top1 == actual_F_token_val.item():
                            batch_correct_top1_contrib += 1
                            batch_metrics_by_mod_contrib[current_mod_num]["correct_top1"] += 1

                        _, topk_indices = torch.topk(pred_logits_for_F, 10)
                        topk_indices_list = topk_indices.tolist()

                        if actual_F_token_val.item() in topk_indices_list[:5]:
                            batch_correct_top5_contrib += 1
                            batch_metrics_by_mod_contrib[current_mod_num]["correct_top5"] += 1
                        if actual_F_token_val.item() in topk_indices_list:  # Covers top 10
                            batch_correct_top10_contrib += 1
                            batch_metrics_by_mod_contrib[current_mod_num]["correct_top10"] += 1

                        # Continuous value prediction
                        mod_name_actual = self.number_to_modality_name.get(current_mod_num)
                        if mod_name_actual and mod_name_actual in self.mod2bininfo:
                            token_indices_np, bin_midpoints_np = self.mod2bininfo[mod_name_actual]
                            if len(token_indices_np) > 0 and len(bin_midpoints_np) > 0:
                                probs_bins = self._stable_softmax_for_bins(pred_logits_for_F, token_indices_np)
                                if probs_bins.numel() > 0 and len(probs_bins) == len(bin_midpoints_np):
                                    pred_cont_val = (probs_bins * torch.from_numpy(bin_midpoints_np).to(device=device,
                                                                                                        dtype=probs_bins.dtype)).sum().item()
                                    try:
                                        # turn pred_cont_val and actual_F_cont_val to float16
                                        pred_cont_val = pred_cont_val.to(dtype=torch.float16)
                                        actual_F_cont_val = pred_cont_val.to(dtype=torch.float16)

                                    except Exception as e:
                                        # print(e)
                                        pred_cont_val = np.float16(pred_cont_val)
                                        actual_F_cont_val = np.float16(actual_F_cont_val)

                                    if not (np.isnan(pred_cont_val) or np.isnan(actual_F_cont_val.item())):
                                        batch_overall_expected_vals_contrib.append(pred_cont_val)
                                        batch_overall_real_vals_contrib.append(actual_F_cont_val.item())
                                        batch_metrics_by_mod_contrib[current_mod_num]["expected_vals"].append(
                                            pred_cont_val)
                                        batch_metrics_by_mod_contrib[current_mod_num]["real_vals"].append(
                                            actual_F_cont_val.item())
                                        batch_metrics_by_mod_contrib[current_mod_num]["pids"].append(
                                            current_batch_pids_list[i_sample].item())
                                    else:
                                        batch_metrics_by_mod_contrib[current_mod_num]["nan_cont_preds"] += 1

                # --- Aggregate batch contributions to overall rank-local accumulators ---
                total_ce_sum += batch_total_ce_sum_contrib
                total_ce_count += batch_total_ce_count_contrib
                total_nonfinite_ce_count += batch_nonfinite_ce_count_contrib
                total_count += batch_total_count_contrib
                correct_top1 += batch_correct_top1_contrib
                correct_top5 += batch_correct_top5_contrib
                correct_top10 += batch_correct_top10_contrib

                overall_expected_vals.extend(batch_overall_expected_vals_contrib)
                overall_real_vals.extend(batch_overall_real_vals_contrib)

                for m, metrics_contrib in batch_metrics_by_mod_contrib.items():
                    metrics_by_mod[m]["ce_sum"] += metrics_contrib["ce_sum"]
                    metrics_by_mod[m]["ce_count"] += metrics_contrib["ce_count"]
                    metrics_by_mod[m]["count"] += metrics_contrib["count"]
                    metrics_by_mod[m]["correct_top1"] += metrics_contrib["correct_top1"]
                    metrics_by_mod[m]["correct_top5"] += metrics_contrib["correct_top5"]
                    metrics_by_mod[m]["correct_top10"] += metrics_contrib["correct_top10"]
                    metrics_by_mod[m]["expected_vals"].extend(metrics_contrib["expected_vals"])
                    metrics_by_mod[m]["real_vals"].extend(metrics_contrib["real_vals"])
                    metrics_by_mod[m]["nan_ce_inputs"] += metrics_contrib.get("nan_ce_inputs", 0)
                    metrics_by_mod[m]["nan_cont_preds"] += metrics_contrib.get("nan_cont_preds", 0)
                    metrics_by_mod[m]["pids"].extend(metrics_contrib["pids"])

            except Exception as e:
                raise RuntimeError(
                    f"Synthetic longitudinal evaluation failed at batch {batch_idx} "
                    f"on rank {self.fabric.global_rank}."
                ) from e

        # --- END OF BATCH LOOP ---

        # --- START: DDP Synchronization (from infer_longitudinal) ---
        if self.fabric.world_size > 1:
            # dev = self.device # Already defined
            rank = self.fabric.global_rank
            # torch.cuda.set_device(rank) # Usually handled by Fabric

            # Store pre-sync values for optional debugging
            # pre_total_count = total_count
            # pre_total_ce_sum = total_ce_sum

            # 1. Wrap overall scalars
            total_ce_t = torch.tensor(total_ce_sum, dtype=torch.float64, device=device)
            total_ce_count_t = torch.tensor(total_ce_count, dtype=torch.long, device=device)
            total_nonfinite_ce_count_t = torch.tensor(total_nonfinite_ce_count, dtype=torch.long, device=device)
            total_cnt_t = torch.tensor(total_count, dtype=torch.long, device=device)
            top1_t = torch.tensor(correct_top1, dtype=torch.long, device=device)
            top5_t = torch.tensor(correct_top5, dtype=torch.long, device=device)
            top10_t = torch.tensor(correct_top10, dtype=torch.long, device=device)

            # 2. All-reduce overall scalars
            for t_scalar in (
                    total_ce_t, total_ce_count_t, total_nonfinite_ce_count_t,
                    total_cnt_t, top1_t, top5_t, top10_t):
                self.fabric.all_reduce(t_scalar, reduce_op="sum")

            total_ce_sum = total_ce_t.item()
            total_ce_count = total_ce_count_t.item()
            total_nonfinite_ce_count = total_nonfinite_ce_count_t.item()
            total_count = total_cnt_t.item()
            correct_top1 = top1_t.item()
            correct_top5 = top5_t.item()
            correct_top10 = top10_t.item()

            # if rank == 0: print(f"[Sync Check] total_count before={pre_total_count}, after={total_count}")

            # 3. Reduce per-modality scalar metrics
            # Make a copy of keys before iterating if modifying dict, but here we modify values
            # Ensure all ranks have a consistent set of keys from `interesting_mods` if some mods had 0 counts on some ranks
            # The defaultdict handles missing keys locally. DDP for values is fine.
            # Create a temporary metrics_by_mod for sending, ensuring all interesting_mods are present

            # Create a list of all keys present across all ranks for per-modality metrics
            local_mod_keys = list(metrics_by_mod.keys())
            gathered_keys_list = [None] * self.fabric.world_size
            torch.distributed.all_gather_object(gathered_keys_list, local_mod_keys)

            all_mod_keys_global_set = set()
            if rank == 0:
                for key_list_from_rank in gathered_keys_list:
                    all_mod_keys_global_set.update(key_list_from_rank)

            # Broadcast the global set of keys
            keys_to_bcast_container = [list(all_mod_keys_global_set)] if rank == 0 else [None]
            torch.distributed.broadcast_object_list(keys_to_bcast_container, src=0)
            all_mod_keys_global = keys_to_bcast_container[0]

            # Batch all per-modality scalar metrics into ONE all_reduce call
            sorted_mod_keys = sorted(all_mod_keys_global)
            n_mods = len(sorted_mod_keys)
            scalar_fields = ("ce_sum", "ce_count", "count", "correct_top1", "correct_top5", "correct_top10",
                             "nan_ce_inputs", "nan_cont_preds")
            all_mod_metrics = torch.zeros(n_mods, len(scalar_fields), dtype=torch.float64, device=device)
            for i, m_key in enumerate(sorted_mod_keys):
                for j, sf in enumerate(scalar_fields):
                    all_mod_metrics[i, j] = metrics_by_mod[m_key][sf]

            self.fabric.all_reduce(all_mod_metrics, reduce_op="sum")

            for i, m_key in enumerate(sorted_mod_keys):
                for j, sf in enumerate(scalar_fields):
                    val = all_mod_metrics[i, j].item()
                    metrics_by_mod[m_key][sf] = val if sf == "ce_sum" else int(val)

            # 4. Gather continuous-value lists (expected_vals, real_vals)
            torch.cuda.synchronize()
            local_continuous_data = {
                m: {"expected_vals": metrics_by_mod[m]["expected_vals"],
                    "real_vals": metrics_by_mod[m]["real_vals"],
                    "pids": metrics_by_mod[m]["pids"], }
                for m in all_mod_keys_global
            }

            gathered_continuous_data_all_ranks = [None] * self.fabric.world_size
            torch.distributed.all_gather_object(gathered_continuous_data_all_ranks, local_continuous_data)

            # 5. Merge gathered continuous lists on Rank 0
            if rank == 0:
                # First, clear existing lists in rank 0's metrics_by_mod for relevant keys
                for m_key in all_mod_keys_global:
                    metrics_by_mod[m_key]["expected_vals"] = []
                    metrics_by_mod[m_key]["real_vals"] = []
                    metrics_by_mod[m_key]["pids"] = []

                for rank_data_dict in gathered_continuous_data_all_ranks:
                    for m_key, sub_dict_from_rank in rank_data_dict.items():
                        if m_key in metrics_by_mod:  # Should always be true due to all_mod_keys_global
                            metrics_by_mod[m_key]["expected_vals"].extend(sub_dict_from_rank["expected_vals"])
                            metrics_by_mod[m_key]["real_vals"].extend(sub_dict_from_rank["real_vals"])
                            metrics_by_mod[m_key]["pids"].extend(sub_dict_from_rank["pids"])

                # Reconstruct overall_expected_vals on rank 0 from the synced metrics_by_mod
                # This matches how infer_longitudinal handles it.
                overall_expected_vals = []
                overall_real_vals = []
                overall_pids = []
                for m_key in all_mod_keys_global:
                    if metrics_by_mod[m_key]["count"] > 0 and self.number_to_modality_name.get(
                            m_key) in self.mod2bininfo:  # Is continuous
                        overall_expected_vals.extend(metrics_by_mod[m_key]["expected_vals"])
                        overall_real_vals.extend(metrics_by_mod[m_key]["real_vals"])
                        overall_pids.extend(metrics_by_mod[m_key]["pids"])
        # --- END: DDP Synchronization ---
        # If not DDP, overall_expected_vals and metrics_by_mod are already rank 0's view.
        # The reconstruction of overall_expected_vals for rank 0 in DDP block is correct.
        # For single GPU, this reconstruction is not strictly needed if overall_expected_vals was populated correctly.
        # Let's ensure it's consistent:
        if self.fabric.world_size == 1 and self.fabric.global_rank == 0:
            # For single GPU, overall_expected_vals is already populated.
            # However, to match the structure where it might be derived from metrics_by_mod post-potential-DDP:
            temp_overall_expected = []
            temp_overall_real = []
            temp_overall_pids = []
            for m_key_single_gpu in metrics_by_mod:  # Iterate over keys present
                if metrics_by_mod[m_key_single_gpu]["count"] > 0 and self.number_to_modality_name.get(
                        m_key_single_gpu) in self.mod2bininfo:
                    temp_overall_expected.extend(metrics_by_mod[m_key_single_gpu]["expected_vals"])
                    temp_overall_real.extend(metrics_by_mod[m_key_single_gpu]["real_vals"])
                    temp_overall_pids.extend(metrics_by_mod[m_key_single_gpu]["pids"])
            overall_expected_vals = temp_overall_expected
            overall_real_vals = temp_overall_real

        # --- START: Final Aggregation & Logging (Rank 0 only, from infer_longitudinal) ---
        # This entire block runs only on rank 0 due to fabric.global_rank checks or by design of DDP.
        # If not DDP, it runs. If DDP, only rank 0 has the fully aggregated data.
        final_metrics_to_return = {}  # Will be populated by rank 0

        if self.fabric.global_rank == 0:
            final_metrics_to_return = self._log_longitudinal_metrics(
                mode=mode,
                metrics_by_mod=metrics_by_mod,
                total_ce_sum=total_ce_sum,
                total_ce_count=total_ce_count,
                total_nonfinite_ce_count=total_nonfinite_ce_count,
                total_count=total_count,
                correct_top1=correct_top1,
                correct_top5=correct_top5,
                correct_top10=correct_top10,
                overall_expected_vals=overall_expected_vals,
                overall_real_vals=overall_real_vals,
            )

        # --- END: Final Aggregation & Logging ---

        self.fabric.barrier()  # Ensure all processes finish before model mode changes
        self.model.train()
        return final_metrics_to_return if self.fabric.global_rank == 0 else {}

    def _generate_future_timestamp_features(self, base_time_features_tensor_cpu, months_to_add):
        """
        Calculates the timestamp features for a future month based on the last known time.
        Args:
            base_time_features_tensor_cpu (torch.Tensor): Shape [num_time_features], CPU tensor.
                                                           Represents the last known timestamp features.
            months_to_add (int): Number of months to add to the base time.
        Returns:
            torch.Tensor: Shape [num_time_features], CPU tensor with future timestamp features.
        """
        if not hasattr(self, 'time_dim_order') or not self.time_dim_order:
            raise AttributeError("Trainer instance must have 'time_dim_order' attribute properly initialized.")

        last_time_np = base_time_features_tensor_cpu.numpy()

        # Ensure indices are correct based on self.time_dim_order
        year_idx_local = self.time_dim_order.index('year')
        month_idx_local = self.time_dim_order.index('month')
        day_idx_local = self.time_dim_order.index('day_of_month')
        # Other indices for completeness if needed by datetime
        hour_idx_local = self.time_dim_order.index('hour')
        minute_idx_local = self.time_dim_order.index('minute')

        current_year = int(last_time_np[year_idx_local])
        current_month_0_based = int(last_time_np[month_idx_local])

        target_day_of_month = 15  # 1-indexed for datetime
        target_hour = int(last_time_np[hour_idx_local])  # Or standardize, e.g., 12
        target_minute = int(last_time_np[minute_idx_local])  # Or standardize, e.g., 0
        target_sleep_status = 0

        months_to_add = int(months_to_add)

        total_future_months_0_based = current_month_0_based + months_to_add

        future_year_offset = total_future_months_0_based // 12
        future_month_0_based = int(total_future_months_0_based % 12)
        future_year = int(current_year + future_year_offset)

        calendar_year = future_year + int(self.config.calendar_year_origin)
        try:
            future_dt = datetime.datetime(calendar_year, future_month_0_based + 1, target_day_of_month,
                                          target_hour, target_minute)
        except ValueError:
            future_dt = datetime.datetime(calendar_year, future_month_0_based + 1, 1,
                                          target_hour, target_minute)

        future_day_of_week_0_based = future_dt.weekday()
        future_day_of_month_0_based = future_dt.day - 1

        future_features_list = [0] * len(self.time_dim_order)
        future_features_list[self.time_dim_order.index('day_of_week')] = future_day_of_week_0_based
        future_features_list[self.time_dim_order.index('hour')] = target_hour
        future_features_list[self.time_dim_order.index('minute')] = target_minute
        future_features_list[self.time_dim_order.index('month')] = future_month_0_based
        future_features_list[self.time_dim_order.index('year')] = future_year
        future_features_list[self.time_dim_order.index('day_of_month')] = future_day_of_month_0_based
        future_features_list[self.time_dim_order.index('sleep')] = target_sleep_status

        return torch.tensor(future_features_list, dtype=torch.long)

    def _predict_expected_value_from_logits(self, logits_for_token, target_mod_id):
        """
        Calculates expected real value from logits, restricted to target_mod_id's bins.
        Args:
            logits_for_token (torch.Tensor): 1D tensor of logits [vocab_size], on device.
            target_mod_id (int): The modality ID of the target.
        Returns:
            float: Expected real value, or NaN if an error occurs.
        """
        target_mod_name = self.number_to_modality_name.get(target_mod_id)
        if not target_mod_name or target_mod_name not in self.mod2bininfo:
            # print(f"Warning: No bin info for mod_id {target_mod_id} (name: {target_mod_name}). Cannot get expected value.")
            return float('nan')

        token_indices_np, bin_midpoints_np = self.mod2bininfo[target_mod_name]

        if len(token_indices_np) == 0 or len(bin_midpoints_np) == 0:
            # print(f"Warning: Empty bin/token info for {target_mod_name}.")
            return float('nan')

        # Assuming self.model has _stable_softmax_for_bins or it's globally accessible
        # For this standalone example, let's define a simplified version:

        # --- Simplified Stable Softmax for Bins (mimicking model's internal) ---
        if not hasattr(self.model, '_stable_softmax_for_bins'):
            # Fallback or raise error if this critical helper is missing
            # print("Critical: _stable_softmax_for_bins not found on model. Using basic softmax.")

            # Basic softmax restricted to bins (less stable for extreme logits)
            token_indices_torch = torch.from_numpy(token_indices_np).long().to(logits_for_token.device)
            sub_logits = logits_for_token[token_indices_torch]
            if sub_logits.numel() == 0: return float('nan')
            probs_bins = F.softmax(sub_logits, dim=-1)
        else:
            probs_bins = self.model._stable_softmax_for_bins(logits_for_token, token_indices_np)
        # --- End Simplified Stable Softmax ---

        if probs_bins.numel() == 0 or len(probs_bins) != len(bin_midpoints_np):
            # print(f"Warning: Mismatch or empty probabilities for {target_mod_name}. Probs len: {len(probs_bins)}, Bins len: {len(bin_midpoints_np)}")
            return float('nan')

        bin_midpoints_tensor = torch.from_numpy(bin_midpoints_np).to(device=probs_bins.device, dtype=probs_bins.dtype)
        expected_val = torch.sum(probs_bins * bin_midpoints_tensor).item()
        return expected_val

    def _get_subject_data_tensors_cpu(self, global_subject_idx):
        """Compatibility wrapper returning modality, continuous, token, and time rows on CPU."""
        return self._get_subject_rows(global_subject_idx, to_cpu=True)

    def _get_actual_v1_value_cpu_direct(self, global_subject_idx, target_mod_id_for_v1, year_v1_for_val):
        """
        Gets the latest continuous value of target_mod_id_for_v1 on or before year_v1_for_val
        for the subject identified by global_subject_idx, using full dataset tensors directly.
        """
        full_mods_cpu, full_conts_cpu, _, full_time_cpu = self._get_subject_data_tensors_cpu(
            global_subject_idx
        )
        if full_mods_cpu is None:
            return np.nan

        non_pad_mask = (full_mods_cpu != self.mask_modality_val)
        if not non_pad_mask.any():
            return np.nan

        s_mod_v_cpu = full_mods_cpu[non_pad_mask]
        s_cont_v_cpu = full_conts_cpu[non_pad_mask]  # Unpadded continuous values
        s_time_v_cpu = full_time_cpu[non_pad_mask]

        # Ensure year_idx is an attribute of Trainer
        if not hasattr(self, 'year_idx') or self.year_idx is None:
            print("Warning: self.year_idx not set in _get_actual_v1_value_cpu_direct")
            return np.nan

        v1_val_mask = (s_mod_v_cpu == target_mod_id_for_v1) & (s_time_v_cpu[:, self.year_idx] <= year_v1_for_val)
        v1_indices_in_unpadded = v1_val_mask.nonzero(as_tuple=True)[0]

        if len(v1_indices_in_unpadded) == 0:
            return np.nan

        relevant_times_for_v1 = s_time_v_cpu[v1_indices_in_unpadded, self.year_idx]
        latest_year_among_candidates = relevant_times_for_v1.max().item()

        final_candidates_mask = (relevant_times_for_v1 == latest_year_among_candidates)
        final_candidate_indices_in_v1_indices_unpadded = final_candidates_mask.nonzero(as_tuple=True)[0]

        # Among those in the latest year, pick the one appearing last in the unpadded sequence
        actual_chosen_index_in_unpadded_seq = v1_indices_in_unpadded[
            final_candidate_indices_in_v1_indices_unpadded].max().item()

        return s_cont_v_cpu[actual_chosen_index_in_unpadded_seq].item()

    def _get_all_observed_values_for_modality(self, global_subject_idx, target_mod_id):
        """
        Fetches all observed continuous values and their timestamps for a specific modality
        for a given subject.

        Args:
            global_subject_idx (int): The global index of the subject in the base dataset.
            target_mod_id (int): The modality ID to search for.

        Returns:
            list: A list of tuples, where each tuple is
                  (encoded_year, zero_based_month, continuous_value).
                  Returns an empty list if no data is found.
        """
        mods_cpu, conts_cpu, _, time_cpu = self._get_subject_data_tensors_cpu(global_subject_idx)
        if mods_cpu is None:
            return []

        non_pad_mask = (mods_cpu != self.mask_modality_val)
        if not non_pad_mask.any():
            return []

        s_mod_v = mods_cpu[non_pad_mask]
        s_cont_v = conts_cpu[non_pad_mask]
        s_time_v = time_cpu[non_pad_mask]

        target_mask = (s_mod_v == target_mod_id)
        if not target_mask.any():
            return []

        observed_indices = target_mask.nonzero(as_tuple=True)[0]

        observed_data = []
        for idx in observed_indices:
            time_features = s_time_v[idx]
            year = time_features[self.year_idx].item()
            month_0_based = time_features[self.time_dim_order.index('month')].item()
            value = s_cont_v[idx].item()

            if not np.isnan(value):
                observed_data.append((int(year), int(month_0_based), value))

        return observed_data

    def _prepare_trajectory_query(
            self,
            global_idx,
            pid,
            target_mod_id,
            future_month_offsets,
            dummy_target_token,
            dummy_target_continuous,
            target_modality_tensor,
    ):
        """Prepare one participant's V1 context, future queries, and attention mask."""
        s_mod_cpu, s_cont_cpu, s_tok_cpu, s_time_cpu = self._get_subject_data_tensors_cpu(
            global_idx
        )
        if s_mod_cpu is None:
            return None

        non_pad_mask = s_mod_cpu != self.mask_modality_val
        if not non_pad_mask.any():
            return None

        s_tok = s_tok_cpu[non_pad_mask]
        s_cont = s_cont_cpu[non_pad_mask]
        s_mod = s_mod_cpu[non_pad_mask]
        s_time = s_time_cpu[non_pad_mask]
        if s_tok.shape[0] < 1:
            return None

        visit_marker_indices = (s_mod == self.visit_marking).nonzero(as_tuple=True)[0]
        if len(visit_marker_indices) == 0:
            return None

        v1_year = s_time[visit_marker_indices[0], self.year_idx].item()
        v1_year_mask = s_time[:, self.year_idx] == v1_year
        if not v1_year_mask.any():
            return None
        first_visit_end = v1_year_mask.nonzero(as_tuple=True)[0][-1].item()

        v1_tokens = s_tok[:first_visit_end + 1]
        v1_continuous = s_cont[:first_visit_end + 1]
        v1_modalities = s_mod[:first_visit_end + 1]
        v1_time = s_time[:first_visit_end + 1]
        v1_length = int(v1_tokens.shape[0])
        if v1_length == 0:
            return None

        actual_v1_value = self._get_actual_v1_value_cpu_direct(
            global_idx, target_mod_id, v1_year
        )
        all_observed_data = self._get_all_observed_values_for_modality(
            global_idx, target_mod_id
        )

        query_tokens = []
        query_continuous = []
        query_modalities = []
        query_times = []
        last_v1_time = v1_time[-1]
        for months_to_add in future_month_offsets:
            query_tokens.append(dummy_target_token.cpu())
            query_continuous.append(dummy_target_continuous.cpu())
            query_modalities.append(target_modality_tensor.cpu())
            query_times.append(
                self._generate_future_timestamp_features(last_v1_time, months_to_add).unsqueeze(0)
            )

        sequence_tokens = torch.cat([v1_tokens] + query_tokens)
        sequence_continuous = torch.cat([v1_continuous] + query_continuous)
        sequence_modalities = torch.cat([v1_modalities] + query_modalities)
        sequence_time = torch.cat([v1_time] + query_times)

        max_full_sequence_length = (
            self.config.max_seq_length
            + 1
            - int(self.config.use_dedicated_sink_token)
        )
        if sequence_tokens.shape[0] > max_full_sequence_length:
            num_queries_to_keep = max_full_sequence_length - v1_length
            if num_queries_to_keep <= 0:
                return None
            truncate_len = v1_length + num_queries_to_keep
            sequence_tokens = sequence_tokens[:truncate_len]
            sequence_continuous = sequence_continuous[:truncate_len]
            sequence_modalities = sequence_modalities[:truncate_len]
            sequence_time = sequence_time[:truncate_len]

        retained_query_count = int(sequence_tokens.shape[0] - v1_length)
        input_length = sequence_tokens.shape[0] - 1
        if input_length <= 0:
            return None

        attention_mask = torch.zeros(input_length, input_length, dtype=torch.bool)
        attention_mask[:v1_length, :v1_length] = torch.tril(
            torch.ones(v1_length, v1_length, dtype=torch.bool)
        )
        query_input_indices = torch.arange(v1_length, input_length)
        attention_mask[query_input_indices, :v1_length] = True
        attention_mask[query_input_indices, query_input_indices] = True

        return {
            'pid': pid,
            'tokens': sequence_tokens,
            'conts': sequence_continuous,
            'mods': sequence_modalities,
            'time': sequence_time,
            'attn_mask': attention_mask,
            'v1_actual': actual_v1_value,
            'all_observed': all_observed_data,
            'v1_length': v1_length,
            'v1_year': v1_year,
            'retained_query_count': retained_query_count,
        }

    @torch.no_grad()
    def predict_future_trajectory_parallel_queries(self, loader, target_modality_name: str,
                                                   num_years=5, steps_per_year=12, mode="Test"):
        """
        Predicts a future trajectory for a target modality using parallel query prompts,
        where one model pass generates predictions for all future time steps for a participant.
        This version is enhanced with detailed debugging, asserts, and a more comprehensive return structure.

        Returns:
            A tuple of two dictionaries (predictions_only_dict, combined_trajectory_dict):
            1. predictions_only_dict (dict): Maps participant ID to a NumPy array of shape
               (1 + total_future_steps,). The first element is the actual observed V1 value,
               followed by the predicted values for each future step.
            2. combined_trajectory_dict (dict): Maps participant ID to a dictionary:
               {
                   'trajectory': np.array of shape (1 + total_future_steps,), containing a mix of
                                 actual V1 value, any ACTUALLY OBSERVED future values, and
                                 PREDICTED values for the remaining future steps.
                   'indicator': np.array of the same shape, with string values 'v1_actual',
                                'observed_future', or 'generated_future' for each point.
               }
        """
        if isinstance(num_years, (bool, np.bool_)) or not isinstance(
                num_years, (int, np.integer)) or num_years <= 0:
            raise ValueError("num_years must be a positive integer.")
        if (isinstance(steps_per_year, (bool, np.bool_)) or
                not isinstance(steps_per_year, (int, np.integer)) or
                steps_per_year <= 0 or 12 % int(steps_per_year) != 0):
            raise ValueError("steps_per_year must be a positive integer divisor of 12.")

        self.model.eval()
        device = self.device

        months_per_step = 12 // int(steps_per_year)
        total_future_steps = int(num_years) * int(steps_per_year)
        future_month_offsets = [
            (step + 1) * months_per_step for step in range(total_future_steps)
        ]

        # --- Dictionaries for storing results ---
        predictions_only_dict = {}
        combined_trajectory_dict = {}

        print(
            f"\n--- Starting Future Trajectory Prediction for '{target_modality_name}' ({mode}, Parallel Queries) ---")
        print(f"Predicting {total_future_steps} future steps over {num_years} years.")

        # --- Assert and Initialize required attributes ---
        assert hasattr(self, 'time_dim_order'), "Trainer must have 'time_dim_order' attribute."
        self.year_idx = self.time_dim_order.index('year')
        assert hasattr(self, 'visit_marking'), "Trainer must have 'visit_marking' attribute."

        # --- Target Modality Setup ---
        assert target_modality_name in self.modality_name_to_number, f"Modality '{target_modality_name}' not found."
        target_mod_id = self.modality_name_to_number[target_modality_name]
        print(f"Target Modality: {target_modality_name} (ID: {target_mod_id})")
        assert target_modality_name in self.mod2bininfo, f"Bin info for '{target_modality_name}' not found."

        # --- Matched query token and continuous-value setup ---
        target_token_indices, target_bin_midpoints = self.mod2bininfo[target_modality_name]
        if len(target_token_indices) == 0 or len(target_bin_midpoints) == 0:
            raise ValueError(f"No token/bin values available for '{target_modality_name}'.")
        dummy_target_token_id_val = int(target_token_indices[0])
        dummy_target_continuous_val = float(target_bin_midpoints[0])
        print(f"Using dummy token ID {dummy_target_token_id_val} for querying.")
        dummy_target_token_tensor_global = torch.tensor([dummy_target_token_id_val], dtype=torch.long)
        dummy_target_continuous_tensor_global = torch.tensor(
            [dummy_target_continuous_val], dtype=torch.float32
        )
        target_mod_id_tensor_global = torch.tensor([target_mod_id], dtype=torch.long)

        # --- Main Batch Loop ---
        for batch_idx, batch_data_tuple in enumerate(
                loader):
            if len(batch_data_tuple) != 5: continue

            tokens_b_orig, conts_b_orig, mods_b_orig, time_b_orig, pids_b_orig = batch_data_tuple
            B_orig = tokens_b_orig.shape[0]

            batch_s_query_parts = []

            # --- Participant Loop (within batch) to prepare sequences ---
            for i_sample in range(B_orig):
                pid = pids_b_orig[i_sample].item()
                try:
                    global_idx = self.index.index(pid)
                except ValueError:
                    continue

                query_part = self._prepare_trajectory_query(
                    global_idx,
                    pid,
                    target_mod_id,
                    future_month_offsets,
                    dummy_target_token_tensor_global,
                    dummy_target_continuous_tensor_global,
                    target_mod_id_tensor_global,
                )
                if query_part is not None:
                    batch_s_query_parts.append(query_part)

            if not batch_s_query_parts: continue

            # --- Pad and Batch Process ---
            # Determine max length for padding this batch
            max_len_full = max(p['tokens'].shape[0] for p in batch_s_query_parts)
            max_len_input = max_len_full - 1
            B_proc = len(batch_s_query_parts)

            padded_tokens = torch.zeros(B_proc, max_len_full, dtype=torch.long)
            padded_conts = torch.zeros(B_proc, max_len_full, dtype=torch.float16)  # Unused in this method, but kept for
            # consistency
            padded_mods = torch.full((B_proc, max_len_full), self.mask_modality_val, dtype=torch.long)
            padded_time = torch.zeros(
                B_proc,
                max_len_full,
                batch_s_query_parts[0]['time'].shape[-1],
                dtype=torch.long,
            )
            padded_attn_mask = torch.zeros(B_proc, 1, max_len_input, max_len_input, dtype=torch.bool)

            for i, part in enumerate(batch_s_query_parts):
                len_i = part['tokens'].shape[0]
                padded_tokens[i, :len_i] = part['tokens']
                padded_conts[i, :len_i] = part['conts']
                padded_mods[i, :len_i] = part['mods']
                padded_time[i, :len_i] = part['time']
                len_in_i = part['attn_mask'].shape[0]
                padded_attn_mask[i, 0, :len_in_i, :len_in_i] = part['attn_mask']

            # --- Model Inference ---
            fp_dtype = self.autocast_dtype
            with torch.autocast(device_type="cuda", dtype=fp_dtype):
                logits_batch = self.model(
                    padded_tokens[:, :-1].to(device), padded_conts[:, :-1].to(device),
                    padded_mods.to(device),
                    padded_time.to(device), mask=padded_attn_mask.to(device), eval_=True
                )

            # --- Extract Predictions and Build Results ---
            for i, part in enumerate(batch_s_query_parts):
                pid = part['pid']
                v1_length = part['v1_length']

                future_preds = []
                for step in range(total_future_steps):
                    if step >= part['retained_query_count']:
                        future_preds.append(np.nan)
                        continue

                    logit_idx = v1_length - 1 + step + int(self.config.use_dedicated_sink_token)
                    if logit_idx >= logits_batch.shape[1]:
                        future_preds.append(np.nan)
                        continue

                    logits_for_step = logits_batch[i, logit_idx, :]
                    pred_val = self._predict_expected_value_from_logits(logits_for_step, target_mod_id)
                    future_preds.append(pred_val)

                # 1. Store predictions_only_dict result
                predictions_only_dict[pid] = np.array([part['v1_actual']] + future_preds, dtype=np.float32)

                # 2. Build combined_trajectory_dict result
                combined_timeline = {}  # Key: (year, month_0_based)

                # Add generated points
                last_v1_time_features_for_timeline = part['time'][v1_length - 1]
                for months_to_add, pred in zip(future_month_offsets, future_preds):
                    future_time = self._generate_future_timestamp_features(
                        last_v1_time_features_for_timeline, months_to_add
                    )
                    key = (future_time[self.year_idx].item(), future_time[self.time_dim_order.index('month')].item())
                    combined_timeline[key] = {'value': pred, 'type': 'generated_future'}

                # Add observed future points (overwriting generated ones)
                for obs_year, obs_month_0_based, obs_val in part['all_observed']:
                    # Check if this observed point is in the future prediction window
                    if obs_year > part['v1_year'] or (
                            obs_year == part['v1_year'] and obs_month_0_based > last_v1_time_features_for_timeline[
                        self.time_dim_order.index('month')].item()):
                        key = (obs_year, obs_month_0_based)
                        if key in combined_timeline:  # Only overwrite if it falls on a predicted month
                            combined_timeline[key] = {'value': obs_val, 'type': 'observed_future'}

                # Convert timeline dict to sorted lists
                sorted_timeline_keys = sorted(combined_timeline.keys())

                # Prepend V1 actual
                trajectory_values = [part['v1_actual']]
                indicator_values = ['v1_actual']

                for key in sorted_timeline_keys:
                    trajectory_values.append(combined_timeline[key]['value'])
                    indicator_values.append(combined_timeline[key]['type'])

                combined_trajectory_dict[pid] = {
                    'trajectory': np.array(trajectory_values, dtype=np.float32),
                    'indicator': np.array(indicator_values)
                }

                # --- Plotting ---
                # plot only first 10 participants

        # --- DDP Synchronization (if applicable) ---
        if self.fabric.world_size > 1:
            # Sync predictions_only_dict
            gathered_preds_only = [None] * self.fabric.world_size
            torch.distributed.all_gather_object(gathered_preds_only, predictions_only_dict)

            # Sync combined_trajectory_dict
            gathered_combined = [None] * self.fabric.world_size
            torch.distributed.all_gather_object(gathered_combined, combined_trajectory_dict)

            if self.fabric.global_rank == 0:
                # Merge predictions_only_dict
                merged_preds_only = {}
                for rank_dict in gathered_preds_only: merged_preds_only.update(rank_dict)
                predictions_only_dict = merged_preds_only

                # Merge combined_trajectory_dict
                merged_combined = {}
                for rank_dict in gathered_combined: merged_combined.update(rank_dict)
                combined_trajectory_dict = merged_combined
            else:
                predictions_only_dict, combined_trajectory_dict = {}, {}

        self.model.train()  # Set back to training mode
        self.fabric.barrier()  # Final sync before returning
        print(f"--- Finished Future Trajectory Prediction for '{target_modality_name}' ---")
        return predictions_only_dict, combined_trajectory_dict

    def _align_model_and_baseline_values(
            self, *, mod_num, mod_name, model_data, baseline_df
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Align model and baseline rows and validate their shared target values."""
        if not all(k in model_data for k in ['expected_vals', 'real_vals', 'pids']) or not model_data.get('pids'):
            return None

        model_pids_np = np.array(model_data['pids'])
        model_preds_np = np.array(model_data['expected_vals'], dtype=np.float32)
        model_trues_np = np.array(model_data['real_vals'], dtype=np.float32)

        if not isinstance(baseline_df, pd.DataFrame) or baseline_df.empty:
            return None

        try:
            baseline_pids_np = baseline_df['pid'].values
            baseline_trues_np = baseline_df['true_value'].values
            baseline_preds_np = baseline_df['predicted_value'].values.astype(np.float32)
        except KeyError:
            return None

        intersected_pids, model_indices, baseline_indices = np.intersect1d(
            model_pids_np, baseline_pids_np, return_indices=True
        )

        # Model truths in this path were retained at float16 precision. Compare
        # both sources at that stored precision before choosing a shared truth.
        with np.errstate(over='ignore', invalid='ignore'):
            model_truths_matched = model_trues_np[model_indices].astype(np.float16)
            baseline_truths_matched = baseline_trues_np[baseline_indices].astype(np.float16)

        paired_nans = np.isnan(model_truths_matched) & np.isnan(baseline_truths_matched)
        paired_infinities = (
                np.isinf(model_truths_matched)
                & np.isinf(baseline_truths_matched)
                & (np.signbit(model_truths_matched) == np.signbit(baseline_truths_matched))
        )
        paired_equal_finite = (
                np.isfinite(model_truths_matched)
                & np.isfinite(baseline_truths_matched)
                & (model_truths_matched == baseline_truths_matched)
        )
        truth_mismatch = ~(paired_nans | paired_infinities | paired_equal_finite)
        if np.any(truth_mismatch):
            mismatch_count = int(np.count_nonzero(truth_mismatch))
            with np.errstate(over='ignore', invalid='ignore'):
                mismatch_abs_diff = np.abs(
                    model_truths_matched[truth_mismatch].astype(np.float64)
                    - baseline_truths_matched[truth_mismatch].astype(np.float64)
                )
            finite_mismatch_abs_diff = mismatch_abs_diff[np.isfinite(mismatch_abs_diff)]
            if finite_mismatch_abs_diff.size > 0:
                mismatch_detail = (
                    "maximum finite absolute difference="
                    f"{float(finite_mismatch_abs_diff.max()):.8g}"
                )
            else:
                mismatch_detail = "non-finite truth mismatch"
            raise ValueError(
                f"Matched baseline truths disagree for modality '{mod_name}' ({mod_num}): "
                f"{mismatch_count} mismatch(es); {mismatch_detail}."
            )

        if len(intersected_pids) < 40:
            return None

        model_preds_final = model_preds_np[model_indices]
        baseline_preds_final = baseline_preds_np[baseline_indices]
        common_trues_final = model_trues_np[model_indices]

        valid_mask = ~np.isnan(model_preds_final) & ~np.isnan(baseline_preds_final) & ~np.isnan(common_trues_final)
        if valid_mask.sum() < 40:
            return None

        return (
            model_preds_final[valid_mask],
            baseline_preds_final[valid_mask],
            common_trues_final[valid_mask],
        )

    def compare_longitudinal_results_with_corresponding_linear_baseline(self, model_results_dict, mode="Test"):
        """
        Compares the model's longitudinal prediction performance against a pre-computed linear baseline.

        This method loads baseline results from a .pt file corresponding to the current
        test set split. It then finds the intersection of participants evaluated by both
        the model and the baseline for each modality. On this common set of participants,
        it calculates MAE, Pearson, and Spearman correlations for both, and logs the
        performance of each and the difference between them to Weights & Bienses.

        Args:
            model_results_dict (dict): The dictionary returned by a method like
                                       `infer_longitudinal_synthetic_prompt`.
                                       Expected structure: {mod_num: {'expected_vals': [], 'real_vals': [], 'pids': []}, ...}
            mode (str): The evaluation mode, used for naming logs (e.g., "Test").
        """

        print(f"\n--- Comparing Longitudinal Model Results with Linear Baseline ({mode}) ---")

        # 2. Load Baseline Data
        baseline_data_all_modalities = {}
        baseline_results_dir = self.config['baseline_results_dir']
        percent_test_val = self.config.get('percent_test')

        if percent_test_val is None:
            print("Warning: 'percent_test' not found in config. Cannot load baseline.")
            return
        else:
            # The baseline file is assumed to be from the hybrid (discrete input, continuous target) model
            baseline_file_path = f"{baseline_results_dir}/results_{self.config.dataset_version}_input_discrete_target_continuous_bmi_{percent_test_val}.pt"
            print(f"Loading baseline data from: {baseline_file_path}")
            try:
                # Ensure the file is loaded on CPU to avoid device mismatches
                baseline_data_all_modalities = torch.load(baseline_file_path, map_location='cpu', weights_only=False)
                if not baseline_data_all_modalities:
                    print(f"Warning: Baseline data file '{baseline_file_path}' is empty.")
                else:
                    print(f"Successfully loaded baseline data for {len(baseline_data_all_modalities)} modalities.")
            except FileNotFoundError:
                print(f"Warning: Baseline results file not found at '{baseline_file_path}'. Cannot perform comparison.")
                return
            except Exception as e:
                print(f"Warning: Error reading baseline file '{baseline_file_path}': {e}")
                return

        # 3. Iterate through model results and perform comparison
        all_diffs = {'MAE': [], 'PearsonR': [], 'SpearmanR': [], 'Z-MAE': []}
        all_significant_diffs = {'MAE': [], 'PearsonR': [], 'SpearmanR': [], 'Z-MAE': []}

        all_model_results = {
            'MAE': {},
            'PearsonR': {},
            'PearsonP': {},
            'SpearmanR': {},
            'SpearmanP': {},
        }
        all_significant_model_results = {
            'MAE': {},
            'PearsonR': {},
            'PearsonP': {},
            'SpearmanR': {},
            'SpearmanP': {},
        }
        all_baseline_results = {
            'MAE': {},
            'PearsonR': {},
            'PearsonP': {},
            'SpearmanR': {},
            'SpearmanP': {},
        }
        all_significant_baseline_results = {
            'MAE': {},
            'PearsonR': {},
            'PearsonP': {},
            'SpearmanR': {},
            'SpearmanP': {},
        }
        all_diff_results = {
            'MAE': {},
            'PearsonR': {},
            'SpearmanR': {},
            'Count': {},
        }

        all_significant_diff_results = {
            'MAE': {},
            'PearsonR': {},
            'SpearmanR': {},
            'Count': {},
        }

        # Sort for consistent logging order
        sorted_mod_nums = sorted(list(model_results_dict.keys()))

        for mod_num in sorted_mod_nums:
            mod_name = self.number_to_modality_name.get(mod_num)
            if not mod_name: continue

            model_data = model_results_dict.get(mod_num, {})
            aligned_values = self._align_model_and_baseline_values(
                mod_num=mod_num,
                mod_name=mod_name,
                model_data=model_data,
                baseline_df=baseline_data_all_modalities.get(mod_name),
            )
            if aligned_values is None:
                continue
            model_preds_final, baseline_preds_final, common_trues_final = aligned_values

            # F. Calculate Metrics
            # Model
            model_mae = np.mean(np.abs(model_preds_final - common_trues_final))
            model_pearson, model_spearman = np.nan, np.nan
            model_pearson_p, model_spearman_p = np.nan, np.nan
            if len(np.unique(common_trues_final)) > 1 and len(np.unique(model_preds_final)) > 1:
                model_pearson, model_pearson_p = pearsonr(model_preds_final, common_trues_final)
                model_spearman, model_spearman_p = spearmanr(model_preds_final, common_trues_final)

            # Baseline
            baseline_mae = np.mean(np.abs(baseline_preds_final - common_trues_final))
            baseline_pearson, baseline_spearman = np.nan, np.nan
            baseline_pearson_p, baseline_spearman_p = np.nan, np.nan
            if len(np.unique(common_trues_final)) > 1 and len(np.unique(baseline_preds_final)) > 1:
                baseline_pearson, baseline_pearson_p = pearsonr(baseline_preds_final, common_trues_final)
                baseline_spearman, baseline_spearman_p = spearmanr(baseline_preds_final, common_trues_final)

            # G. Calculate and store differences (Model - Baseline)
            # MAE: Negative is better. Pearson/Spearman: Positive is better.
            diff_mae = model_mae - baseline_mae
            std_stat = self.mod2stats.get(mod_name, {}).get("std", 1.0)
            std_stat = max(std_stat, 1e-8)  # Avoid division by zero

            model_z_mae = model_mae / std_stat
            baseline_z_mae = baseline_mae / std_stat
            diff_z_mae = model_z_mae - baseline_z_mae

            diff_pearson = model_pearson - baseline_pearson
            diff_spearman = model_spearman - baseline_spearman

            if not np.isnan(diff_mae): all_diffs['MAE'].append(diff_mae)
            if not np.isnan(diff_z_mae): all_diffs['Z-MAE'].append(diff_z_mae)
            if not np.isnan(diff_pearson): all_diffs['PearsonR'].append(diff_pearson)
            if not np.isnan(diff_spearman): all_diffs['SpearmanR'].append(diff_spearman)

            if (model_pearson_p < 0.05 and model_spearman_p < 0.05 and
                    baseline_pearson_p < 0.05 and baseline_spearman_p < 0.05):
                all_significant_diffs['MAE'].append(diff_mae)
                all_significant_diffs['Z-MAE'].append(diff_z_mae)
                all_significant_diffs['PearsonR'].append(diff_pearson)
                all_significant_diffs['SpearmanR'].append(diff_spearman)
            # If any of the p-values are NaN, we treat them as non-significant

            # H. store results in all_*_results dicts
            all_model_results['MAE'][mod_name] = model_mae
            all_model_results['PearsonR'][mod_name] = model_pearson if not np.isnan(model_pearson) else 0.0
            all_model_results['PearsonP'][mod_name] = model_pearson_p if not np.isnan(model_pearson_p) else 0.0
            all_model_results['SpearmanR'][mod_name] = model_spearman if not np.isnan(model_spearman) else 0.0
            all_model_results['SpearmanP'][mod_name] = model_spearman_p if not np.isnan(model_spearman_p) else 0.0

            all_baseline_results['MAE'][mod_name] = baseline_mae
            all_baseline_results['PearsonR'][mod_name] = baseline_pearson if not np.isnan(baseline_pearson) else 0.0
            all_baseline_results['PearsonP'][mod_name] = baseline_pearson_p if not np.isnan(baseline_pearson_p) else 0.0
            all_baseline_results['SpearmanR'][mod_name] = baseline_spearman if not np.isnan(baseline_spearman) else 0.0
            all_baseline_results['SpearmanP'][mod_name] = baseline_spearman_p if not np.isnan(
                baseline_spearman_p) else 0.0

            all_diff_results['MAE'][mod_name] = diff_mae
            all_diff_results['PearsonR'][mod_name] = diff_pearson if not np.isnan(diff_pearson) else 0.0
            all_diff_results['SpearmanR'][mod_name] = diff_spearman if not np.isnan(diff_spearman) else 0.0
            all_diff_results['Count'][mod_name] = len(common_trues_final)

            # if all p values are sig - add to all_significant_*_results dicts
            if model_pearson_p < 0.05 and model_spearman_p < 0.05 and baseline_pearson_p < 0.05 and baseline_spearman_p < 0.05:
                all_significant_model_results['MAE'][mod_name] = model_mae
                all_significant_model_results['PearsonR'][mod_name] = model_pearson if not np.isnan(
                    model_pearson) else 0.0
                all_significant_model_results['PearsonP'][mod_name] = model_pearson_p if not np.isnan(
                    model_pearson_p) else 0.0
                all_significant_model_results['SpearmanR'][mod_name] = model_spearman if not np.isnan(
                    model_spearman) else 0.0
                all_significant_model_results['SpearmanP'][mod_name] = model_spearman_p if not np.isnan(
                    model_spearman_p) else 0.0
                all_significant_baseline_results['MAE'][mod_name] = baseline_mae
                all_significant_baseline_results['PearsonR'][mod_name] = baseline_pearson if not np.isnan(
                    baseline_pearson) else 0.0
                all_significant_baseline_results['PearsonP'][mod_name] = baseline_pearson_p if not np.isnan(
                    baseline_pearson_p) else 0.0
                all_significant_baseline_results['SpearmanR'][mod_name] = baseline_spearman if not np.isnan(
                    baseline_spearman) else 0.0
                all_significant_baseline_results['SpearmanP'][mod_name] = baseline_spearman_p if not np.isnan(
                    baseline_spearman_p) else 0.0
                all_significant_diff_results['MAE'][mod_name] = diff_mae
                all_significant_diff_results['PearsonR'][mod_name] = diff_pearson if not np.isnan(diff_pearson) else 0.0
                all_significant_diff_results['SpearmanR'][mod_name] = diff_spearman if not np.isnan(
                    diff_spearman) else 0.0
                all_significant_diff_results['Count'][mod_name] = len(common_trues_final)

            # I. Log local metrics
            log_prefix = f"CompareWithBaseline"
            log_metrics({
                f"{log_prefix}Model_MAE/{mod_name}": model_mae,
                f"{log_prefix}Baseline_MAE/{mod_name}": baseline_mae,
                f"{log_prefix}Diff_MAE/{mod_name}": diff_mae,
                f"{log_prefix}Model_PearsonR/{mod_name}": model_pearson if not np.isnan(model_pearson) else 0.0,
                f"{log_prefix}Baseline_PearsonR/{mod_name}": baseline_pearson if not np.isnan(
                    baseline_pearson) else 0.0,
                f"{log_prefix}Diff_PearsonR/{mod_name}": diff_pearson if not np.isnan(diff_pearson) else 0.0,
                f"{log_prefix}Model_SpearmanR/{mod_name}": model_spearman if not np.isnan(model_spearman) else 0.0,
                f"{log_prefix}Baseline_SpearmanR/{mod_name}": baseline_spearman if not np.isnan(
                    baseline_spearman) else 0.0,
                f"{log_prefix}Diff_SpearmanR/{mod_name}": diff_spearman if not np.isnan(diff_spearman) else 0.0,
                f"{log_prefix}Intersected_N/{mod_name}": len(common_trues_final)
            })

        # 4. Log Average Differences
        print("\n--- Average Performance Differences (Model - Baseline) on Intersected Data ---")
        for metric, diff_list in all_diffs.items():
            if diff_list:
                avg_diff = np.nanmean(diff_list)
                log_key = f"CompareWithBaselineAVERAGE_Diff/{metric}"
                log_metrics({log_key: avg_diff})
                improvement_text = "Improvement" if metric in ['PearsonR', 'SpearmanR'] else "Reduction (Improvement)"
                print(
                    f"  Average Difference in {metric}: {avg_diff:.4f} ({improvement_text}, over {len(diff_list)} modalities)")

        print("\n--- Average Performance Significant Differences (Model - Baseline) on Intersected Data ---")
        for metric, diff_list in all_significant_diffs.items():
            if diff_list:
                avg_diff = np.nanmean(diff_list)
                log_key = f"CompareWithBaselineAVERAGE_SIG_Diff/{metric}"
                log_metrics({log_key: avg_diff})
                self._update_best_metrics({log_key: avg_diff})
                improvement_text = "Improvement" if metric in ['PearsonR', 'SpearmanR'] else "Reduction (Improvement)"
                print(
                    f"  Average Difference in {metric}: {avg_diff:.4f} ({improvement_text}, over {len(diff_list)} modalities)")

        # 5.a. log how many modalities we have better pearson / spearman / mae
        num_better_pearson = sum(1 for d in all_diffs['PearsonR'] if d > 0)
        num_better_spearman = sum(1 for d in all_diffs['SpearmanR'] if d > 0)
        num_better_mae = sum(1 for d in all_diffs['MAE'] if d < 0)
        num_better_pearson_p = 0  # compare is model p value is lower than baseline p value
        for mod_name in all_model_results['PearsonP']:
            if all_model_results['PearsonP'][mod_name] < all_baseline_results['PearsonP'][mod_name]:
                num_better_pearson_p += 1
        num_better_spearman_p = 0  # compare is model p value is lower than baseline p value
        for mod_name in all_model_results['SpearmanP']:
            if all_model_results['SpearmanP'][mod_name] < all_baseline_results['SpearmanP'][mod_name]:
                num_better_spearman_p += 1

        log_metrics({
            f"CompareWithBaselineNum_Better/Pearson": num_better_pearson,
            f"CompareWithBaselineNum_Better/Spearman": num_better_spearman,
            f"CompareWithBaselineNum_Better/MAE": num_better_mae,

        })

        # -----

        num_better_pearson_significant = sum(1 for d in all_significant_diffs['PearsonR'] if d > 0)
        num_better_spearman_significant = sum(1 for d in all_significant_diffs['SpearmanR'] if d > 0)
        num_better_mae_significant = sum(1 for d in all_significant_diffs['MAE'] if d < 0)
        num_better_pearson_p_significant = 0  # compare is model p value is lower than baseline p value
        for mod_name in all_model_results['PearsonP']:
            if all_model_results['PearsonP'][mod_name] < all_baseline_results['PearsonP'][mod_name]:
                num_better_pearson_p_significant += 1
        num_better_spearman_p_significant = 0  # compare is model p value is lower than baseline p value
        for mod_name in all_model_results['SpearmanP']:
            if all_model_results['SpearmanP'][mod_name] < all_baseline_results['SpearmanP'][mod_name]:
                num_better_spearman_p_significant += 1

        log_metrics({
            f"CompareWithBaselineNum_SIG_Better/Pearson": num_better_pearson_significant,
            f"CompareWithBaselineNum_SIG_Better/Spearman": num_better_spearman_significant,
            f"CompareWithBaselineNum_SIG_Better/MAE": num_better_mae_significant,
        })

        # 5.b. log ratio of modalities we have better pearson / spearman / mae
        total_modalities = len(all_diff_results['PearsonR'])
        if total_modalities > 0:
            ratio_better_pearson = num_better_pearson / total_modalities
            ratio_better_spearman = num_better_spearman / total_modalities
            ratio_better_mae = num_better_mae / total_modalities
            log_metrics({
                f"CompareWithBaselineRatio_Better/Pearson": ratio_better_pearson,
                f"CompareWithBaselineRatio_Better/Spearman": ratio_better_spearman,
                f"CompareWithBaselineRatio_Better/MAE": ratio_better_mae
            })

        total_modalities_sig = len(all_significant_diff_results['PearsonR'])
        if total_modalities_sig > 0:
            ratio_better_pearson = num_better_pearson_significant / total_modalities_sig
            ratio_better_spearman = num_better_spearman_significant / total_modalities_sig
            ratio_better_mae = num_better_mae_significant / total_modalities_sig
            sig_better_dict = {
                f"CompareWithBaselineRatio_SIG_Better/Pearson": ratio_better_pearson,
                f"CompareWithBaselineRatio_SIG_Better/Spearman": ratio_better_spearman,
                f"CompareWithBaselineRatio_SIG_Better/MAE": ratio_better_mae
            }
            log_metrics(sig_better_dict)
            self._update_best_metrics(sig_better_dict)

        # 5.d. log how many modalities we have better pearson / spearman / mae per group
        for group in [
            "_BloodTestsLoader",
            "_questionires",
            "_ItamarSleepLoader",
            "_BodyMeasuresLoader",
            "_ECGTextLoader",
            "_ABILoader",
            "_UltrasoundLoader",
            "_DEXALoader",
            "_RetinaScanLoader",
            "_MicroStats",
            "_NightingaleLoader",
            "sleep_event",
            "GlucoseValue",
            "_locations",
            "medication",
            "medical_condition_code"
        ]:
            num_better_pearson_group = 0
            for mod_name in all_diff_results['PearsonR']:
                if group in mod_name and all_diff_results['PearsonR'][mod_name] > 0:
                    num_better_pearson_group += 1
            log_metrics({
                f"CompareWithBaselineNum_Better_Group_Pearson/{group}": num_better_pearson_group
            })
            num_better_spearman_group = 0
            for mod_name in all_diff_results['SpearmanR']:
                if group in mod_name and all_diff_results['SpearmanR'][mod_name] > 0:
                    num_better_spearman_group += 1
            log_metrics({
                f"CompareWithBaselineNum_Better_Group_Spearman/{group}": num_better_spearman_group
            })
            num_better_mae_group = 0
            for mod_name in all_diff_results['MAE']:
                if group in mod_name and all_diff_results['MAE'][mod_name] < 0:
                    num_better_mae_group += 1
            log_metrics({
                f"CompareWithBaselineNum_Better_Group_MAE_/{group}": num_better_mae_group
            })
        # 5.e.1 print the top 10 worse diff in terms on pearsonr (where p-value is significant for both)
        print("\n--- Top 10 Worst Differences in Pearson Correlation (Model - Baseline) ---")
        pass
        mods_where_both_are_significant = []
        for mod_name in all_diff_results['PearsonR']:
            if (all_model_results['PearsonP'].get(mod_name, 1.0) < 0.05 and
                    all_baseline_results['PearsonP'].get(mod_name, 1.0) < 0.05):
                mods_where_both_are_significant.append(mod_name)

        sorted_mods = sorted(mods_where_both_are_significant, key=lambda x: all_diff_results['PearsonR'][x])
        for i, mod_name in enumerate(sorted_mods[:40]):
            diff_pearson = all_diff_results['PearsonR'][mod_name]
            if diff_pearson > 0:
                continue  # We only want negative differences (model worse than baseline)
            diff_mae = all_diff_results['MAE'][mod_name]
            # print(f"{i}. {mod_name:60}: Model: {all_model_results['PearsonR'][mod_name]:.2f}, "
            #       f"Baseline: {all_baseline_results['PearsonR'][mod_name]:.2f}, "
            #       f"Diff: {diff_pearson:.2f}, Count: {all_diff_results['Count'][mod_name]:3}")
            pass

        # 5.e.2 same as above, but for modalities which model gets corr < 0.1 and baseline gets corr > 0.3
        # sorted from highest diff to lowest diff

        to_keep = []
        for mod_name in sorted_mods:
            if (all_model_results['PearsonR'].get(mod_name, 0.0) < 0.2 and
                    all_baseline_results['PearsonR'].get(mod_name, 0.0) > 0.3):
                to_keep.append(mod_name)

        sorted_mods2 = sorted(to_keep, key=lambda x: all_diff_results['PearsonR'][x], reverse=True)
        print("\n--- Top 10 Worst Catastrophes in Pearson Correlation (Model < 0.1, Baseline > 0.3) ---")
        for mod_name in sorted_mods2[:20]:
            diff_pearson = all_diff_results['PearsonR'][mod_name]
            diff_mae = all_diff_results['MAE'][mod_name]
            # print(f"{mod_name:50}: Model: {all_model_results['PearsonR'][mod_name]:.2f}, "
            #       f"Baseline: {all_baseline_results['PearsonR'][mod_name]:.2f}, "
            #       f"Diff: {diff_pearson:.2f}, Count: {all_diff_results['Count'][mod_name]:3}")
            pass

        print("--- Finished Baseline Comparison ---")

    def _continuous_to_token_id(self, continuous_val, mod_name):
        """
        Converts a continuous real value to its corresponding discrete token ID
        by finding the closest bin midpoint for a given modality.

        Args:
            continuous_val (float): The real value to convert (e.g., 125.5).
            mod_name (str): The name of the modality (e.g., "bt__glucose_BloodTestsLoader").

        Returns:
            int or None: The integer token ID if conversion is successful, otherwise None.
        """
        if mod_name not in self.mod2bininfo:
            print(f"Warning: No bin info for {mod_name}, cannot convert continuous value to token.")
            return None

        # self.mod2bininfo stores absolute token IDs and bin midpoints as NumPy arrays.
        token_indices, bin_midpoints = self.mod2bininfo[mod_name]

        if len(bin_midpoints) == 0:
            return None

        # Find the index of the bin midpoint closest to the continuous value
        diffs = np.abs(bin_midpoints - continuous_val)
        closest_bin_idx = np.argmin(diffs)

        # Get the corresponding absolute token ID from the token_indices array.
        token_id = token_indices[closest_bin_idx]

        mod_num = self.modality_name_to_number.get(mod_name)

        # assert the value is still in the range of that modality
        min_mod, max_mod = self.range_per_modality_num[mod_num]
        # if token_id < min_mod or token_id > max_mod:
        #     raise ValueError("Token ID out of bounds for modality: "
        #                         f"{mod_name} (ID: {token_id}, Range: {min_mod}-{max_mod})")

        # if we are over by 1 in the range (or under by 1), clip but give a warning print,
        # if we are over by more than 1, raise an error
        if token_id < min_mod or token_id > max_mod:
            if token_id < min_mod - 1 or token_id > max_mod + 1:
                raise ValueError("Token ID out of bounds for modality: "
                                 f"{mod_name} (ID: {token_id}, Range: {min_mod}-{max_mod})")
            else:
                # print(f"Warning: Token ID {token_id} for modality '{mod_name}' is out of bounds "
                #       f"({min_mod}-{max_mod}). Clipping to valid range.\n continuous value is {continuous_val}, "
                #       f"while range of continuous values is {min(self.mod2bininfo[mod_name][0])} - {max(self.mod2bininfo[mod_name][0])}"
                #       f" and the bin you will be clipped to in with range {self.mod2bininfo[mod_name][1][closest_bin_idx]} "
                #       )
                token_id = np.clip(token_id, min_mod, max_mod)

        return int(token_id)

    def _real_value_to_token(self, modality_name: str, real_value: float) -> Optional[int]:
        """
        Converts a real-valued measurement into the ID of the closest discrete token
        for a given continuous modality.

        Args:
            modality_name (str): The name of the continuous modality.
            real_value (float): The continuous value to convert (e.g., 5.0 for HbA1c).

        Returns:
            Optional[int]: The integer ID of the corresponding token, or None if the
                           modality has no binning information.
        """
        return self._continuous_to_token_id(real_value, modality_name)

    def _get_earliest_measurement_after_year(self, i_subject, mod_num, reference_year):
        """
        Gets the full measurement (value and time features) for a modality that occurred
        in the earliest possible year after a reference year.

        Returns:
            A dictionary {'value': float, 'time': tensor} or None if not found.
        """
        mods_row, cont_row, _, time_row = self._get_subject_data_tensors_cpu(i_subject)
        if mods_row is None:
            return None

        # Unpad the sequences on CPU
        non_pad_mask = (mods_row != self.mask_modality_val)
        if not non_pad_mask.any(): return None
        s_mod_v, s_cont_v, s_time_v = mods_row[non_pad_mask], cont_row[non_pad_mask], time_row[non_pad_mask]

        valid_mask = (s_mod_v == mod_num) & (s_time_v[:, self.year_idx] > reference_year)
        candidate_indices = valid_mask.nonzero(as_tuple=True)[0]

        if not len(candidate_indices):
            return None

        candidate_years = s_time_v[candidate_indices, self.year_idx]
        min_future_year = candidate_years.min().item()

        # Filter to only the earliest year found
        in_min_year_mask = (candidate_years == min_future_year)
        indices_in_min_year = candidate_indices[in_min_year_mask]

        # Take the first occurrence within that earliest year
        chosen_idx = indices_in_min_year.min().item()

        return {
            'value': s_cont_v[chosen_idx].item(),
            'time': s_time_v[chosen_idx]  # The full time feature tensor
        }

    def _prepare_second_visit_query(
            self,
            tokens,
            continuous_tokens,
            modalities,
            time_expanded,
            *,
            target_mod_id,
            dummy_target_token_id,
    ) -> Optional[Dict[str, Any]]:
        """Build the two-position query for a target's first two distinct visit years."""
        non_pad_mask = (modalities != self.mask_modality_val)
        if not non_pad_mask.any():
            return None

        tokens_valid, continuous_valid, modalities_valid, time_valid = (
            tokens[non_pad_mask], continuous_tokens[non_pad_mask],
            modalities[non_pad_mask], time_expanded[non_pad_mask]
        )

        visit_marker_indices = (modalities_valid == self.visit_marking).nonzero(as_tuple=True)[0]
        if len(visit_marker_indices) < 2:
            return None

        year_idx = self.time_dim_order.index('year')
        visit_years = torch.unique(time_valid[visit_marker_indices, year_idx])
        if len(visit_years) < 2:
            return None

        sorted_visit_years = torch.sort(visit_years)[0]
        year_v1 = float(sorted_visit_years[0].item())
        year_v2 = float(sorted_visit_years[1].item())

        target_indices_v1 = (
                (modalities_valid == target_mod_id) & (time_valid[:, year_idx] == year_v1)
        ).nonzero(as_tuple=True)[0]
        if len(target_indices_v1) == 0:
            return None

        baseline_idx = target_indices_v1[0].item()
        context_token = tokens_valid[baseline_idx]
        context_continuous = continuous_valid[baseline_idx]
        context_modality = modalities_valid[baseline_idx]
        context_time = time_valid[baseline_idx]

        target_indices_v2 = (
                (modalities_valid == target_mod_id) & (time_valid[:, year_idx] == year_v2)
        ).nonzero(as_tuple=True)[0]
        if len(target_indices_v2) == 0:
            return None

        future_idx = target_indices_v2[0].item()
        true_future_value = continuous_valid[future_idx].item()
        future_time = time_valid[future_idx]

        device = self.device
        context_token_tensor = torch.tensor([context_token.item()], dtype=torch.long, device=device)
        context_continuous_tensor = torch.tensor(
            [context_continuous.item()], dtype=torch.float32, device=device
        )
        context_modality_tensor = torch.tensor(
            [context_modality.item()], dtype=torch.long, device=device
        )
        context_time_tensor = context_time.unsqueeze(0).to(device)

        dummy_target_token_tensor = torch.tensor(
            [dummy_target_token_id], dtype=torch.long, device=device
        )
        target_modality_tensor = torch.tensor([target_mod_id], dtype=torch.long, device=device)
        future_time_tensor = future_time.unsqueeze(0).to(device)

        return {
            'tokens': torch.cat([context_token_tensor, dummy_target_token_tensor]),
            'continuous_tokens': torch.cat([
                context_continuous_tensor,
                torch.tensor([true_future_value], dtype=torch.float32, device=device),
            ]),
            'modalities': torch.cat([context_modality_tensor, target_modality_tensor]),
            'time_expanded': torch.cat([context_time_tensor, future_time_tensor], dim=0),
            'true_future_value': true_future_value,
        }

    @torch.no_grad()
    def predict_modality_2nd_visit_from_1st(self,
                                            target_modality_name: str,
                                            mode: str = "Test"):
        """
        Predicts a target modality at a second visit using its value from the first visit as context.
        Context is restricted to only the single baseline measurement of the target modality.
        Prediction uses a synthetic query token.

        Args:
            target_modality_name (str): The name of the modality to predict (e.g., "waist_BodyMeasuresLoader").
            mode (str): "Test" or "Train" to select the appropriate dataloader.
        """

        time_now = time.time()
        print(
            f"\n--- Predicting {target_modality_name} at 2nd Visit from 1st Visit (Restricted Context, Mode: {mode}) ---")
        self.model.eval()
        device = self.device

        # 1. Get Modality Info
        if target_modality_name not in self.modality_name_to_number:
            print(f"Error: Modality '{target_modality_name}' not found in modality_name_to_number.")
            self.model.train()
            return {}
        target_mod_id = self.modality_name_to_number[target_modality_name]

        if target_modality_name not in self.mod2bininfo:
            print(f"Error: Bin info for '{target_modality_name}' not found. Cannot convert predictions to real values.")
            self.model.train()
            return {}
        target_token_indices_np, target_bin_midpoints_np = self.mod2bininfo[target_modality_name]

        # Determine dummy token ID (e.g., first token in its range)
        dummy_target_token_id_val = -1
        if target_modality_name in self.cum_base_value_per_modality:
            dummy_target_token_id_val = self.cum_base_value_per_modality[target_modality_name]
            # If vals_per_modality has the relative indices, add the smallest one:
            if target_modality_name in self.vals_per_modality and self.vals_per_modality[target_modality_name]:
                # Ensure vals_per_modality[target_modality_name] is not empty
                # and contains integers that are relative offsets.
                relative_indices = [int(v) for v in self.vals_per_modality[target_modality_name]]
                if relative_indices:
                    dummy_target_token_id_val += min(relative_indices)  # Absolute token ID
                else:  # if vals_per_modality is empty, just use the base
                    pass  # dummy_target_token_id_val is already cum_base
            # else: just use cum_base as the first token if vals_per_modality not helpful
        elif target_mod_id in self.range_per_modality_num:  # Assuming range_per_modality_num is keyed by int ID
            dummy_target_token_id_val = self.range_per_modality_num[target_mod_id][0]

        if dummy_target_token_id_val == -1:
            print(
                f"Critical Warning: Could not determine a dummy token ID for {target_modality_name}. Attempting fallback.")
            # Fallback: if it's in vals_per_modality, try to use the smallest token ID (absolute)
            if target_modality_name in self.vals_per_modality and self.vals_per_modality[target_modality_name]:
                abs_token_ids = [self.cum_base_value_per_modality.get(target_modality_name, 0) + int(v) for v in
                                 self.vals_per_modality[target_modality_name]]
                if abs_token_ids:
                    dummy_target_token_id_val = min(abs_token_ids)
                    print(
                        f"Fallback dummy token ID for {target_modality_name} set to {dummy_target_token_id_val} (from vals_per_modality).")
                else:
                    dummy_target_token_id_val = 0  # Last resort
                    print(f"Fallback for {target_modality_name} failed (empty vals_per_modality). Defaulting to 0.")
            else:
                dummy_target_token_id_val = 0  # Last resort
                print(f"Fallback for {target_modality_name} failed. Defaulting to 0.")

        visit_marking_id = self.visit_marking
        year_idx = self.time_dim_order.index('year')

        # Storage for results
        predictions_and_true_values = []  # List of (pred_float, true_float)

        # Determine loader
        if mode == "Test":
            loader_to_use = self.test_dataloader_with_morethan1_visit
            print(
                f"Using test_dataloader_with_morethan1_visit with {len(loader_to_use.dataset)} samples for {target_modality_name} prediction.")
        elif mode == "Train":
            loader_to_use = self.train_dataloader_with_morethan1_visit
            print(
                f"Using train_dataloader_with_morethan1_visit with {len(loader_to_use.dataset)} samples for {target_modality_name} prediction.")
        else:
            print(f"Warning: Mode {mode} not recognized for loader selection. Defaulting to test_dataloader (full).")
            loader_to_use = self.test_dataloader  # Fallback

        # 2. Iterate through data
        for batch_idx, batch_data_tuple in enumerate(
                loader_to_use):
            if len(batch_data_tuple) != 5: continue
            tokens_b, conts_b, mods_b, time_b, pids_b = batch_data_tuple

            for i_sample in range(tokens_b.shape[0]):
                s_tok, s_cont, s_mod, s_time, s_pid = (
                    tokens_b[i_sample].cpu(), conts_b[i_sample].cpu(),
                    mods_b[i_sample].cpu(), time_b[i_sample].cpu().long(),
                    pids_b[i_sample].item()
                )

                prepared_query = self._prepare_second_visit_query(
                    s_tok,
                    s_cont,
                    s_mod,
                    s_time,
                    target_mod_id=target_mod_id,
                    dummy_target_token_id=dummy_target_token_id_val,
                )
                if prepared_query is None:
                    continue

                query_tokens = prepared_query['tokens']
                query_conts = prepared_query['continuous_tokens']
                query_mods = prepared_query['modalities']
                query_time = prepared_query['time_expanded']
                true_future_value = prepared_query['true_future_value']

                if query_tokens.shape[0] != 2: continue

                # 4. Model Inference
                model_input_tokens = query_tokens[:-1].unsqueeze(0)  # Input is just the first token
                model_input_conts = query_conts[:-1].unsqueeze(0)  # Input is just the first token's cont
                model_input_mods = query_mods.unsqueeze(0)  # Full query mods (len 2)
                model_input_time = query_time.unsqueeze(0)  # Full query time (len 2)

                max_model_len = self.config.max_seq_length
                # For a 2-token query, model_input_tokens is [1,1]. This should not exceed max_model_len
                # unless max_model_len is extremely small (e.g., 0 or 1).
                if model_input_tokens.shape[1] >= max_model_len:
                    print(
                        f"Warning: Query at batch {batch_idx}, sample {i_sample} "
                        f"(input_len {model_input_tokens.shape[1]}) is too long for "
                        f"max_seq_len {max_model_len}. Skipping."
                    )
                    continue
                if model_input_conts.shape[1] >= max_model_len:
                    print(
                        f"Warning: Query continuous values at batch {batch_idx}, sample {i_sample} "
                        f"(input_len {model_input_conts.shape[1]}) are too long for "
                        f"max_seq_len {max_model_len}. Skipping."
                    )
                    continue

                fp_dtype = self.autocast_dtype
                with torch.autocast(device_type="cuda", dtype=fp_dtype):
                    logits = self.model(model_input_tokens, model_input_conts, model_input_mods, model_input_time,
                                        eval_=True)

                logit_index = int(self.config.use_dedicated_sink_token)
                logits_for_future_token = logits[0, logit_index, :]

                # 5. Convert logits to real value
                probs_bins_for_target = self._stable_softmax_for_bins(logits_for_future_token, target_token_indices_np)

                predicted_future_value = float('nan')
                if probs_bins_for_target.numel() > 0 and len(probs_bins_for_target) == len(target_bin_midpoints_np):
                    target_bin_midpoints_tensor = torch.from_numpy(target_bin_midpoints_np).to(
                        device=probs_bins_for_target.device, dtype=probs_bins_for_target.dtype)
                    predicted_future_value = (probs_bins_for_target * target_bin_midpoints_tensor).sum().item()

                if not np.isnan(predicted_future_value) and not np.isnan(true_future_value):
                    predictions_and_true_values.append((predicted_future_value, true_future_value))

        # 6. DDP Synchronization
        if self.fabric.world_size > 1:
            gathered_preds_trues_list = [None] * self.fabric.world_size
            torch.distributed.all_gather_object(gathered_preds_trues_list, predictions_and_true_values)
            if self.fabric.global_rank == 0:
                merged_list = []
                for rank_list in gathered_preds_trues_list:
                    merged_list.extend(rank_list)
                predictions_and_true_values = merged_list
            else:
                predictions_and_true_values = []  # Non-rank 0 clear their local lists

        # 7. Calculate and Log Metrics (Rank 0 only)
        final_metrics = {}
        if self.fabric.global_rank == 0:
            if not predictions_and_true_values:
                print(f"No valid prediction pairs for {target_modality_name} in {mode} mode.")
            else:
                preds_np = np.array([p[0] for p in predictions_and_true_values])
                trues_np = np.array([p[1] for p in predictions_and_true_values])

                valid_mask = ~np.isnan(preds_np) & ~np.isnan(trues_np)
                preds_np_v = preds_np[valid_mask]
                trues_np_v = trues_np[valid_mask]

                if len(preds_np_v) < 2:
                    print(
                        f"Not enough valid data points ({len(preds_np_v)}) for {target_modality_name} ({mode}) to calculate full stats.")
                    if len(preds_np_v) == 1:
                        mae = np.abs(preds_np_v[0] - trues_np_v[0]).item()  # Ensure scalar
                        final_metrics['MAE'] = mae
                        log_metrics({f"PredictFuture1Mod_{mode}/{target_modality_name} MAE": mae})
                    final_metrics['Count'] = len(preds_np_v)
                    log_metrics({f"PredictFuture1Mod_{mode}/{target_modality_name} Count": len(preds_np_v)})
                else:
                    mae = np.mean(np.abs(preds_np_v - trues_np_v))
                    mse = np.mean((preds_np_v - trues_np_v) ** 2)
                    pear_r, pear_p = pearsonr(preds_np_v, trues_np_v)
                    spear_r, spear_p = spearmanr(preds_np_v, trues_np_v)

                    print(f"Results for {target_modality_name} (2nd Visit from 1st, Mode: {mode}):")
                    print(f"  N={len(preds_np_v)}, MAE={mae:.3f}, MSE={mse:.3f}")
                    print(f"  PearsonR={pear_r:.3f} (p={pear_p:.2e}), SpearmanR={spear_r:.3f} (p={spear_p:.2e})")

                    metric_prefix = f"PredictFuture1Mod_{mode}/{target_modality_name}"
                    log_metrics({
                        f"{metric_prefix} MAE": mae, f"{metric_prefix}/MSE": mse,
                        f"{metric_prefix} PearsonR": pear_r if not np.isnan(pear_r) else 0.0,
                        f"{metric_prefix} SpearmanR": spear_r if not np.isnan(spear_r) else 0.0,
                        f"{metric_prefix} Count": len(preds_np_v)
                    })
                    final_metrics = {'MAE': mae, 'MSE': mse, 'PearsonR': pear_r, 'SpearmanR': spear_r,
                                     'Count': len(preds_np_v)}

                    # Optional diagnostic plotting can be added here.
                    #     try:
                    #         plt.figure(figsize=(6, 6))
                    #         plt.scatter(preds_np_v, trues_np_v, alpha=0.5)
                    #         min_diag_val = min(preds_np_v.min(), trues_np_v.min()) if len(preds_np_v) > 0 else 0
                    #         max_diag_val = max(preds_np_v.max(), trues_np_v.max()) if len(preds_np_v) > 0 else 1
                    #         if min_diag_val == max_diag_val: max_diag_val = min_diag_val + 1
                    #         plt.plot([min_diag_val, max_diag_val], [min_diag_val, max_diag_val], 'r--')
                    #         plt.title(f"{target_modality_name} ({mode}, 2nd from 1st)\nR={pear_r:.2f}, MAE={mae:.2f}")
                    #         plt.xlabel("Predicted (2nd Visit)")
                    #         plt.ylabel("True (2nd Visit)")
                    #         plt.grid(True)
                    #                 plt)})
                    #         plt.close()
                    #     except Exception as plot_e:
                    #         print(f"Plotting failed for {target_modality_name} ({mode}): {plot_e}")
                    #         plt.close()

        self.model.train()
        self.fabric.barrier()  # Ensure all processes complete before returning results from rank 0

        time_taken_in_min = (time.time() - time_now) / 60.0
        log_metrics({f"PredictFuture1Mod_{mode}/{target_modality_name} Time Taken (min)": time_taken_in_min})

        print(f"--- Finished Predicting {target_modality_name} at 2nd Visit ({mode}) ---")
        return final_metrics  # final_metrics will be empty for non-rank-0 processes in DDP
