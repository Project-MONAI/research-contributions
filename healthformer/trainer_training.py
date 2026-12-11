# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optimization, loss computation, metrics, and training-loop behavior.

The learning-rate schedule is adapted from nanoGPT. NVIDIA modified this file for
HealthFormer training. See
``THIRD_PARTY_NOTICES.md`` and ``third_party/nanogpt/README.md``.
"""

from runtime import log_metrics

import collections
from contextlib import nullcontext
import datetime
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import psutil
import torch
from scipy.stats import pearsonr, spearmanr

from runtime import original_print, print_rank_zero as print


@dataclass
class _TrainingMetricState:
    """Bookkeeping kept outside the distributed forward/backward control flow."""

    per_modality_loss: Dict[str, float] = field(default_factory=dict)
    accuracy: Dict[str, Tuple[float, int]] = field(default_factory=dict)
    named_losses: Dict[str, float] = field(default_factory=dict)
    mse: Dict[str, Tuple[float, int]] = field(
        default_factory=lambda: defaultdict(lambda: (0.0, 0))
    )
    mae: Dict[str, Tuple[float, int]] = field(
        default_factory=lambda: defaultdict(lambda: (0.0, 0))
    )
    correlations: Dict[str, Tuple[List[torch.Tensor], List[torch.Tensor]]] = field(
        default_factory=lambda: defaultdict(lambda: ([], []))
    )

    def discard_window_metrics(self):
        self.per_modality_loss.clear()
        self.accuracy.clear()
        self.named_losses.clear()


class TrainerTrainingMixin:
    @staticmethod
    def _right_pad_sequence_batch(batch, target_length, modality_padding_value):
        """Right-pad an aligned batch without changing any real events."""
        tokens, continuous, modalities, time_expanded = batch
        padding = target_length - tokens.shape[1]
        if padding <= 0:
            return batch
        return (
            torch.nn.functional.pad(tokens, (0, padding)),
            torch.nn.functional.pad(continuous, (0, padding)),
            torch.nn.functional.pad(
                modalities, (0, padding), value=modality_padding_value
            ),
            torch.nn.functional.pad(time_expanded, (0, 0, 0, padding)),
        )

    def get_lr(self, it):
        # 1) linear warmup for warmup_iters steps
        if it < self.warmup_steps:
            return self.max_lr * it / self.warmup_steps
        # A run whose last update is also its warmup endpoint has no cosine span.
        if self.max_steps == self.warmup_steps:
            return self.max_lr if it <= self.max_steps else self.min_lr
        # 2) if it > lr_decay_iters, return min learning rate
        if it > self.max_steps:
            return self.min_lr
        # 3) in between, use cosine decay down to min learning rate
        decay_ratio = (it - self.warmup_steps) / (self.max_steps - self.warmup_steps)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff starts at 1 and goes to 0
        return self.min_lr + coeff * (self.max_lr - self.min_lr)

    def _normalize_accumulated_gradients(self, accumulated_microbatches: int):
        """Convert accumulated gradient sums to a mean before clipping."""
        accumulated_microbatches = self._validate_accumulate_grad_batches(accumulated_microbatches)
        if accumulated_microbatches == 1:
            return
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(accumulated_microbatches)

    def _reset_pending_window_state(self, metric_state=None):
        """Reset only the state owned by the current accumulation window."""
        self.pending_microbatches = 0
        self.pending_window_loss = 0.0
        if metric_state is not None:
            metric_state.discard_window_metrics()

    @staticmethod
    def _accumulate_training_metrics(
            metric_state,
            per_modality_loss,
            accuracy,
            named_losses,
            mse_by_modality,
            mae_by_modality,
            correlation_batches,
    ):
        """Add one accepted standard-loss result to the existing metric totals."""
        for modality_name, modality_loss in per_modality_loss.items():
            if modality_name not in metric_state.per_modality_loss \
                    or metric_state.per_modality_loss[modality_name] == -1:
                metric_state.per_modality_loss[modality_name] = 0.0
            metric_state.per_modality_loss[modality_name] += modality_loss.item()

        for modality_name, modality_accuracy in accuracy.items():
            if modality_name not in metric_state.accuracy \
                    or metric_state.accuracy[modality_name][0] == -1:
                metric_state.accuracy[modality_name] = (0.0, 0)
            old_correct, old_count = metric_state.accuracy[modality_name]
            metric_state.accuracy[modality_name] = (
                old_correct + modality_accuracy[0],
                old_count + modality_accuracy[1],
            )

        for loss_name, loss_value in named_losses.items():
            if loss_name not in metric_state.named_losses \
                    or metric_state.named_losses[loss_name] == -1:
                metric_state.named_losses[loss_name] = 0.0
            metric_state.named_losses[loss_name] += loss_value.item()

        for modality_name, (squared_error_sum, count) in mse_by_modality.items():
            old_sum, old_count = metric_state.mse[modality_name]
            metric_state.mse[modality_name] = (
                old_sum + float(squared_error_sum.item()),
                old_count + int(count),
            )
        for modality_name, (absolute_error_sum, count) in mae_by_modality.items():
            old_sum, old_count = metric_state.mae[modality_name]
            metric_state.mae[modality_name] = (
                old_sum + float(absolute_error_sum.item()),
                old_count + int(count),
            )

        for modality_name, (prediction_batches, target_batches) in correlation_batches.items():
            metric_state.correlations[modality_name][0].extend(prediction_batches)
            metric_state.correlations[modality_name][1].extend(target_batches)

    def _log_completed_training_window(self, metric_state, loader_len, window_size, mean_weighted_loss):
        """Log one completed optimizer window without obscuring its training flow."""
        if self.training_step % 10 == 0:
            print(
                f"Epoch: {self.epoch:2d}   step: {self.it:6d} : Batch {self.training_step:6} / {loader_len}"
                f"     Training loss: {mean_weighted_loss: 6}"
                f"    Time: {datetime.datetime.now().strftime('%H:%M:%S')}"
                f"    Since start (mins): {((time.time() - self.start_time) / 60):.1f}",
                flush=True,
            )

        try:
            log_metrics({
                "Training Loss/": mean_weighted_loss,
                "Training Accumulation/Window Size": window_size,
                "Time since start (mins)/": ((time.time() - self.start_time) / 60),
            })
        except Exception:
            pass

        for modality_name, modality_loss in metric_state.per_modality_loss.items():
            if modality_loss > 0:
                try:
                    log_metrics({f"Training Loss per Modality/{modality_name}": modality_loss})
                except Exception:
                    pass
                metric_state.per_modality_loss[modality_name] = -1

        for modality_name, modality_accuracy in metric_state.accuracy.items():
            if modality_accuracy[1] == 0 or modality_name not in self.vals_per_modality \
                    or modality_accuracy[0] == -1:
                continue
            if self.it % self.config.log_metric_every_k == 0:
                try:
                    log_metrics({
                        f"Training Accuracy per Modality/{modality_name}":
                            modality_accuracy[0] / modality_accuracy[1]
                    })
                except Exception:
                    pass
            metric_state.accuracy[modality_name] = (-1, -1)

        for loss_name, loss_value in metric_state.named_losses.items():
            if loss_value > 0:
                if self.it % self.config.log_metric_every_k == 0:
                    try:
                        log_metrics({f"Training Losses/{loss_name}": loss_value})
                    except Exception:
                        pass
                metric_state.named_losses[loss_name] = -1

        for modality_name, (squared_error_sum, count) in metric_state.mse.items():
            if count > 0 and self.it % self.config.log_metric_every_k == 0:
                try:
                    log_metrics({f"Train_MSE/{modality_name}": squared_error_sum / count})
                except Exception:
                    pass
        for modality_name, (absolute_error_sum, count) in metric_state.mae.items():
            if count > 0 and self.it % self.config.log_metric_every_k == 0:
                try:
                    log_metrics({f"Train_MAE/{modality_name}": absolute_error_sum / count})
                except Exception:
                    pass

        k_agg = int(self.config.correlation_log_interval)
        if (self.it + 1) % k_agg == 0:
            for modality_name, (prediction_batches, target_batches) in metric_state.correlations.items():
                if len(prediction_batches) < 2:
                    continue
                predictions = torch.cat(prediction_batches).detach().cpu().float().numpy()
                targets = torch.cat(target_batches).detach().cpu().float().numpy()
                if len(predictions) > 1:
                    pearson, pearson_p = pearsonr(predictions, targets)
                    spearman, spearman_p = spearmanr(predictions, targets)
                    mae = np.mean(np.abs(predictions - targets))
                    mse = np.mean((predictions - targets) ** 2)
                    mean_error = np.mean(predictions - targets)
                    try:
                        log_metrics({
                            f"Train Pearson Corr/{modality_name}": pearson,
                            f"Train Spearman Corr/{modality_name}": spearman,
                            f"Train Pearson P/{modality_name}": pearson_p,
                            f"Train Spearman P/{modality_name}": spearman_p,
                            f"experimental Train MAE/{modality_name}": mae,
                            f"experimental Train MSE/{modality_name}": mse,
                            f"experimental Train ME/{modality_name}": mean_error,
                            f"experimental Train count/{modality_name}": len(predictions),
                        })
                    except Exception:
                        pass
            metric_state.correlations = defaultdict(lambda: ([], []))

    def step_optimizer(self, epoch, i, accumulated_microbatches=1):

        # original_print(
        #     f"\t\t\t\t\n\n{self.fabric.global_rank} - {'_step_optimizer_' * 4}{'_STEP_OPTIMIZER_' * 4}: epoch {epoch}, "
        #     f"i {i}, it {self.it}\n\n\n")

        self._normalize_accumulated_gradients(accumulated_microbatches)
        self.it = self.it + 1

        norm = self.fabric.clip_gradients(self.model, self.optimizer, max_norm=self.config.max_grad_norm, norm_type=2)
        if self.it % self.config.log_metric_every_k == 0:
            log_metrics({"misc/Gradient Norm ": norm.item()})
            transformer_encoder = getattr(self.model, "transformer_encoder", None)
            embed_skip_scale = getattr(transformer_encoder, "embed_skip_scale", None)
            if embed_skip_scale is not None:
                scale_values = embed_skip_scale.detach().cpu().tolist()
                log_metrics({
                    f"embed_skip_scale/layer_{layer_index}": scale_value
                    for layer_index, scale_value in enumerate(scale_values)
                })

        # print(f"i post div: {i}")
        # it = epoch * len(self.train_dataloader) + i
        if self.it % self.config.log_metric_every_k == 0:
            log_metrics({"misc/Iteration": self.it})
        # print(f"min_lr: {self.min_lr}, max_lr: {self.max_lr}")
        # print(f"Learning rate: {self.get_lr(it)}")
        # print(f"iteration: {it}: epoch: {epoch}, len(self.train_dataloader): {len(self.train_dataloader)}, i: {i}")
        lr = self.get_lr(self.it)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        try:
            if self.it % self.config.log_metric_every_k == 0:
                log_metrics({"misc/Learning rate": lr})
                # log also some statistics from the optimizr (assume its adamw)
                log_metrics({"params/Beta1": self.optimizer.param_groups[0]['betas'][0]})
                log_metrics({"params/Beta2": self.optimizer.param_groups[0]['betas'][1]})
                log_metrics({"params/Epsilon": self.optimizer.param_groups[0]['eps']})
                log_metrics({"params/Weight decay": self.optimizer.param_groups[0]['weight_decay']})

                # some of the calculated statistics that are storedin the optimizer
                log_metrics({"params/Step0": self.optimizer.state_dict()['state'][0]['step'].item()})
                log_metrics({"params/Step1": self.optimizer.state_dict()['state'][1]['step'].item()})
                log_metrics({"params/exp_avg0": self.optimizer.state_dict()['state'][0]['exp_avg'][0, 0].item()})
        except:
            pass
            # print(
            #         "Warning: Failed to log optimizer parameters to local metrics. This might be due to optimizer state not being fully initialized yet.")

        # log amount of dead neurons, using model.target_layer.weight.data.var(1)
        # try:
        #     dead_neurons = (self.model.target_layer.weight.data.var(1) < 1e-6).sum().item()
        #     log_metrics({"misc/Dead Neurons": dead_neurons})
        # except:
        #     # calculate a different way
        #     dead_neurons = 0
        #     for param in self.model.parameters():
        #         dead_neurons += torch.sum(param.data.abs() == 0 ).item()
        #     log_metrics({"misc/Dead Neurons 2": dead_neurons})

        # log other optimizer params
        for param_group in self.optimizer.param_groups:
            for key, value in param_group.items():
                pass

    def compute_standard_loss(
            self,
            tokens_batch_input: torch.Tensor,
            continuous_batch: torch.Tensor,
            targets_batch: torch.Tensor,
            modalities_batch_full: torch.Tensor,
            time_expanded_batch_full: torch.Tensor,
            dtype: torch.dtype,
    ):
        """
        Standard next-token prediction forward and loss.

        Returns:
            loss (torch.Tensor): scalar tensor
            per_modality_loss (Dict[str, torch.Tensor])
            acc (Dict[str, Tuple[float, int]])
            other_losses (Dict[str, torch.Tensor])
            mse_dict (Dict[str, Tuple[torch.Tensor, int]])
            mae_dict (Dict[str, Tuple[torch.Tensor, int]])
            corr_collector (DefaultDict[str, Tuple[List[torch.Tensor], List[torch.Tensor]]])
        """
        # Autocast on CUDA only
        use_cuda = tokens_batch_input.is_cuda
        autocast_ctx = torch.autocast(device_type="cuda", dtype=dtype) if use_cuda else nullcontext()

        mask = None  # Default is None, which implies standard causal attention inside the model
        max_aug_chance = self.config.max_attention_masking_by_correlation_chance

        # --- Stochastic Correlation-based Attention Masking ---
        if self.modality_correlation_mask is not None and torch.rand(1).item() < min(
                self.config.attention_masking_by_correlation_inc_epoch_chance * self.epoch,
                max_aug_chance):
            print("masking HNM")
            mask = self.get_hard_corr_mask(mask, modalities_batch_full, tokens_batch_input)

        # --- Augmentation 2: Temporal Masking (Recent Context Dropout) ---
        if torch.rand(1).item() <  self.config.temporal_masking_chance:
            mask = self.get_hard_temporal_mask(mask, tokens_batch_input)
        # --- End of Augmentation Logic ---

        with autocast_ctx:
            # Forward
            continuous_model_input = (
                continuous_batch[:, :-1]
                if self.config.use_dedicated_sink_token
                else continuous_batch
            )
            logits_standard = self.model(
                tokens_batch_input,  # [:, :-1] already done outside
                continuous_model_input,
                modalities_batch_full,  # full sequence (model aligns internally)
                time_expanded_batch_full,  # full time features
                mask=mask,
                rank=self.fabric.global_rank,
                it=self.training_step
            )

            # Loss & metrics
            standard_loss_val, standard_per_modality_loss, standard_acc, \
                standard_other_losses, standard_mse, standard_mae, standard_corr = \
                self.model.calculate_loss(
                    logits_standard,
                    continuous_batch,  # aligned with targets
                    targets_batch,  # [:, 1:]
                    modalities_batch_full,  # full
                    self.it,
                    mode='Tr_NTP'
                )

        return (
            standard_loss_val,
            standard_per_modality_loss,
            standard_acc,
            standard_other_losses,
            standard_mse,
            standard_mae,
            standard_corr,
        )

    def get_hard_temporal_mask(self, mask, tokens_batch_input):
        print("masking Markov")
        if self.fabric.global_rank == 0 and self.training_step <= 10:
            print("Applying Stochastic Temporal Masking (Markov Dropout)")
        B, T_in = tokens_batch_input.shape
        device = tokens_batch_input.device
        # 1. Determine which individual prediction steps to apply the augmentation to.
        # `subset_frac` now defines the probability for any given (batch_idx, t_query) pair.
        subset_frac = self.config.temporal_masking_subset_fraction
        # Create a random boolean mask of shape [B, T_in] where True indicates a position to apply the augmentation.
        augmentation_mask = torch.rand(B, T_in, device=device) < subset_frac
        # 2. Sample a different `k` for every single position in the batch.
        k_mean = self.config.temporal_masking_k_mean
        k_std = self.config.temporal_masking_k_std
        # Generate a random `k` for each position in the [B, T_in] grid.
        # `torch.randn` creates values from a standard normal distribution (mean=0, std=1).
        # We scale and shift it to our desired mean and std.
        k_values = k_mean + torch.randn(B, T_in, device=device) * k_std
        # Ensure k is a positive integer: take absolute value, round, and clamp at a minimum of 1.
        k_values = torch.round(torch.abs(k_values)).long().clamp(min=1)
        # 3. Create the temporal mask in a fully vectorized way.
        # This avoids all Python loops and is significantly faster.
        # `t_query_indices`: A grid of shape [B, T_in] where each value is the column index `t`.
        t_query_indices = torch.arange(T_in, device=device).expand(B, -1)
        # `t_key_indices`: A grid of shape [B, T_in, T_in] where each value is the column index `j`.
        t_key_indices = torch.arange(T_in, device=device).expand(B, T_in, -1)
        # Calculate the start and end of the masking window for every query `t`.
        # Shape of both: [B, T_in]
        end_mask_indices = t_query_indices - 1
        start_mask_indices = (end_mask_indices - k_values).clamp(min=0)
        # Use broadcasting to create the final mask.
        # `temporal_mask` will be True if a key `j` is outside the masking window [start, end)
        # for a given query `t`.
        # The unsqueeze operations align the tensors for broadcasting.
        # `t_key_indices`               [B, T_in, T_in]
        # `start_mask_indices.unsqueeze(2)` [B, T_in,  1]
        # `end_mask_indices.unsqueeze(2)`   [B, T_in,  1]
        temporal_mask = (t_key_indices < start_mask_indices.unsqueeze(2)) | \
                        (t_key_indices >= end_mask_indices.unsqueeze(2))
        # Now, apply this masking logic only to the prediction steps selected by `augmentation_mask`.
        # Where `augmentation_mask` is False, we want to allow all attention (i.e., mask should be True).
        # `final_temporal_mask` is a blend of the calculated temporal_mask and an all-True mask.
        final_temporal_mask = torch.where(augmentation_mask.unsqueeze(2),  # Shape [B, T_in, 1]
                                          temporal_mask,
                                          torch.ones_like(temporal_mask))
        # 4. Combine with any existing mask (like the correlation mask)
        if mask is None:
            # If no correlation mask was made, create a causal one to combine with.
            causal_mask = torch.tril(torch.ones(T_in, T_in, dtype=torch.bool, device=device))
            mask = (causal_mask & final_temporal_mask).unsqueeze(1)
        else:
            # If correlation mask exists, AND it with the temporal one.
            # `mask` is [B, 1, T_in, T_in], `final_temporal_mask` is [B, T_in, T_in]
            mask = mask & final_temporal_mask.unsqueeze(1)
        return mask

    def get_hard_corr_mask(self, mask, modalities_batch_full, tokens_batch_input):
        B, T_in = tokens_batch_input.shape
        device = tokens_batch_input.device
        # --- START: New Random Sampling Logic ---
        # k2 is
        k2 = self.config.max_corr_to_select_num
        # Create a temporary, randomized copy of the mask table for this batch
        randomized_mask_table = self.modality_correlation_mask.clone()
        # For each target modality, find its mask candidates and randomly un-mask some
        for target_mod_num in range(self.number_of_modalities):
            # Find all source modalities that are candidates for masking (where value is False)
            candidate_indices = (randomized_mask_table[target_mod_num] == False).nonzero(as_tuple=True)[0]
            num_candidates = len(candidate_indices)

            if num_candidates > k2:
                # We need to un-mask (set to True) `num_candidates - k2` of them
                num_to_unmask = num_candidates - k2

                # Randomly shuffle the candidate indices
                shuffled_indices = candidate_indices[torch.randperm(num_candidates)]

                # Select the first `num_to_unmask` from the shuffled list to rescue from masking
                indices_to_unmask = shuffled_indices[:num_to_unmask]

                # Set their entries back to True, allowing attention
                randomized_mask_table[target_mod_num, indices_to_unmask] = True
        # --- END: New Random Sampling Logic ---
        target_mods = modalities_batch_full[:, 1:T_in + 1]
        source_mods = modalities_batch_full[:, :T_in]
        target_mods_expanded = target_mods.unsqueeze(2).expand(-1, -1, T_in)
        source_mods_expanded = source_mods.unsqueeze(1).expand(-1, T_in, -1)
        # Use the NEW randomized table for the lookup
        correlation_mask = randomized_mask_table[target_mods_expanded, source_mods_expanded]
        causal_mask = torch.tril(torch.ones(T_in, T_in, dtype=torch.bool, device=device))
        mask = (causal_mask & correlation_mask).unsqueeze(1)
        return mask

    def _sync_any(self, local_bool: bool) -> bool:
        """Rank-wide OR for a boolean, returns True if any rank has True. """
        t = torch.tensor(1 if local_bool else 0, device=self.device, dtype=torch.int32)
        self.fabric.all_reduce(t, reduce_op="max")
        return bool(t.item())

    def _batch_has_two_visits(self, modalities_batch: torch.Tensor) -> bool:
        """Quick check used to decide if ELIS could run on this rank."""
        return bool(((modalities_batch == self.visit_marking).sum(dim=1) >= 2).any().item())

    def _all_min_bool(self, flag: bool) -> bool:
        """True only if ALL ranks passed True."""
        self.fabric.barrier()
        t = torch.tensor(1 if flag else 0, device=self.device)
        self.fabric.all_reduce(t, reduce_op="min")
        self.fabric.barrier()
        return bool(t.item())

    def _any_max_bool(self, flag: bool) -> bool:
        """True if ANY rank passed True."""
        self.fabric.barrier()
        t = torch.tensor(1 if flag else 0, device=self.device)
        self.fabric.all_reduce(t, reduce_op="max")
        self.fabric.barrier()
        return bool(t.item())

    def compute_elis_loss(
            self,
            tokens_batch_input: torch.Tensor,
            continuous_batch: torch.Tensor,
            targets_batch: torch.Tensor,  # not used directly; kept for symmetry
            modalities_batch_full: torch.Tensor,
            time_expanded_batch_full: torch.Tensor,
            dtype: torch.dtype,
            force_run: bool = None,
    ):
        """
        Bounded ELIS augmentation.
        This version has been refactored with synchronization barriers to prevent deadlocks
        in distributed training. Before any early exit, it checks with all other ranks.
        If any rank cannot proceed, all ranks will exit the function synchronously.
        """
        device = tokens_batch_input.device
        B_orig = tokens_batch_input.size(0)

        # --- Initial Eligibility Check ---
        at_least_two_visits = False
        for b_idx in range(B_orig):
            if (modalities_batch_full[b_idx] == self.visit_marking).sum() >= 2:
                at_least_two_visits = True
                break

        run_prob = float(self.config.Elis_augmentation_prob)
        if force_run is not None:
            do_elis_local = bool(force_run) and at_least_two_visits
        else:
            do_elis_local = (run_prob > 0.0) and at_least_two_visits

        len_is_short = tokens_batch_input.size(1) <= self.config.elis_min_len
        do_elis_local = do_elis_local and len_is_short

        ### SYNC FIX ###
        # This is the first gate. All ranks must agree to proceed. If the batch on any
        # rank is too long, has no multi-visit samples, or the random roll fails, all ranks will skip.
        self.fabric.barrier()
        do_elis_globally = self._all_min_bool(do_elis_local)
        self.fabric.barrier()

        if not do_elis_globally:
            if self.training_step <= 10:
                original_print(f"[rank {self.fabric.global_rank}] step {self.training_step}: not running ELIS"
                               f" - Global precheck failed.")
            empty = collections.defaultdict(lambda: ([], []))
            return (None, False, {}, {}, {}, {}, empty)

        # Caps and alignment (same as original)
        max_len_in = int(getattr(self.config, "elis_max_len", int(4096 * 100)))
        max_f_user = getattr(self.config, "elis_max_f", None)
        # Data collection lists (same as original)
        batch_tokens_in_list, batch_conts_in_list, batch_mods_full_list, batch_time_full_list = [], [], [], []
        batch_attn_masks_list = []
        batch_targets_tokens_list, batch_targets_conts_list, batch_targets_mods_list = [], [], []
        batch_logit_indices_list = []
        max_in_len_for_model = 0
        year_idx = self.year_idx
        mask_val = self.mask_modality_val

        # Main data preparation loop (same as original)
        autocast_ctx = torch.autocast(device_type="cuda", dtype=dtype)
        with autocast_ctx:
            for b_idx in range(B_orig):
                # This entire block of finding V1, F-tokens, building S_new, etc., is IDENTICAL to your original code.
                # It is a purely local operation on this rank's data.
                non_pad_mask_s = (modalities_batch_full[b_idx] != mask_val)
                if not non_pad_mask_s.any(): continue
                orig_tokens_s = torch.cat((tokens_batch_input[b_idx], targets_batch[b_idx, -1].unsqueeze(0)))
                orig_conts_s = continuous_batch[b_idx]
                orig_mods_s = modalities_batch_full[b_idx]
                orig_time_s = time_expanded_batch_full[b_idx]
                tokens_s, conts_s, mods_s, time_s = orig_tokens_s[non_pad_mask_s], orig_conts_s[non_pad_mask_s], \
                    orig_mods_s[
                        non_pad_mask_s], orig_time_s[non_pad_mask_s]
                if tokens_s.numel() < 2: continue
                visit_marker_indices = (mods_s == self.visit_marking).nonzero(as_tuple=True)[0]
                if len(visit_marker_indices) < 2: continue
                year_of_first_visit = time_s[visit_marker_indices[0], year_idx].item()
                is_year_of_first = (time_s[:, year_idx] == year_of_first_visit)
                if not is_year_of_first.any(): continue
                pos_T_end_V1 = is_year_of_first.nonzero(as_tuple=True)[0][-1].item()
                V1_tokens, V1_conts, V1_mods, V1_time = tokens_s[:pos_T_end_V1 + 1], conts_s[:pos_T_end_V1 + 1], mods_s[
                    :pos_T_end_V1 + 1], time_s[
                    :pos_T_end_V1 + 1]
                if V1_tokens.numel() == 0: continue
                prompter_token, prompter_cont, prompter_mod, prompter_time = V1_tokens[-1], V1_conts[-1], V1_mods[-1], \
                    V1_time[-1]
                pos_F_start_V2 = pos_T_end_V1 + 1
                year_of_second_visit = time_s[visit_marker_indices[1], year_idx].item()
                is_year_of_second = (time_s[:, year_idx] == year_of_second_visit)
                pos_candidates = is_year_of_second.nonzero(as_tuple=True)[0]
                if len(pos_candidates) == 0 or pos_candidates[-1].item() < pos_F_start_V2: continue
                pos_F_end_V2 = pos_candidates[-1].item() + 1
                F_tokens_all_orig, F_mods_all_orig, F_time_all_orig = tokens_s[pos_F_start_V2:pos_F_end_V2], mods_s[
                    pos_F_start_V2:pos_F_end_V2], time_s[
                    pos_F_start_V2:pos_F_end_V2]
                F_conts_all = conts_s[pos_F_start_V2:pos_F_end_V2]
                interesting_suffixes_elis = ["_BloodTestsLoader", "_ItamarSleepLoader", "_BodyMeasuresLoader",
                                             "_ECGTextLoader",
                                             "_ABILoader", "_RetinaScanLoader", "_MicroStats", "_UltrasoundLoader",
                                             "_DEXALoader",
                                             "_questionires", 'medication', 'medical_condition_code']
                interesting_mods_set_elis = {num for name, num in self.modality_name_to_number.items() if
                                             any(sfx in name for sfx in interesting_suffixes_elis)}
                interesting_mask = torch.tensor([m.item() in interesting_mods_set_elis for m in F_mods_all_orig],
                                                dtype=torch.bool, device=device)
                if not interesting_mask.any(): continue
                F_tokens, F_mods, F_time, F_conts = F_tokens_all_orig[interesting_mask], F_mods_all_orig[
                    interesting_mask], \
                    F_time_all_orig[interesting_mask], F_conts_all[interesting_mask]
                if F_tokens.numel() == 0: continue
                budget_tokens = max_len_in - V1_tokens.shape[0]
                if budget_tokens <= 0: continue
                max_F_by_budget = max(1, budget_tokens // 2 + (budget_tokens % 2))
                if max_f_user is not None: max_F_by_budget = min(max_F_by_budget, int(max_f_user))
                k = min(F_tokens.shape[0], max_F_by_budget)
                F_tokens, F_mods, F_time, F_conts = F_tokens[:k], F_mods[:k], F_time[:k], F_conts[:k]
                if F_tokens.numel() == 0: continue
                s_tokens_parts, s_conts_parts, s_mods_parts, s_time_parts = [V1_tokens], [V1_conts], [V1_mods], [
                    V1_time]
                logit_indices = [V1_tokens.shape[0] - 1]
                for i in range(F_tokens.shape[0]):
                    s_tokens_parts.append(F_tokens[i].unsqueeze(0));
                    s_conts_parts.append(F_conts[i].unsqueeze(0));
                    s_mods_parts.append(F_mods[i].unsqueeze(0));
                    s_time_parts.append(F_time[i].unsqueeze(0))
                    if i < F_tokens.shape[0] - 1:
                        s_tokens_parts.append(prompter_token.unsqueeze(0));
                        s_conts_parts.append(prompter_cont.unsqueeze(0));
                        s_mods_parts.append(prompter_mod.unsqueeze(0));
                        s_time_parts.append(prompter_time.unsqueeze(0))
                        logit_indices.append(sum(p.shape[0] for p in s_tokens_parts) - 1)
                S_tokens, S_conts, S_mods, S_time = torch.cat(s_tokens_parts), torch.cat(s_conts_parts), torch.cat(
                    s_mods_parts), torch.cat(s_time_parts)
                L_in = S_tokens.shape[0] - 1
                if L_in <= 0: continue
                len_V1_input = V1_tokens.shape[0]
                mask = torch.tril(torch.ones((L_in, L_in), dtype=torch.bool, device=device))
                logit_indices_t = torch.tensor(logit_indices, device=device, dtype=torch.long)
                logit_indices_t = logit_indices_t[logit_indices_t < L_in]
                for q in logit_indices_t.tolist():
                    mask[q, :min(len_V1_input, L_in)] = True
                    if q > len_V1_input: mask[q, len_V1_input:q] = False
                    mask[q, q] = True
                batch_tokens_in_list.append(S_tokens[:-1]);
                batch_conts_in_list.append(S_conts[:-1]);
                batch_mods_full_list.append(S_mods);
                batch_time_full_list.append(S_time);
                batch_attn_masks_list.append(mask)
                F_targets = F_tokens
                if F_targets.shape[0] > logit_indices_t.shape[0]:
                    F_targets, F_conts, F_mods = F_targets[:logit_indices_t.shape[0]], F_conts[
                        :logit_indices_t.shape[0]], F_mods[
                        :
                        logit_indices_t.shape[
                            0]]
                batch_targets_tokens_list.append(F_targets);
                batch_targets_conts_list.append(F_conts);
                batch_targets_mods_list.append(F_mods);
                batch_logit_indices_list.append(logit_indices_t.to('cpu'))
                max_in_len_for_model = max(max_in_len_for_model, L_in)

            ### SYNC FIX ###
            # Second Gate: After attempting to build the augmented batch for all samples,
            # we check if *at least one* rank was able to build *any* sequences.
            # If Rank 0 has an empty list and Rank 1 has a full one, `_all_min_bool` ensures both will exit.
            local_can_proceed_after_build = (len(batch_tokens_in_list) > 0)
            global_can_proceed_after_build = self._all_min_bool(local_can_proceed_after_build)

            if not global_can_proceed_after_build:
                original_print(
                    f"[SYNC EXIT] At least one rank built an empty ELIS batch. All ranks are skipping ELIS for step {self.it}.")
                empty = collections.defaultdict(lambda: ([], []))
                return (None, False, {}, {}, {}, {}, empty)

            # Padding and Model Forward (same as original)
            pad_seq = torch.nn.utils.rnn.pad_sequence

            def pad_to_len(tensors, pad_value, final_len):
                out = pad_seq(tensors, batch_first=True, padding_value=pad_value).to(device)
                if out.shape[1] < final_len:
                    out = torch.nn.functional.pad(out, (0, final_len - out.shape[1]), value=pad_value)
                return out

            tokens_in, conts_in = pad_to_len(batch_tokens_in_list, 0, max_in_len_for_model), pad_to_len(
                batch_conts_in_list, 0.0,
                max_in_len_for_model)
            max_full_len = max(m.shape[0] for m in batch_mods_full_list)
            mods_full = pad_seq(batch_mods_full_list, batch_first=True, padding_value=mask_val).to(device)
            if mods_full.shape[1] < max_full_len: mods_full = torch.nn.functional.pad(mods_full,
                                                                                      (0,
                                                                                       max_full_len - mods_full.shape[
                                                                                           1]),
                                                                                      value=mask_val)
            time_full = pad_seq(batch_time_full_list, batch_first=True, padding_value=0).to(device)
            if time_full.shape[1] < max_full_len: time_full = torch.nn.functional.pad(time_full, (
                0, 0, 0, max_full_len - time_full.shape[1]), value=0)
            padded_masks = [
                torch.nn.functional.pad(m, (0, max_in_len_for_model - m.shape[0], 0, max_in_len_for_model - m.shape[0]),
                                        value=False) for m in batch_attn_masks_list]
            attn_mask = torch.stack(padded_masks, dim=0).unsqueeze(1).to(device)
            zero_rows = (attn_mask.sum(dim=3, keepdim=False) == 0)
            b_idx, h_idx, q_idx = zero_rows.nonzero(as_tuple=True)
            if b_idx.numel() > 0: attn_mask[b_idx, h_idx, q_idx, q_idx] = True

            logits_elis = self.model(tokens_in, conts_in, mods_full, time_full, mask=attn_mask,
                                     rank=self.fabric.global_rank,
                                     it=self.training_step)

            # Logit Selection (same as original)
            logits_list, targets_list, conts_list, mods_list = [], [], [], []
            for i in range(len(batch_logit_indices_list)):
                all_pos_logits, sel = logits_elis[i], batch_logit_indices_list[i].to(device)
                actual_len = batch_tokens_in_list[i].shape[0]
                sel = sel[sel < actual_len]
                if sel.numel() == 0: continue
                model_sel = sel + int(self.config.use_dedicated_sink_token)
                logits_list.append(all_pos_logits[model_sel])
                targets_list.append(batch_targets_tokens_list[i].to(device)[:sel.numel()])
                conts_list.append(batch_targets_conts_list[i].to(device)[:sel.numel()])
                mods_list.append(batch_targets_mods_list[i].to(device)[:sel.numel()])

            ### SYNC FIX ###
            # Third Gate: After selecting logits, check if any rank has valid data left.
            local_can_proceed_after_logits = (len(logits_list) > 0)
            global_can_proceed_after_logits = self._all_min_bool(local_can_proceed_after_logits)

            if not global_can_proceed_after_logits:
                original_print(
                    f"[SYNC EXIT] At least one rank had no valid logits for ELIS loss. All ranks skipping for step {self.it}.")
                empty = collections.defaultdict(lambda: ([], []))
                return (None, False, {}, {}, {}, {}, empty)

            # Concatenation and NaN filtering (same as original)
            logits_final, targets_final, conts_final, mods_final = torch.cat(logits_list, dim=0), torch.cat(
                targets_list,
                dim=0), torch.cat(
                conts_list, dim=0), torch.cat(mods_list, dim=0)
            valid = ~torch.isnan(conts_final)
            if valid.sum() < conts_final.numel():
                logits_final, targets_final, conts_final, mods_final = logits_final[valid], targets_final[valid], \
                    conts_final[
                        valid], mods_final[valid]

            ### SYNC FIX ###
            # Fourth Gate: After filtering for NaN continuous values, make a final check.
            local_can_proceed_after_nan = (logits_final.shape[0] > 0)
            global_can_proceed_after_nan = self._all_min_bool(local_can_proceed_after_nan)

            if not global_can_proceed_after_nan:
                original_print(
                    f"[SYNC EXIT] At least one rank had no valid data after NaN filtering for ELIS. All ranks skipping for step {self.it}.")
                empty = collections.defaultdict(lambda: ([], []))
                return (None, False, {}, {}, {}, {}, empty)


            elis_loss_val, elis_per_modality_loss, elis_acc, elis_other_losses, elis_mse, elis_mae, elis_corr = \
                self.model.calculate_loss(logits_final, conts_final, targets_final, mods_final, self.it,
                                          mode='Tr_ElisAug')

        # This is the "success" path. All ranks passed all checks and computed a loss.
        return (elis_loss_val, True, elis_per_modality_loss, elis_acc, elis_other_losses, elis_mse, elis_mae, elis_corr)

    def estimate_rank(self, embeddings, threshold=1e-5):
        """
        Estimate the rank of the embeddings matrix using SVD.

        Args:
            embeddings (torch.Tensor): Tensor of shape (batch_size, embedding_dim)
            threshold (float): Singular value threshold to consider as non-zero

        Returns:
            int: Estimated rank
        """
        # Move to CPU and convert to NumPy for SVD
        embeddings_cpu = embeddings.detach().cpu().numpy()

        # Compute SVD
        U, S, V = np.linalg.svd(embeddings_cpu, full_matrices=False)

        # Count singular values above the threshold
        rank = np.sum(S > threshold)

        return rank

    def train_epoch(self):
        import time, datetime, math, gc
        import numpy as np
        import torch
        from collections import defaultdict
        from scipy.stats import pearsonr, spearmanr

        # --------- Small helpers that ALWAYS participate in collectives ----------
        def _reduce_any(flag_bool: bool) -> bool:
            """All-reduce MAX over a bool; returns True if any rank is True."""
            t = torch.tensor([1 if flag_bool else 0], device=self.device)
            self.fabric.all_reduce(t, reduce_op="max")
            return bool(t.item())

        def _reduce_all(flag_bool: bool) -> bool:
            """All-reduce MIN over a bool; returns True only if all ranks are True."""
            t = torch.tensor([1 if flag_bool else 0], device=self.device)
            self.fabric.all_reduce(t, reduce_op="min")
            return bool(t.item())

        # -------------------- BEGIN method body --------------------
        train_cursor = self._active_train_cursor()
        train_cursor.set_epoch(self.epoch)
        self.current_batch_index = train_cursor.next_batch_index

        time_start_epoch = time.time()
        best_val_acc = self.best_val_acc_top1
        log_metrics({"Epoch": self.epoch + 1})

        # -------------------- Evaluation / aux flows (unchanged) --------------------
        if self.config.evaluate:
            # Ranks start at slightly different times; use rank 0's decision
            # so every rank takes the same branch into the collectives below.
            run_longitudinal = self.fabric.broadcast(
                time.time() - self.start_time < 3 * 60 * 60, src=0
            )
            if run_longitudinal:
                original_print(f"{self.fabric.global_rank} - pre barrier")
                self.fabric.barrier()
                original_print(f"{self.fabric.global_rank} - post barrier")
                print("DOING INFER LONGITUDINAL \n" * 5)
                time_now = time.time()
                metrics_by_mod = self.infer_longitudinal_synthetic_prompt(
                    self.test_dataloader_with_morethan1_visit, 'Test'
                )
                print(f"time taken for infer_longitudinal in minutes is: {(time.time() - time_now) / 60}")
                log_metrics({"misc/Time taken for infer_longitudinal (mins)": (time.time() - time_now) / 60})


                # Save model -- ALL ranks must call save_model because
                # fabric.save() contains an internal barrier (collective op).
                # Only rank 0 actually writes the file.
                save_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                save_id = f"after_longitudinal_epoch{self.epoch}_{save_timestamp}"
                if hasattr(self, 'training_step'):
                    step__ = self.training_step
                else:
                    step__ = 0
                fname = self.save_model(id=save_id, data=(step__, self.epoch))
                if self.fabric.global_rank == 0:
                    print(f"Model saved locally after longitudinal inference: {fname}")


                try:
                    self.compare_longitudinal_results_with_corresponding_linear_baseline(metrics_by_mod, mode="Test")
                    log_metrics({"misc/Did comparison with linear baseline": 1})
                except Exception as e:
                    print(f"Error in comparing longitudinal results with linear baseline:{e}")

                # print("DOING CGM2BT \n" * 5)
                # time_now = time.time()
                # self.from_cgm_to_bt_baseline_and_longitudinal()
                # print(f"time taken for CGM2BT in minutes is: {(time.time() - time_now) / 60}")
                # log_metrics({"misc/Time taken for CGM2BT (mins)": (time.time() - time_now) / 60})

            # self.fabric.barrier()
            original_print(f"rank:{self.fabric.global_rank} got to blocking sync before evaluate()", flush=True)
            _sync = torch.zeros(1, device=self.device)
            torch.distributed.all_reduce(_sync)
            _sync.item()
            original_print(f"rank:{self.fabric.global_rank} passed blocking sync before evaluate()", flush=True)
            run_evaluation = self.fabric.broadcast(
                time.time() - self.start_time < 2.5 * 60 * 60, src=0
            )
            if run_evaluation:
                if (self.epoch) % 1 == 0:
                    print("DOING EVALUATION\n" * 5)
                    time_now = time.time()
                    self.evaluate()
                    print(f"time taken for evaluation in minutes is : {(time.time() - time_now) / 60:.2f}")
                    log_metrics({"misc/Time taken for evaluation (mins)": (time.time() - time_now) / 60})

                if self.epoch < 5 or self.epoch % 2 == 0:
                    original_print(f"rank:{self.fabric.global_rank} entering predict_modality_2nd_visit_from_1st", flush=True)
                    for waist_modality_name in [
                        # "waist_BodyMeasuresLoader",
                        "bmi_BodyMeasuresLoader",
                        "sitting_blood_pressure_systolic_BodyMeasuresLoader",
                        # "sitting_blood_pressure_diastolic_BodyMeasuresLoader",
                        "total_scan_vat_mass_DEXALoader",
                        # "total_scan_vat_volume_DEXALoader",
                        # "body_comp_total_fat_free_mass_DEXALoader",
                        # "body_comp_legs_fat_mass_DEXALoader",
                        "bt__glucose_BloodTestsLoader",
                        # "bt__triglycerides_BloodTestsLoader",
                        # "bt__ldl_cholesterol_BloodTestsLoader",
                        # "bt__hdl_cholesterol_BloodTestsLoader",
                        "ahi_ItamarSleepLoader",
                        # "r_ms_aVL_ECGTextLoader",
                    ]:
                        waist_results = self.predict_modality_2nd_visit_from_1st(
                            target_modality_name=waist_modality_name, mode="Test"
                        )
                        print(f"Results for {waist_modality_name}: {waist_results}")

        # -------------------- Init accumulators --------------------
        f_type = self.autocast_dtype
        if not self._accumulation_boundary_is_empty():
            raise RuntimeError("train_epoch must start at an empty gradient accumulation boundary.")
        metric_state = _TrainingMetricState()

        loader = self._active_train_dataloader()
        data_iter = iter(loader)
        loader_len = train_cursor.total_batches
        expected_remaining_batches = loader_len - train_cursor.next_batch_index
        if len(loader) != expected_remaining_batches:
            raise RuntimeError(
                f"Training loader exposes {len(loader)} remaining batches; expected {expected_remaining_batches}."
            )

        original_print(f"{self.fabric.global_rank} - Starting the epoch \n\n\n", flush=True)

        # -------------------- Main training loop --------------------
        for self.training_step, (tokens, continuous_tokens, modalities, time_expanded, index) in (
                enumerate(data_iter, start=train_cursor.next_batch_index)
        ):

            # check if one of index is in self.train_dataloader_with_morethan1_visit indecies?
            self._multi_visit_pid_set = set(self.indexes_with_more_than_1_visit)

            # Check if ANY pid in the current batch exists in the multi-visit set
            # 'index' is the tensor of PIDs from the dataloader
            batch_pids_list = index.tolist()
            batch_has_multivisit = any(pid in self._multi_visit_pid_set for pid in batch_pids_list)

            # gather using or from all ranks
            # ---------------- ADDED CODE START ----------------
            is_multivisit_tensor = torch.tensor(1 if batch_has_multivisit else 0, device=self.device)
            self.fabric.all_reduce(is_multivisit_tensor, reduce_op="max")
            # ---------------- ADDED CODE END ------------------

            if self.training_step <= 10:
                original_print(f"[rank {self.fabric.global_rank}] step {self.training_step}: Got data", flush=True)

            if getattr(self, 'is_ragged', False) and not self.config.reduce_context_in_train:
                local_batch_length = torch.tensor(modalities.shape[1], device=self.device)
                self.fabric.all_reduce(local_batch_length, reduce_op="max")
                tokens, continuous_tokens, modalities, time_expanded = \
                    self._right_pad_sequence_batch(
                        (tokens, continuous_tokens, modalities, time_expanded),
                        int(local_batch_length.item()),
                        self.mask_modality_val,
                    )

            # ----- Context length unification (all ranks call same all_reduce) -----
            if self.config.reduce_context_in_train:
                T_orig = modalities.shape[1]
                is_pad_mask = (modalities == self.mask_modality_val)
                first_pad_indices = torch.argmax(is_pad_mask.int(), dim=1)
                effective_lengths = torch.where(is_pad_mask.any(dim=1), first_pad_indices, T_orig)
                local_max_len = effective_lengths.max()
                self.fabric.all_reduce(local_max_len, reduce_op="max")
                global_max_len = int(local_max_len.item())
                tokens, continuous_tokens, modalities, time_expanded = \
                    self._right_pad_sequence_batch(
                        (tokens, continuous_tokens, modalities, time_expanded),
                        global_max_len,
                        self.mask_modality_val,
                    )
                tokens, continuous_tokens, modalities, time_expanded = (
                    tokens[:, :global_max_len],
                    continuous_tokens[:, :global_max_len],
                    modalities[:, :global_max_len],
                    time_expanded[:, :global_max_len],
                )
                tokens, continuous_tokens, modalities, time_expanded = (
                    tokens.contiguous(), continuous_tokens.contiguous(),
                    modalities.contiguous(), time_expanded.contiguous()
                )

            # ----- Move & slice for targets -----
            tokens = tokens.to(self.device)
            modalities = modalities.to(self.device)
            time_expanded = time_expanded.to(self.device)

            if not self.config.use_dedicated_sink_token:
                targets = tokens[:, 1:].long().contiguous()
            else:
                targets = tokens.clone().long().contiguous()
            tokens_in = tokens[:, :-1].long().contiguous()

            # ----- Grad accumulation boundary -----
            if not 0 <= self.pending_microbatches < self.config.accumulate_grad_batches:
                raise RuntimeError(
                    "Invalid pending microbatch count: "
                    f"{self.pending_microbatches} for accumulation "
                    f"{self.config.accumulate_grad_batches}."
                )
            final_physical_batch = self.training_step == loader_len - 1
            will_step_if_accepted = (
                self.pending_microbatches + 1 == self.config.accumulate_grad_batches
                or final_physical_batch
            )

            # ----- Shared random gates (all ranks) -----
            rand_pair = torch.zeros(2, device=self.device)
            if self.fabric.global_rank == 0:
                rand_pair = torch.rand(2, device=self.device)
            rand_pair = self.fabric.broadcast(rand_pair, src=0)
            want_elis = (rand_pair[0].item() < float(self.config.Elis_augmentation_prob))

            # -------------------- ELIS stage (forward/backward pair) --------------------
            elis_loss = None
            elis_local_can_run = False
            elis_local_oom = False
            elis_local_nonfinite = False
            elis_should_backward = False
            elis_rejection = None
            elis_loss_value = None

            # DDP reducer state is established during forward, so the forward and
            # backward must live in the same no-sync context.
            with self.fabric.no_backward_sync(self.model, enabled=True):
                # Even if disabled, every rank performs the same reductions in the same order.
                if want_elis and float(self.config.Elis_augmentation_prob) > 0 \
                        and float(self.config.elis_loss_weight) > 0:
                    try:
                        if self.training_step <= 10:
                            original_print(
                                f"[rank {self.fabric.global_rank}] step {self.training_step}: trying ELIS",
                                flush=True,
                            )
                        elis_loss, elis_local_can_run, *_ = self.compute_elis_loss(
                            tokens_in, continuous_tokens, targets, modalities, time_expanded,
                            f_type, force_run=True,
                        )
                        if elis_loss is None:
                            elis_local_can_run = False
                        elif not torch.isfinite(elis_loss):
                            elis_local_nonfinite = True
                            elis_local_can_run = False
                    except RuntimeError as e:
                        msg = str(e)
                        if ('CUDA out of memory' in msg) or ('alloc' in msg) or ('481' in msg):
                            original_print(
                                f"[rank {self.fabric.global_rank}] step {self.training_step}: "
                                f"OOM in ELIS with tokens shape: {tokens.shape}",
                                flush=True,
                            )
                            elis_local_oom = True
                        else:
                            raise

                if _reduce_any(elis_local_oom):
                    elis_rejection = "oom"
                elif _reduce_any(elis_local_nonfinite):
                    elis_rejection = "nonfinite"
                else:
                    run_elis_everywhere = _reduce_all(elis_local_can_run)
                    elis_should_backward = run_elis_everywhere and elis_loss is not None
                    if elis_should_backward:
                        elis_loss_value = float(elis_loss.detach().item())
                        self.fabric.backward(float(self.config.elis_loss_weight) * elis_loss)
                        if self.training_step <= 10:
                            original_print(
                                f"[rank {self.fabric.global_rank}] step {self.training_step}: ELIS backwarded",
                                flush=True,
                            )

            if elis_rejection is not None:
                self.optimizer.zero_grad(set_to_none=True)
                self._reset_pending_window_state(metric_state)
                if elis_rejection == "oom":
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                self._mark_active_train_batch_consumed(self.training_step + 1)
                original_print(
                    f"[rank {self.fabric.global_rank}] step {self.training_step}: "
                    f"ELIS-{elis_rejection}-skip CONTINUING",
                    flush=True,
                )
                log_metrics({"died": 1} if elis_rejection == "oom" else {"nonfinite_loss/ELIS": 1})
                continue

            # -------------------- STANDARD stage (forward/backward pair) --------------------
            std_loss = torch.tensor(0.0, device=self.device)
            per_modality_loss = {}
            acc = {}
            losses = {}
            mse_dict = {}
            mae_dict = {}
            corr_collector = {}

            std_local_oom = False
            std_local_nonfinite = False
            standard_rejection = None
            with self.fabric.no_backward_sync(self.model, enabled=not will_step_if_accepted):
                try:
                    if self.training_step <= 10:
                        original_print(f"[rank {self.fabric.global_rank}] step {self.training_step}: trying STANDARD",
                                       flush=True)
                    std_loss, per_modality_loss, acc, losses, mse_dict, mae_dict, corr_collector = \
                        self.compute_standard_loss(tokens_in, continuous_tokens, targets, modalities, time_expanded,
                                                   f_type)
                    if not torch.isfinite(std_loss):
                        std_local_nonfinite = True
                except RuntimeError as e:
                    msg = str(e)
                    if ('CUDA out of memory' in msg) or ('alloc' in msg) or ('481' in msg):
                        original_print(
                            f"[rank {self.fabric.global_rank}] step {self.training_step}: OOM in STANDARD with tokens shape: {tokens.shape}",
                            flush=True
                        )
                        print(msg)
                        std_local_oom = True
                    else:
                        raise

                if _reduce_any(std_local_oom):
                    standard_rejection = "oom"
                elif _reduce_any(std_local_nonfinite):
                    standard_rejection = "nonfinite"
                else:
                    self.fabric.backward(float(self.config.not_elis_loss_weight) * std_loss)
                    if self.training_step <= 10:
                        original_print(
                            f"[rank {self.fabric.global_rank}] step {self.training_step}: STANDARD backwarded",
                            flush=True,
                        )

            if standard_rejection is not None:
                self.optimizer.zero_grad(set_to_none=True)
                self._reset_pending_window_state(metric_state)
                if standard_rejection == "oom":
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                self._mark_active_train_batch_consumed(self.training_step + 1)
                original_print(
                    f"[rank {self.fabric.global_rank}] step {self.training_step}: "
                    f"STANDARD-{standard_rejection}-skip CONTINUING",
                    flush=True,
                )
                log_metrics({"died": 1} if standard_rejection == "oom" else {"nonfinite_loss/STANDARD": 1})
                continue

            # Only a fully accepted standard backward advances the logical window.
            self.pending_microbatches += 1
            standard_loss_value = float(std_loss.detach().item())
            weighted_objective = float(self.config.not_elis_loss_weight) * standard_loss_value
            if elis_should_backward:
                weighted_objective += float(self.config.elis_loss_weight) * elis_loss_value
            self.pending_window_loss += weighted_objective

            try:
                if elis_should_backward:
                    log_metrics({
                        "My_losses/ELIS loss": elis_loss_value,
                        "My_losses/ELIS weighted contribution":
                            elis_loss_value * float(self.config.elis_loss_weight),
                    })
                if self.training_step % 10 == 0:
                    log_metrics({
                        "My_losses/Standard loss": standard_loss_value,
                        "My_losses/Standard weighted contribution":
                            standard_loss_value * float(self.config.not_elis_loss_weight),
                    })
            except Exception:
                pass

            self._accumulate_training_metrics(
                metric_state,
                per_modality_loss,
                acc,
                losses,
                mse_dict,
                mae_dict,
                corr_collector,
            )

            # -------------------- Step optimizer ONLY at logical window boundary --------------------
            batch_cursor_committed = False
            if will_step_if_accepted:
                window_size = self.pending_microbatches
                mean_weighted_loss = self.pending_window_loss / window_size
                self.step_optimizer(
                    self.epoch,
                    self.training_step,
                    accumulated_microbatches=window_size,
                )
                self._reset_pending_window_state()
                # The optimizer update is the durable state transition. Commit its
                # input batch before nonessential reporting so a logging failure
                # cannot cause the updated batch to be replayed after resume.
                self._mark_active_train_batch_consumed(self.training_step + 1)
                batch_cursor_committed = True
                self._log_completed_training_window(
                    metric_state,
                    loader_len,
                    window_size,
                    mean_weighted_loss,
                )


            # Keep the resumable batch cursor synchronized with accepted work.
            if not batch_cursor_committed:
                self._mark_active_train_batch_consumed(self.training_step + 1)

        # -------------------- End of epoch --------------------
        if not self._accumulation_boundary_is_empty():
            raise RuntimeError("Training epoch ended with an unstepped gradient accumulation window.")
        train_cursor.finish_epoch()
        self.current_batch_index = train_cursor.next_batch_index
        time_taken_for_epoch_in_mins = (time.time() - time_start_epoch) / 60
        print(f"Time taken for epoch {self.epoch} in minutes: {time_taken_for_epoch_in_mins:.2f}")
        log_metrics({"misc/Time taken for epoch (mins)": time_taken_for_epoch_in_mins})

        return best_val_acc

    def train_model(self):
        epochs = self.config.epochs
        for self.epoch in range(self.epoch, epochs):

            print(f"RAM usage epoch {self.epoch}: {psutil.virtual_memory().percent}")
            time0 = time.time()
            self.train_epoch()

            time1 = time.time() - time0
            time1 = time1 / 60
            print(f"Epoch time: {time1} minutes ")
            log_metrics({"misc/Epoch time (mins)": time1})

        # Evaluate one last time when evaluation is enabled.
        if self.config.evaluate:
            print("Finishing training and evaluating.")
            self.evaluate()

    @staticmethod
    def _higher_is_better(key):
        if key.startswith('CompareWithBaselineRatio_SIG_Better/'):
            return True
        if key.endswith('_C_Index'):
            return True
        suffix = key.split('/')[-1]
        for kw in ('Loss', 'MSE', 'MAE'):
            if kw in suffix:
                return False
        return True

    def _update_best_metrics(self, log_dict):
        best_updates = {}
        for key, value in log_dict.items():
            if not isinstance(value, (int, float, np.floating, np.integer)):
                continue
            if math.isnan(float(value)) or math.isinf(float(value)):
                continue

            higher_better = self._higher_is_better(key)
            current_best = self.best_tracked_metrics.get(key, None)

            if current_best is None:
                is_new_best = True
            elif higher_better:
                is_new_best = value > current_best
            else:
                is_new_best = value < current_best

            if is_new_best:
                self.best_tracked_metrics[key] = value
                best_updates[f"{key}_BEST"] = value

        if best_updates:
            log_metrics(best_updates)

    def _log_all_best_metrics(self):
        """Re-log all tracked best metrics to local metrics (e.g. after resume)."""
        if self.best_tracked_metrics:
            log_metrics({f"{k}_BEST": v for k, v in self.best_tracked_metrics.items()})

    def train(self):
        if getattr(self, "data_stats_only", False):
            return 0
        return self.train_model()
