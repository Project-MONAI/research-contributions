# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint serialization and resumable training-cursor behavior."""

import os
import random
import sys
from typing import Any, Dict, Optional

import numpy as np
import torch

from runtime import original_print, print_rank_zero as print



class TrainerCheckpointingMixin:
    def _active_train_cursor_signature(self, epoch: Optional[int] = None) -> Dict[str, Any]:
        cursor = self._active_train_cursor()
        dataset_version = self.config.get('dataset_version') if hasattr(self.config, 'get') else None
        signature = {
            "version": self.TRAIN_CURSOR_CHECKPOINT_VERSION,
            "world_size": int(self.fabric.world_size),
            "active_loader_key": self._active_train_loader_key(),
            "epoch": cursor.epoch if epoch is None else int(epoch),
            # Retain the serialized key for compatibility with existing checkpoints.
            "artifact_data_version": None if dataset_version is None else str(dataset_version),
        }
        signature.update(cursor.structural_metadata())
        return signature

    def _active_train_cursor_checkpoint_state(self) -> Dict[str, Any]:
        cursor = self._active_train_cursor()
        if cursor.epoch != int(self.epoch):
            cursor.set_epoch(self.epoch)
        if cursor.next_batch_index != int(self.current_batch_index):
            raise RuntimeError(
                "Active batch cursor disagrees with current_batch_index: "
                f"{cursor.next_batch_index} != {self.current_batch_index}."
            )
        return {
            "version": self.TRAIN_CURSOR_CHECKPOINT_VERSION,
            "cursor": cursor.state_dict(),
            "signature": self._active_train_cursor_signature(),
        }

    def _validate_active_train_cursor_checkpoint_state(
            self,
            checkpoint: Dict[str, Any],
            expected_epoch: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Validate a saved training cursor without mutating the live cursor."""
        cursor = self._active_train_cursor()
        if expected_epoch is None:
            expected_epoch = int(self.epoch)
        else:
            expected_epoch = int(expected_epoch)
        if int(getattr(cursor, "next_batch_index", 0)) != 0:
            raise RuntimeError("Cannot restore a batch cursor over nonzero in-memory progress.")
        legacy_batch_index = int(checkpoint.get("current_batch_index", 0))
        saved = checkpoint.get("train_cursor_state")

        if saved is None:
            if legacy_batch_index != 0:
                raise RuntimeError(
                    "This checkpoint has a nonzero current_batch_index but no resumable batch cursor. "
                    "It cannot be resumed safely because the consumed sample-index prefix is unknown."
                )
            return {
                "action": "reset",
                "epoch": expected_epoch,
                "next_batch_index": 0,
            }

        if not isinstance(saved, dict):
            raise TypeError("Checkpoint train_cursor_state must be a dictionary.")
        saved_version = int(saved.get("version", -1))
        if saved_version == 1:
            saved_cursor = saved.get("cursor")
            saved_signature = saved.get("signature")
            if not isinstance(saved_cursor, dict) or not isinstance(saved_signature, dict):
                raise TypeError(
                    "Checkpoint train_cursor_state must contain cursor and signature dictionaries."
                )
            if int(saved_cursor.get("version", -1)) != cursor.STATE_VERSION:
                raise RuntimeError(
                    f"Unsupported batch cursor version {saved_cursor.get('version')!r}; "
                    f"expected {cursor.STATE_VERSION}."
                )
            restored_next_batch = int(saved_cursor.get("next_batch_index", -1))
            restored_epoch = int(saved_cursor.get("epoch", -1))
            if legacy_batch_index != 0 or restored_next_batch != 0:
                raise RuntimeError(
                    "Version 1 training cursors cannot be resumed mid-epoch because "
                    "their dataset identity was not recorded."
                )
            if restored_epoch != expected_epoch:
                raise RuntimeError(
                    f"Checkpoint batch cursor epoch {restored_epoch} does not match "
                    f"trainer epoch {expected_epoch}."
                )
            expected_signature = self._active_train_cursor_signature(epoch=expected_epoch)
            legacy_signature_fields = (
                "world_size",
                "active_loader_key",
                "epoch",
                "sampler_class",
                "sampler_seed",
                "dataset_length",
                "batch_size",
                "batch_drop_last",
                "total_batches",
            )
            differing_fields = [
                field for field in legacy_signature_fields
                if saved_signature.get(field) != expected_signature.get(field)
            ]
            if differing_fields:
                details = "; ".join(
                    f"{field}: saved={saved_signature.get(field)!r}, "
                    f"current={expected_signature.get(field)!r}"
                    for field in differing_fields
                )
                raise RuntimeError(
                    f"Training cursor is structurally incompatible with this run ({details})."
                )
            return {
                "action": "reset",
                "epoch": restored_epoch,
                "next_batch_index": 0,
            }
        if saved_version != self.TRAIN_CURSOR_CHECKPOINT_VERSION:
            raise RuntimeError(
                f"Unsupported train cursor checkpoint version {saved_version!r}; "
                f"expected {self.TRAIN_CURSOR_CHECKPOINT_VERSION}."
            )

        saved_cursor = saved.get("cursor")
        saved_signature = saved.get("signature")
        if not isinstance(saved_cursor, dict) or not isinstance(saved_signature, dict):
            raise TypeError("Checkpoint train_cursor_state must contain cursor and signature dictionaries.")

        if int(saved_cursor.get("version", -1)) != cursor.STATE_VERSION:
            raise RuntimeError(
                f"Unsupported batch cursor version {saved_cursor.get('version')!r}; "
                f"expected {cursor.STATE_VERSION}."
            )
        restored_next_batch = int(saved_cursor.get("next_batch_index", -1))
        restored_epoch = int(saved_cursor.get("epoch", -1))
        if restored_next_batch != legacy_batch_index:
            raise RuntimeError(
                "Checkpoint batch cursor disagrees with current_batch_index: "
                f"{restored_next_batch} != {legacy_batch_index}."
            )
        if restored_epoch != expected_epoch:
            raise RuntimeError(
                f"Checkpoint batch cursor epoch {restored_epoch} does not match trainer epoch {expected_epoch}."
            )
        if not 0 <= restored_next_batch <= int(cursor.total_batches):
            raise RuntimeError(
                f"Restored batch cursor {restored_next_batch} is outside "
                f"0..{cursor.total_batches}."
            )
        expected_signature = self._active_train_cursor_signature(epoch=expected_epoch)
        differing_fields = [
            key for key in sorted(set(saved_signature) | set(expected_signature))
            if saved_signature.get(key) != expected_signature.get(key)
        ]
        if differing_fields:
            sequence_fields = {
                "dataset_view_indices",
                "dataset_participant_ids",
                "backing_participant_ids",
            }
            details = "; ".join(
                f"{key}: ordered sequence differs" if key in sequence_fields else
                f"{key}: saved={saved_signature.get(key)!r}, current={expected_signature.get(key)!r}"
                for key in differing_fields
            )
            raise RuntimeError(f"Training cursor is structurally incompatible with this run ({details}).")

        return {
            "action": "restore",
            "epoch": restored_epoch,
            "next_batch_index": restored_next_batch,
            "cursor": saved_cursor,
        }

    def _restore_active_train_cursor(
            self,
            checkpoint: Dict[str, Any],
            validated_state: Optional[Dict[str, Any]] = None,
    ):
        cursor = self._active_train_cursor()
        if validated_state is None:
            validated_state = self._validate_active_train_cursor_checkpoint_state(checkpoint)

        if validated_state["action"] == "reset":
            cursor.set_epoch(validated_state["epoch"])
            self.current_batch_index = 0
            return
        if validated_state["action"] != "restore":
            raise RuntimeError(f"Unknown training cursor restore action {validated_state['action']!r}.")

        cursor.load_state_dict(validated_state["cursor"])
        self.current_batch_index = cursor.next_batch_index

    def _mark_active_train_batch_consumed(self, expected_absolute_index: int):
        cursor = self._active_train_cursor()
        cursor.mark_consumed(expected_absolute_index)
        self.current_batch_index = cursor.next_batch_index

    def _accumulation_boundary_is_empty(self) -> bool:
        """Return whether a checkpoint can be saved without losing gradients."""
        if int(getattr(self, "pending_microbatches", 0)) != 0:
            return False
        model = getattr(self, "model", None)
        return model is None or all(parameter.grad is None for parameter in model.parameters())

    def _require_empty_accumulation_boundary(self):
        """Reject checkpoints that would silently omit accumulated gradients."""
        pending = int(getattr(self, "pending_microbatches", 0))
        model = getattr(self, "model", None)
        gradients_present = 0 if model is None else sum(
            parameter.grad is not None for parameter in model.parameters()
        )
        if pending != 0 or gradients_present != 0:
            raise RuntimeError(
                "Cannot save a checkpoint with a non-empty gradient accumulation window: "
                f"pending_microbatches={pending}, gradients_present={gradients_present}."
            )

    def _accumulation_checkpoint_state(self) -> Dict[str, int]:
        self._require_empty_accumulation_boundary()
        return {
            "version": self.ACCUMULATION_CHECKPOINT_VERSION,
            "accumulate_grad_batches": int(self.config.accumulate_grad_batches),
            "pending_microbatches": 0,
        }

    def _legacy_checkpoint_has_empty_accumulation_boundary(self, checkpoint) -> bool:
        current_total_batches = int(self._active_train_cursor().total_batches)
        top_level_batch_index = int(checkpoint.get("current_batch_index", 0))
        saved_cursor = checkpoint.get("train_cursor_state")
        if isinstance(saved_cursor, dict) and isinstance(saved_cursor.get("cursor"), dict):
            next_batch_index = int(saved_cursor["cursor"].get("next_batch_index", -1))
            if next_batch_index != top_level_batch_index:
                raise RuntimeError(
                    "Legacy checkpoint batch cursor disagrees with current_batch_index: "
                    f"{next_batch_index} != {top_level_batch_index}."
                )
            signature = saved_cursor.get("signature")
            if isinstance(signature, dict) and "total_batches" in signature:
                total_batches = int(signature["total_batches"])
                if total_batches != current_total_batches:
                    raise RuntimeError(
                        "Legacy checkpoint total_batches is incompatible with this run: "
                        f"saved={total_batches}, current={current_total_batches}."
                    )
            else:
                total_batches = current_total_batches
        else:
            next_batch_index = top_level_batch_index
            total_batches = current_total_batches
        return next_batch_index == 0 or next_batch_index == total_batches

    def _validate_accumulation_resume_state(self, checkpoint):
        """Validate that resume starts at an accumulation boundary."""
        current_accumulation = int(self.config.accumulate_grad_batches)
        accumulation_state = checkpoint.get("accumulation_state")

        if accumulation_state is not None:
            if not isinstance(accumulation_state, dict):
                raise TypeError("Checkpoint accumulation_state must be a dictionary.")
            version = int(accumulation_state.get("version", -1))
            if version != self.ACCUMULATION_CHECKPOINT_VERSION:
                raise RuntimeError(
                    f"Unsupported accumulation checkpoint version {version}; "
                    f"expected {self.ACCUMULATION_CHECKPOINT_VERSION}."
                )
            saved_accumulation = self._validate_accumulate_grad_batches(
                accumulation_state.get("accumulate_grad_batches")
            )
            if saved_accumulation != current_accumulation:
                raise RuntimeError(
                    "Checkpoint accumulate_grad_batches does not match this run: "
                    f"saved={saved_accumulation}, current={current_accumulation}."
                )
            if int(accumulation_state.get("pending_microbatches", -1)) != 0:
                raise RuntimeError("Checkpoint contains a non-empty gradient accumulation window.")
            return

        saved_config = checkpoint.get("config")
        saved_accumulation_raw = saved_config.get("accumulate_grad_batches") \
            if hasattr(saved_config, "get") else None
        if saved_accumulation_raw is None:
            if current_accumulation != 1:
                raise RuntimeError(
                    "Legacy checkpoint does not record accumulate_grad_batches and cannot be "
                    "resumed safely with accumulation greater than 1."
                )
            saved_accumulation = 1
        else:
            saved_accumulation = self._validate_accumulate_grad_batches(saved_accumulation_raw)

        if saved_accumulation != current_accumulation:
            raise RuntimeError(
                "Legacy checkpoint accumulate_grad_batches does not match this run: "
                f"saved={saved_accumulation}, current={current_accumulation}."
            )
        if saved_accumulation > 1 and not self._legacy_checkpoint_has_empty_accumulation_boundary(checkpoint):
            raise RuntimeError(
                "Legacy checkpoint was saved mid-epoch with accumulate_grad_batches > 1; "
                "its missing gradient buffers make safe resume impossible."
            )

    def _preflight_resume_checkpoint(self, checkpoint: Dict[str, Any]) -> Dict[str, Any]:
        """Validate required resume state before changing live training objects."""
        if not isinstance(checkpoint, dict):
            raise TypeError("Training checkpoint must be a dictionary.")

        self._validate_accumulation_resume_state(checkpoint)
        saved_config=checkpoint.get('config',{})
        for field,default in (('context_only_modalities',[]),('context_only_token_ids',[]),('exclude_missing_drug_names',False)):
            saved=saved_config.get(field,default)
            current=self.config.get(field,default)
            if saved!=current:
                raise RuntimeError(f'Checkpoint target policy differs: {field}')
        required_fields = (
            "model_state_dict",
            "optimizer_state_dict",
            "numpy_rng_state",
            "torch_rng_state",
            "python_rng_state",
            "epoch",
            "data",
            "it",
            "best_val_loss",
            "best_val_acc_top1",
            "best_val_acc_top5",
            "best_val_acc_top10",
        )
        missing_fields = [field for field in required_fields if field not in checkpoint]
        if missing_fields:
            raise KeyError(
                "Checkpoint is missing required resume fields: " + ", ".join(missing_fields)
            )

        checkpoint_epoch = int(checkpoint["epoch"])
        if checkpoint_epoch < 0:
            raise ValueError(f"Checkpoint epoch must be non-negative, got {checkpoint_epoch}.")
        int(checkpoint["it"])
        int(checkpoint.get("current_batch_index", 0))
        return self._validate_active_train_cursor_checkpoint_state(
            checkpoint,
            expected_epoch=checkpoint_epoch,
        )

    def load_model(self, filename='model.m', restore_state=True):
        original_print(f'{self.fabric.global_rank} Loading model weights from {filename}')
        # Full checkpoints contain optimizer and RNG objects and must come from a trusted source.
        checkpoint = torch.load(filename, weights_only=False)
        original_print(f"{self.fabric.global_rank} Loaded checkpoint")
        validated_cursor_state = self._preflight_resume_checkpoint(checkpoint)
        model_params = checkpoint['model_state_dict']
        print('Restoring model state')
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        np.random.set_state(checkpoint['numpy_rng_state'])
        torch.random.set_rng_state(checkpoint['torch_rng_state'])
        # === When loading the checkpoint ===
        random.setstate(checkpoint["python_rng_state"])
        # get the train generator state
        self.epoch = checkpoint['epoch']

        iter_data = checkpoint['data']
        # model_params = {k.replace('._orig_mod', ''): v for k, v in model_params.items()}  # adding uncompiled keys
        # Check the keys
        # for model_key in self.model.state_dict().keys():
        #     cleared_key = model_key.replace('._orig_mod', '')
        #     if cleared_key in model_params:
        #         model_params[model_key] = model_params.pop(cleared_key)
        # save_model stores the uncompiled module's keys when compile is enabled.
        target = self.uncompiled_model if self.config.compile else self.model
        target.load_state_dict(model_params)

        self.it = checkpoint['it']

        self.current_batch_index = checkpoint.get('current_batch_index', 0)
        print(f"Current batch index: {self.current_batch_index}", flush=True)
        tensor_ = torch.tensor([self.it, self.current_batch_index, self.epoch], dtype=torch.int, device="cpu")
        print(f"Broadcasting tensor: {tensor_}", flush=True)
        self.fabric.broadcast(tensor_, src=0)
        self.epoch = tensor_[2].item()
        self.current_batch_index = tensor_[1].item()
        self.it = tensor_[0].item()
        print(f"Broadcasted: {tensor_}", flush=True)

        # 3) Restore sampler’s shuffle state
        if 'train_sampler_state' in checkpoint and checkpoint['train_sampler_state'] is not None:
            self.train_sampler.load_state_dict(checkpoint['train_sampler_state'])

        # Restore the rank-local sampler suffix from the shared logical cursor.
        self._restore_active_train_cursor(checkpoint, validated_cursor_state)
        self.optimizer.zero_grad(set_to_none=True)
        self._reset_pending_window_state()
        print(f"Restored batch cursor: {self.current_batch_index}", flush=True)

        # 4) Restore random seeds
        if 'rng_state_cpu' in checkpoint:
            torch.random.set_rng_state(checkpoint['rng_state_cpu'])
        if 'rng_state_cuda' in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint['rng_state_cuda'])

        # now best params
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_val_acc_top1 = checkpoint['best_val_acc_top1']
        self.best_val_acc_top5 = checkpoint['best_val_acc_top5']
        self.best_val_acc_top10 = checkpoint['best_val_acc_top10']

        self.best_tracked_metrics = checkpoint.get('best_tracked_metrics', {})
        if self.best_tracked_metrics:
            print(f"Restored {len(self.best_tracked_metrics)} tracked best metrics from checkpoint")
            self._log_all_best_metrics()

        original_print(f"Model loaded from {filename}", file=sys.stderr)

        # epoch loading
        print(f"\n\n\n\n\t\t\t\t Epoch at loading model: {self.epoch}\n\n\n\n")

        return iter_data

    def save_model(self, data, id='last'):
        accumulation_state = self._accumulation_checkpoint_state()
        # if not self.fabric.is_global_zero:
        #     return
        base_dir = str(self.config.get('checkpoint_dir') or 'checkpoints')
        os.makedirs(base_dir, exist_ok=True)
        print(f'Saving model to {base_dir}')

        # maybe do uncompiled_model = self.model._orig_mod
        fname = f'{base_dir}/model_{id}.m'
        state_dict = {
            'model_state_dict': self.model.state_dict() if not self.config.compile else self.uncompiled_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'it': self.it,
            # 'train_sampler_state' : self.train_dataloader.sampler,
            # 'test_sampler_state'  : self.test_dataloader.sampler,
            # 'all_sampler_state'   : self.all_loader.sampler,

            # (A) The sampler’s RNG state:
            'train_sampler_state': self.train_sampler.state_dict()
            if hasattr(self.train_sampler, "state_dict") else None,

            # (B) Our current batch index in the epoch:
            'current_batch_index': self.current_batch_index,
            'train_cursor_state': self._active_train_cursor_checkpoint_state(),
            'accumulation_state': accumulation_state,

            # (C) CPU and CUDA seeds if you are being thorough:
            'rng_state_cpu': torch.random.get_rng_state(),
            'rng_state_cuda': torch.cuda.get_rng_state_all(),
            "python_rng_state": random.getstate(),

            'rng_state': torch.get_rng_state(),
            'numpy_rng_state': np.random.get_state(),
            'torch_rng_state': torch.random.get_rng_state(),

            'epoch': self.epoch,

            'config': dict(self.config),
            'data': data,
            # now best params
            'best_val_loss': self.best_val_loss,
            'best_val_acc_top1': self.best_val_acc_top1,
            'best_val_acc_top5': self.best_val_acc_top5,
            'best_val_acc_top10': self.best_val_acc_top10,

            'best_tracked_metrics': self.best_tracked_metrics,
        }
        # if self.fabric.is_global_zero:
        #     print(f"Saving model now")
        #     torch.save(state_dict, fname)

        self.fabric.save(fname, state_dict)

        print(f"\t\t\t\t\t\t Model saved to {fname}")

        print(f"\n\n\n\t\t\t Epoch at saving: {self.epoch}\n\n\n")

        return fname
