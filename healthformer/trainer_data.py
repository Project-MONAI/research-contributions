# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Training-artifact loading, validation, dataset views, and data loaders."""

from runtime import log_metrics

import os
import random
import uuid
from collections import defaultdict
from copy import deepcopy
from functools import partial

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler

from dataset import collate_sequences, worker_init
from runtime import original_print, print_rank_zero as print
from samplers import (
    AntitheticDistributedSampler,
    EliFriendlyDistributedSampler,
    EvaluationSubset,
    ExactDistributedEvalSampler,
    ResumableBatchSampler,
)



seed = None

RAGGED_ARTIFACT_SCHEMA = "healthformer_meds.ragged.v1"


def _save_stats_cache(value, path):
    """Publish a statistics cache only after it has been completely written."""
    temporary = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _load_correlation_mask(path, mask_modality_value):
    """Load the historical mask, or return ``None`` when explicitly disabled."""
    if path is None:
        return None
    expected_shape = (mask_modality_value + 1, mask_modality_value + 1)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Precomputed correlation mask not found: {path}")

    mask = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(mask, torch.Tensor):
        raise TypeError("The precomputed correlation mask must be a raw torch.Tensor.")
    if mask.dtype != torch.bool:
        raise TypeError(
            f"The precomputed correlation mask must have dtype torch.bool, got {mask.dtype}."
        )
    if mask.ndim != 2 or tuple(mask.shape) != expected_shape:
        raise ValueError(
            f"The precomputed correlation mask must have shape {expected_shape}, "
            f"got {tuple(mask.shape)}."
        )
    return mask


class TrainerDataMixin:
    @staticmethod
    def _training_modality_counts(
            modalities,
            subject_splits=None,
            sequence_starts=None,
            sequence_lengths=None,
    ):
        """Count training modalities without copying the full dense tensor."""
        if subject_splits is None:
            return torch.bincount(modalities.flatten())

        train_rows = [i for i, split in enumerate(subject_splits) if split == 'train']
        if not train_rows:
            raise ValueError("The selected artifact rows do not contain any training subjects.")

        counts = torch.zeros(int(modalities.max().item()) + 1, dtype=torch.long)
        if sequence_starts is not None:
            for row in train_rows:
                start = int(sequence_starts[row])
                stop = start + int(sequence_lengths[row])
                counts += torch.bincount(modalities[start:stop].long(), minlength=len(counts))
            return counts

        counts = counts.to(modalities.device)
        for offset in range(0, len(train_rows), 64):
            rows = modalities[train_rows[offset:offset + 64]]
            counts += torch.bincount(rows.flatten(), minlength=len(counts))
        return counts

    @staticmethod
    def _resolve_visit_marking(modality_name_to_number, modality_counts, configured_name=None):
        """Resolve an explicit visit modality, then preserve the historical DEXA fallback."""
        if configured_name is not None:
            if configured_name not in modality_name_to_number:
                raise ValueError(
                    f"Configured visit_modality {configured_name!r} is not present in the artifact."
                )
            return modality_name_to_number[configured_name]

        candidates = [
            number
            for name, number in modality_name_to_number.items()
            if name.split("_")[-1] == "DEXALoader"
        ]
        if not candidates:
            return -1
        return max(
            candidates,
            key=lambda number: modality_counts[number].item() if number < len(modality_counts) else 0,
        )

    def _load_training_artifact(self):
        """Resolve and load the configured training artifact without changing path semantics."""
        path = self.config['data_path']
        print(f"Loading data from: {path}")
        try:
            return torch.load(path, weights_only=False, mmap=True)
        except (RuntimeError, TypeError) as exc:
            if "mmap" not in str(exc).lower():
                raise
            return torch.load(path, weights_only=False)

    def _validate_training_artifact(self, data):
        """Validate the active serialized-data contract before any field is consumed."""
        self._validate_training_artifact_structure(data)
        self._validate_training_artifact_time(data)
        self._validate_training_artifact_id_ranges(data)

    def _validate_training_artifact_structure(self, data):
        """Validate required fields, tensor types, shapes, and sample indexing."""
        required_fields = (
            'tokens',
            'continuous_tokens',
            'modalities',
            'time_expanded',
            'index',
            'base_value_per_modality',
            'cum_base_value_per_modality',
            'modality_name_to_number',
            'number_to_modality_name',
            'vals_per_modality',
            'vocab_size',
            'temporal_vocab_size',
            'time_dim_order',
            'number_of_modalities',
            'cat_cols',
            'bins',
        )

        if not hasattr(data, 'keys'):
            raise TypeError(
                f"Training artifact has invalid type: observed {type(data).__name__}, "
                "expected a mapping containing the required fields."
            )

        if data.get('artifact_schema') == RAGGED_ARTIFACT_SCHEMA:
            self._validate_ragged_training_artifact_structure(data)
            return

        for field in required_fields:
            if field not in data:
                raise KeyError(
                    f"Training artifact field '{field}' is missing: observed missing, "
                    "expected the field to be present."
                )

        tensor_fields = ('tokens', 'continuous_tokens', 'modalities', 'time_expanded')
        for field in tensor_fields:
            if not isinstance(data[field], torch.Tensor):
                raise TypeError(
                    f"Training artifact field '{field}' has invalid type: "
                    f"observed {type(data[field]).__name__}, expected torch.Tensor."
                )

        for field in ('tokens', 'continuous_tokens', 'modalities'):
            observed_shape = tuple(data[field].shape)
            if data[field].ndim != 2:
                raise ValueError(
                    f"Training artifact field '{field}' has invalid shape: "
                    f"observed {observed_shape}, expected a two-dimensional tensor."
                )

        token_shape = tuple(data['tokens'].shape)
        for field in ('continuous_tokens', 'modalities'):
            observed_shape = tuple(data[field].shape)
            if observed_shape != token_shape:
                raise ValueError(
                    f"Training artifact field '{field}' has mismatched shape: "
                    f"observed {observed_shape}, expected {token_shape} to match 'tokens'."
                )

        time_shape = tuple(data['time_expanded'].shape)
        if data['time_expanded'].ndim != 3:
            raise ValueError(
                f"Training artifact field 'time_expanded' has invalid shape: "
                f"observed {time_shape}, expected a three-dimensional tensor."
            )
        expected_time_prefix = token_shape
        if tuple(data['time_expanded'].shape[:2]) != expected_time_prefix:
            raise ValueError(
                f"Training artifact field 'time_expanded' has mismatched leading shape: "
                f"observed {tuple(data['time_expanded'].shape[:2])}, "
                f"expected {expected_time_prefix} to match 'tokens'."
            )
        if data['time_expanded'].shape[2] != 7:
            raise ValueError(
                f"Training artifact field 'time_expanded' has invalid feature shape: "
                f"observed {data['time_expanded'].shape[2]} features, expected 7."
            )

        try:
            index_length = len(data['index'])
        except TypeError as exc:
            raise TypeError(
                f"Training artifact field 'index' has invalid shape: observed no length, "
                f"expected length {token_shape[0]}."
            ) from exc
        if index_length != token_shape[0]:
            raise ValueError(
                f"Training artifact field 'index' has mismatched length: "
                f"observed {index_length}, expected {token_shape[0]}."
            )
        for position, participant_id in enumerate(data['index']):
            if isinstance(participant_id, (bool, np.bool_)) or not isinstance(
                    participant_id, (int, np.integer)):
                raise TypeError(
                    "Training artifact field 'index' has invalid participant ID "
                    f"at position {position}: observed {participant_id!r}, "
                    "expected a Python or NumPy integer."
                )

        if 'split' in data:
            splits = data['split']
            if isinstance(splits, (str, bytes)):
                raise TypeError("Training artifact field 'split' must be a sequence of labels.")
            try:
                split_length = len(splits)
            except TypeError as exc:
                raise TypeError(
                    "Training artifact field 'split' must be a sequence of labels."
                ) from exc
            if split_length != token_shape[0]:
                raise ValueError(
                    f"Training artifact field 'split' has mismatched length: "
                    f"observed {split_length}, expected {token_shape[0]}."
                )
            allowed_splits = {'train', 'tuning', 'held_out'}
            for position, split in enumerate(splits):
                if split not in allowed_splits:
                    raise ValueError(
                        f"Training artifact field 'split' has invalid label at position "
                        f"{position}: observed {split!r}, expected one of {sorted(allowed_splits)}."
                    )

        if 'calendar_year_origin' in data:
            origin = data['calendar_year_origin']
            if isinstance(origin, (bool, np.bool_)) or not isinstance(
                    origin, (int, np.integer)):
                raise TypeError(
                    "Training artifact field 'calendar_year_origin' must be an integer."
                )
            if not 1 <= int(origin) <= 9999:
                raise ValueError(
                    "Training artifact field 'calendar_year_origin' must be a valid calendar year."
                )

    def _validate_ragged_training_artifact_structure(self, data):
        """Validate flat event tensors and their subject offsets."""
        for field in ('sequence_starts', 'sequence_lengths'):
            if field not in data:
                raise KeyError(f"Training artifact field '{field}' is missing.")
            if not isinstance(data[field], torch.Tensor):
                raise TypeError(f"Training artifact field '{field}' must be a torch.Tensor.")

        for field in ('tokens', 'continuous_tokens', 'modalities'):
            if data[field].ndim != 1:
                raise ValueError(
                    f"Training artifact field '{field}' must be one-dimensional for ragged data."
                )
        if data['time_expanded'].ndim != 2 or data['time_expanded'].shape[-1] != 7:
            raise ValueError(
                "Training artifact field 'time_expanded' must have shape [events, 7] "
                "for ragged data."
            )
        event_count = len(data['tokens'])
        if any(len(data[field]) != event_count for field in (
                'continuous_tokens', 'modalities', 'time_expanded')):
            raise ValueError("All ragged event tensors must have equal length.")

        starts, lengths = data['sequence_starts'], data['sequence_lengths']
        if starts.ndim != 1 or lengths.ndim != 1 or len(starts) != len(lengths):
            raise ValueError("Ragged sequence starts and lengths must be aligned 1D tensors.")
        for field, tensor in (('sequence_starts', starts), ('sequence_lengths', lengths)):
            try:
                torch.iinfo(tensor.dtype)
            except TypeError as exc:
                raise TypeError(f"Training artifact field '{field}' must contain integers.") from exc
        if len(starts) and (int(starts[0]) != 0 or bool((lengths < 0).any())):
            raise ValueError("Ragged starts must begin at zero and lengths must be non-negative.")
        if len(lengths) and bool((lengths < 2).any()):
            raise ValueError("Ragged sequences must contain at least two events.")
        if len(starts) > 1 and not torch.equal(
                starts[1:].long(), starts[:-1].long() + lengths[:-1].long()):
            raise ValueError("Ragged sequences must be contiguous and non-overlapping.")
        final_stop = int(starts[-1] + lengths[-1]) if len(starts) else 0
        if final_stop != event_count:
            raise ValueError(
                f"Ragged sequence offsets end at {final_stop}, expected {event_count}."
            )

        # Reuse the dense metadata checks with no-copy tensor views.
        dense_view = dict(data)
        dense_view.pop('artifact_schema', None)
        dense_view['tokens'] = data['tokens'].unsqueeze(0)
        dense_view['continuous_tokens'] = data['continuous_tokens'].unsqueeze(0)
        dense_view['modalities'] = data['modalities'].unsqueeze(0)
        dense_view['time_expanded'] = data['time_expanded'].unsqueeze(0)
        dense_view['index'] = [0]
        dense_view.pop('split', None)
        self._validate_training_artifact_structure(dense_view)

        if len(data['index']) != len(starts):
            raise ValueError("Ragged participant IDs must align with sequence offsets.")
        for participant_id in data['index']:
            if isinstance(participant_id, (bool, np.bool_)) or not isinstance(
                    participant_id, (int, np.integer)):
                raise TypeError("Ragged participant IDs must be Python or NumPy integers.")
        if 'split' in data:
            splits = data['split']
            if len(splits) != len(starts):
                raise ValueError("Ragged split labels must align with sequence offsets.")
            allowed_splits = {'train', 'tuning', 'held_out'}
            if any(split not in allowed_splits for split in splits):
                raise ValueError(
                    f"Ragged split labels must be one of {sorted(allowed_splits)}."
                )

    def _validate_training_artifact_time(self, data):
        """Validate temporal metadata, dtype, and per-feature value ranges."""
        expected_time_order = [
            'day_of_week',
            'hour',
            'minute',
            'month',
            'year',
            'day_of_month',
            'sleep',
        ]
        try:
            observed_time_order = list(data['time_dim_order'])
        except TypeError as exc:
            raise TypeError(
                f"Training artifact field 'time_dim_order' has invalid order: "
                f"observed {data['time_dim_order']!r}, expected {expected_time_order}."
            ) from exc
        if observed_time_order != expected_time_order:
            raise ValueError(
                f"Training artifact field 'time_dim_order' has invalid order: "
                f"observed {observed_time_order}, expected {expected_time_order}."
            )

        try:
            temporal_vocab_length = len(data['temporal_vocab_size'])
        except TypeError as exc:
            raise TypeError(
                f"Training artifact field 'temporal_vocab_size' has invalid shape: "
                "observed no length, expected 7 entries."
            ) from exc
        if temporal_vocab_length != 7:
            raise ValueError(
                f"Training artifact field 'temporal_vocab_size' has invalid shape: "
                f"observed {temporal_vocab_length} entries, expected 7."
            )

        temporal_vocab_sizes = list(data['temporal_vocab_size'])
        for feature_name, feature_vocab_size in zip(expected_time_order, temporal_vocab_sizes):
            if isinstance(feature_vocab_size, (bool, np.bool_)) or not isinstance(
                    feature_vocab_size, (int, np.integer)):
                raise TypeError(
                    "Training artifact field 'temporal_vocab_size' has an invalid entry for "
                    f"'{feature_name}': observed {feature_vocab_size!r}, expected a positive integer."
                )
            if feature_vocab_size <= 0:
                raise ValueError(
                    "Training artifact field 'temporal_vocab_size' has an invalid entry for "
                    f"'{feature_name}': observed {feature_vocab_size}, expected a positive integer."
                )

        time_tensor = data['time_expanded']
        if time_tensor.dtype == torch.bool or time_tensor.is_complex():
            raise TypeError(
                "Training artifact field 'time_expanded' has invalid feature dtype: "
                f"observed {time_tensor.dtype}, expected integer-valued numeric features."
            )
        if torch.is_floating_point(time_tensor):
            if not torch.isfinite(time_tensor).all():
                raise ValueError(
                    "Training artifact field 'time_expanded' contains non-finite values; "
                    "expected finite integer-valued features."
                )
            if not torch.equal(time_tensor, torch.round(time_tensor)):
                raise ValueError(
                    "Training artifact field 'time_expanded' contains fractional values; "
                    "expected integer-valued features."
                )
        else:
            try:
                torch.iinfo(time_tensor.dtype)
            except TypeError as exc:
                raise TypeError(
                    "Training artifact field 'time_expanded' has invalid feature dtype: "
                    f"observed {time_tensor.dtype}, expected integer-valued numeric features."
                ) from exc

        for feature_index, (feature_name, feature_vocab_size) in enumerate(
                zip(expected_time_order, temporal_vocab_sizes)):
            feature_values = time_tensor[..., feature_index]
            if feature_values.numel() == 0:
                continue
            observed_min = feature_values.min().item()
            observed_max = feature_values.max().item()
            if observed_min < 0 or observed_max >= feature_vocab_size:
                raise ValueError(
                    "Training artifact field 'time_expanded' has values outside the declared range "
                    f"for '{feature_name}': observed range [{observed_min}, {observed_max}], "
                    f"expected [0, {feature_vocab_size})."
                )

    def _validate_training_artifact_id_ranges(self, data):
        """Validate token and modality ID range declarations and values."""
        vocab_size = data['vocab_size']
        if isinstance(vocab_size, (bool, np.bool_)) or not isinstance(vocab_size, (int, np.integer)):
            raise TypeError(
                f"Training artifact field 'vocab_size' has invalid range declaration: "
                f"observed {vocab_size!r}, expected a positive integer."
            )
        if vocab_size <= 0:
            raise ValueError(
                f"Training artifact field 'vocab_size' has invalid range declaration: "
                f"observed {vocab_size}, expected a positive integer."
            )

        number_of_modalities = data['number_of_modalities']
        if isinstance(number_of_modalities, (bool, np.bool_)) or not isinstance(
                number_of_modalities, (int, np.integer)):
            raise TypeError(
                f"Training artifact field 'number_of_modalities' has invalid range declaration: "
                f"observed {number_of_modalities!r}, expected a non-negative integer."
            )
        if number_of_modalities < 0:
            raise ValueError(
                f"Training artifact field 'number_of_modalities' has invalid range declaration: "
                f"observed {number_of_modalities}, expected a non-negative integer."
            )

        id_ranges = (
            ('tokens', vocab_size, f"[0, {vocab_size})"),
            ('modalities', number_of_modalities + 1, f"[0, {number_of_modalities}]"),
        )
        for field, upper_bound, expected_range in id_ranges:
            tensor = data[field]
            try:
                torch.iinfo(tensor.dtype)
            except TypeError as exc:
                raise TypeError(
                    f"Training artifact field '{field}' has invalid ID dtype: "
                    f"observed {tensor.dtype}, expected an integer tensor with values in {expected_range}."
                ) from exc

            if tensor.numel() == 0:
                continue
            observed_min = tensor.min().item()
            observed_max = tensor.max().item()
            if observed_min < 0 or observed_max >= upper_bound:
                raise ValueError(
                    f"Training artifact field '{field}' has IDs outside its declared range: "
                    f"observed range [{observed_min}, {observed_max}], expected {expected_range}."
                )

    def _filter_modalities_and_repad(self, eligible_modalities):
        """Keep eligible modalities and compact each aligned sequence without reordering it."""
        modalities = self.padded_modality_indicators_tensor
        eligible = torch.as_tensor(eligible_modalities, device=modalities.device)
        keep_mask = torch.isin(modalities, eligible)

        lengths = keep_mask.sum(dim=1)
        max_len = max(1, int(lengths.max().item()))
        row_indices = torch.where(keep_mask)[0]
        col_indices = (keep_mask.cumsum(dim=1) - 1)[keep_mask]

        def repad(tensor, pad_value):
            new_shape = (tensor.shape[0], max_len) + tensor.shape[2:]
            compacted = torch.full(
                new_shape,
                pad_value,
                dtype=tensor.dtype,
                device=tensor.device,
            )
            compacted[row_indices, col_indices] = tensor[keep_mask]
            return compacted

        self.padded_tokens_tensor = repad(self.padded_tokens_tensor, 0)
        self.continuous_tokens = repad(self.continuous_tokens, 0)
        self.padded_modality_indicators_tensor = repad(
            modalities, self.number_of_modalities
        )
        self.padded_time_expanded_tensor = repad(self.padded_time_expanded_tensor, 0)

    def _build_dataset_views(self, config):
        """Build ordered train/test views while preserving their backing datasets."""
        if self.subject_splits is None:
            percent_test = self.config.percent_test
            log_metrics({"misc/Percent test": percent_test})
            self.train_dataset_index = [
                i for i in range(len(self.dataset))
                if self.dataset.index[i] % 100 > percent_test
            ]
            self.test_dataset_index = [
                i for i in range(len(self.dataset))
                if self.dataset.index[i] % 100 <= percent_test
            ]
        else:
            evaluation_split = self.config.get('evaluation_split', 'tuning')
            if evaluation_split not in {'tuning', 'held_out'}:
                raise ValueError("evaluation_split must be 'tuning' or 'held_out'.")
            self.train_dataset_index = [
                i for i, split in enumerate(self.subject_splits) if split == 'train'
            ]
            self.test_dataset_index = [
                i for i, split in enumerate(self.subject_splits) if split == evaluation_split
            ]
            if not self.train_dataset_index:
                raise ValueError("The selected artifact contains no train subjects.")
            if not self.test_dataset_index:
                raise ValueError(
                    f"The selected artifact contains no {evaluation_split!r} subjects."
                )

        # use train_data_percentage to understand if we need to sample to reduce size of train
        if hasattr(config, "train_data_percentage") and config.train_data_percentage < 100:
            random.seed(config.seed if hasattr(config, "seed") else 42)

            # Calculate how many samples we need to keep
            n_train = len(self.train_dataset_index)
            target_n = int(n_train * (config.train_data_percentage / 100.0))

            # Randomly sample train indices
            self.train_dataset_index = random.sample(self.train_dataset_index, target_n)

            print(f"Reduced train dataset from {n_train} to {target_n} samples "
                  f"({config.train_data_percentage}% of original).")
            log_metrics({"misc/Train dataset size": target_n})

        # assert that the train and test datasets are disjoint
        assert len(set(self.train_dataset_index).intersection(set(self.test_dataset_index))) == 0

        train_dataset_with_morethan1_visit = [
            i for i in self.train_dataset_index
            if self.dataset.index[i] in self.indexes_with_more_than_1_visit
        ]

        test_dataset_with_morethan1_visit = [
            i for i in self.test_dataset_index
            if self.dataset.index[i] in self.indexes_with_more_than_1_visit
        ]

        if getattr(config, 'train_multi_visit_only', False) and not train_dataset_with_morethan1_visit:
            raise ValueError(
                "train_multi_visit_only=True, but the selected training split has no "
                "subjects with the configured visit modality in at least two years."
            )

        for i in train_dataset_with_morethan1_visit:
            row = (self.dataset.get_subject(i, augment=False)[2] if hasattr(self.dataset, 'get_subject')
                   else self.dataset.modalities[i])
            appearances = (row == self.visit_marking).sum().item()
            assert appearances >= 2, f"Train dataset index {i} has only {appearances} appearances of visit marking {self.visit_marking}, expected at least 2."

        for i in test_dataset_with_morethan1_visit:
            row = (self.dataset.get_subject(i, augment=False)[2] if hasattr(self.dataset, 'get_subject')
                   else self.dataset.modalities[i])
            appearances = (row == self.visit_marking).sum().item()
            assert appearances >= 2, f"Test dataset index {i} has only {appearances} appearances of visit marking {self.visit_marking}, expected at least 2."

        # Preserve historical dense copies, but keep mapped ragged storage shared.
        train_copy = self.dataset if getattr(self.dataset, 'is_ragged', False) else deepcopy(self.dataset)
        eval_copy = self.dataset if getattr(self.dataset, 'is_ragged', False) else deepcopy(self.dataset)

        # We do a train / val split leaving test set aside. We split deterministically like this:

        # Train - Subset of the dataset
        self.train_dataset = torch.utils.data.Subset(self.dataset, self.train_dataset_index)
        self.train_dataset.dataset = train_copy
        self.train_dataset.index = [self.dataset.index[i] for i in self.train_dataset_index]

        # Test - Subset of the dataset
        self.test_dataset = EvaluationSubset(self.dataset, self.test_dataset_index)
        self.test_dataset.dataset = eval_copy
        self.test_dataset.index = [self.dataset.index[i] for i in self.test_dataset_index]

        # Train - Subset of the dataset with more than 1 visit
        self.train_dataset_with_morethan1_visit = torch.utils.data.Subset(
            self.dataset,
            train_dataset_with_morethan1_visit,
        )
        self.train_dataset_with_morethan1_visit.dataset = eval_copy
        self.train_dataset_with_morethan1_visit.index = [self.dataset.index[i] for i in
                                                         train_dataset_with_morethan1_visit]

        # Test - Subset of the dataset with more than 1 visit
        self.test_dataset_with_morethan1_visit = EvaluationSubset(
            self.dataset,
            test_dataset_with_morethan1_visit,
        )
        self.test_dataset_with_morethan1_visit.dataset = eval_copy
        self.test_dataset_with_morethan1_visit.index = [self.dataset.index[i] for i in
                                                        test_dataset_with_morethan1_visit]

        # assert that indeed the train and test datasets are disjoint
        assert len(set(self.train_dataset.index).intersection(set(self.test_dataset.index))) == 0

        print(f"RAM usage after dataset split: {psutil.virtual_memory().percent}")

        print(f"Train size: {len(self.train_dataset)}, Test size: {len(self.test_dataset)}")
        print(f"Train size with more than 1 visit: {len(self.train_dataset_with_morethan1_visit)}, "
              f"Test size with more than 1 visit: {len(self.test_dataset_with_morethan1_visit)}")
        log_metrics({"misc/Train size": len(self.train_dataset)}, )
        log_metrics({"misc/Test size": len(self.test_dataset)}, )

    def _compute_continuous_min_max(self):
        """
        Iterates through the TRAINING dataset to find the min and max
        continuous values for each non-categorical modality.

        Optimized to load from disk if a cached version exists.
        """
        # 1. Construct the specific filename based on version and test percent
        folder_name = 'min_max_stats'
        file_name = f"min_max_stats_{self.config.dataset_version}_pct_{self.config.percent_test}.pt"

        # 2. Resolve the full path based on the environment (Cluster / OCI / Local)
        relative_path = os.path.join(folder_name, file_name)

        full_path = os.path.join(self.config['stats_dir'], relative_path)

        # 3. Check if file exists and load it
        if os.path.exists(full_path):
            if self.fabric.global_rank == 0:
                print(f"Loading cached min/max stats from: {full_path}")
            return torch.load(full_path, weights_only=False)

        # 4. If not found, compute it (Original Logic)
        if self.fabric.global_rank == 0:
            print(f"Cached stats not found at {full_path}. Computing min/max stats from training set... ")

        # Use defaultdict to easily append values
        data_per_mod = defaultdict(list)

        # IMPORTANT: Iterate ONLY over the training dataset indices
        for i in self.train_dataset_index:
            # Get a sample directly from the base dataset using the index
            _, conts, mods, _, _ = self.dataset.get_subject(i, augment=False)

            # Process only the non-padded part of the sequence
            non_pad_mask = (mods != self.mask_modality_val)
            mods_unpadded = mods[non_pad_mask]
            conts_unpadded = conts[non_pad_mask]

            for mod_num, cont_val in zip(mods_unpadded, conts_unpadded):
                mod_name = self.number_to_modality_name.get(mod_num.item())
                # Only collect stats for continuous (non-categorical) modalities
                if mod_name and mod_name not in self.cat_cols:
                    data_per_mod[mod_name].append(cont_val.item())

        # Calculate min and max from the collected data
        continuous_min_max_stats = {}
        for mod_name, values in data_per_mod.items():
            if values:
                continuous_min_max_stats[mod_name] = {
                    'min': min(values),
                    'max': max(values)
                }

        if self.fabric.global_rank == 0:
            print("Min/max stats computation complete")

            # 5. Save the computed stats to disk for future runs
            try:
                # Ensure the directory exists
                os.makedirs(os.path.dirname(full_path), exist_ok=True)

                print(f"Saving min/max stats to: {full_path}")
                _save_stats_cache(continuous_min_max_stats, full_path)
            except Exception as e:
                print(f"Warning: Could not save min/max stats to {full_path}. Error: {e}")

        return continuous_min_max_stats

    def compute_modality_stats(self):
        """
        Gathers real-valued data for each 'continuous' modality across self.dataset,
        then computes mean and std for Z-score normalization.

        Optimized to load from disk if a cached version exists.

        Returns:
            dict: {modality_name: {"mean": float, "std": float}, ...}
        """
        # 1. Construct the specific filename based on version and test percent
        folder_name = 'modality_stats'
        file_name = f"modality_stats_{self.config.dataset_version}_pct_{self.config.percent_test}.pt"

        # 2. Resolve the full path based on the environment
        relative_path = os.path.join(folder_name, file_name)

        full_path = os.path.join(self.config['stats_dir'], relative_path)

        # 3. Check if file exists and load it
        if os.path.exists(full_path):
            if self.fabric.global_rank == 0:
                print(f"Loading cached modality stats from: {full_path}")
            return torch.load(full_path, weights_only=False)

        # 4. If not found, compute it (Original Logic)
        if self.fabric.global_rank == 0:
            print(f"Cached stats not found at {full_path}. Computing modality stats from training set...")

        continuous_mod_nums = set()
        for mod_name in self.mod2bininfo:
            if mod_name in self.modality_name_to_number:
                continuous_mod_nums.add(self.modality_name_to_number[mod_name])

        data_per_mod = defaultdict(list)
        mask_val = self.dataset.mask_modality_val

        for i in self.train_dataset_index:
            tokens, conts, mods, time_expanded, idx = self.dataset.__getitem__(i, augment=False)

            valid = (mods != mask_val)
            mods_v = mods[valid]
            conts_v = conts[valid].float()
            for mod_num in mods_v.unique():
                mn = int(mod_num.item())
                if mn not in continuous_mod_nums:
                    continue
                mod_name = self.number_to_modality_name[mn]
                data_per_mod[mod_name].extend(conts_v[mods_v == mod_num].tolist())

        # Now compute mean, std for each modality
        mod2stats = {}
        for mod_name, vals in data_per_mod.items():
            if len(vals) < 50:
                if self.fabric.global_rank == 0:
                    print(f"Warning: Modality '{mod_name}' has only {len(vals)} data points. Skipping.")
                continue

            arr = np.array(vals, dtype=np.float64)
            mean_v = arr.mean()
            std_v = arr.std(ddof=1)  # sample std

            # For near-constant data, clamp to a small minimum
            if std_v < 1e-8:
                std_v = 1e-8

            mod2stats[mod_name] = {"mean": mean_v, "std": std_v}

        # 5. Save the computed stats to disk for future runs
        if self.fabric.global_rank == 0:
            print("Modality stats computation complete.")
            try:
                # Ensure the directory exists
                os.makedirs(os.path.dirname(full_path), exist_ok=True)

                print(f"Saving modality stats to: {full_path}")
                _save_stats_cache(mod2stats, full_path)
            except Exception as e:
                print(f"Warning: Could not save modality stats to {full_path}. Error: {e}")

        return mod2stats

    def show_data_stats(self):
        # get distribution of lenghs
        pad_mod = self.number_of_modalities
        # get per row tha number of values that are not the padding value
        if getattr(self.dataset, 'is_ragged', False):
            num_values = self.dataset.sequence_lengths.long()
        else:
            num_values = (self.dataset.modalities != pad_mod).sum(dim=1)
        # ascii art print of values at bins: 0, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 7000, 8000
        bins = [0, 10, 20, 35, 50, 70, 80, 90, 100,
                250, 500, 750, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 6500, 7000, 7500, 8000,
                8500, 9000, 9500, 10000, 10500, 11000, 12_000, 13_000, 14_000, 15_000, 16_000, 17_000, 18_000, 19_000,
                20_000, 22_000, 25_000, 28_000, 30_000, 31_000, 32_000, 33_000]
        counts = [(num_values >= bins[i]) & (num_values < bins[i + 1]) for i in range(len(bins) - 1)]
        # Overflow bucket so every row is counted and the scale is never zero.
        counts.append(num_values >= bins[-1])
        percentages = [count.sum().item() * 100 / len(num_values) for count in counts]
        # Find maximum percentage for scaling
        max_percentage = max(percentages)
        scale = max_percentage / 100  # Scale to a maximum of 10 asterisks
        # Print ASCII art histogram
        print("Value distribution:")
        for i in range(len(counts)):
            num_asterisks = int(percentages[i] / scale)
            label = f"{bins[i]}-{bins[i + 1]}" if i + 1 < len(bins) else f"{bins[i]}+"
            print(f"{label}: {'*' * num_asterisks} ({percentages[i]:.2f}%): {counts[i].sum().item()}")

    def init_dataloaders(self):
        num_of_gpus = 1
        collate_fn = (
            partial(collate_sequences, modality_padding_value=self.number_of_modalities)
            if getattr(self.dataset, 'is_ragged', False) else None
        )

        # Create generators for DataLoaders
        train_generator = torch.Generator()
        train_generator.manual_seed(42)
        test_generator = torch.Generator()
        test_generator.manual_seed(42)  # Optional for shuffle=False
        print(f"RAM usage before loaders: {psutil.virtual_memory().percent}")

        train_sampler = self.config.train_sampler
        if train_sampler == 'eli_friendly' and self.visit_marking < 0:
            print("No visit modality is available; using the regular distributed sampler.")
            train_sampler = 'distributed'

        if train_sampler == 'antithetic':
            print("Using AntitheticDistributedSampler for training!\n" * 10)
            self.train_sampler = AntitheticDistributedSampler(
                self.train_dataset,
                batch_size=self.config.batch_per_gpu,  # This batch_size is for bucketing logic
                num_replicas=self.fabric.world_size,
                rank=self.fabric.global_rank,
                shuffle=True,
                seed=seed + 100 if "fabric" in globals() else 42,
                drop_last=True
            )

        # ==================== NEW CODE BLOCK ====================
        elif train_sampler == 'eli_friendly':
            print("Using EliFriendlyDistributedSampler for training!\n" * 10)
            self.train_sampler = EliFriendlyDistributedSampler(
                self.train_dataset,
                batch_size=self.config.batch_per_gpu,
                num_replicas=self.fabric.world_size,
                rank=self.fabric.global_rank,
                shuffle=True,
                seed=42,  # Use a fixed seed or self.config.seed
                drop_last=True,
                visit_marking_mod_num=self.visit_marking  # Pass the visit marking modality number
            )
        # ========================================================

        elif train_sampler == 'distributed':
            print("Using regular DistributedSampler for training!\n" * 10)
            self.train_sampler = torch.utils.data.DistributedSampler(
                self.train_dataset,
                num_replicas=self.fabric.world_size if "fabric" in globals() else 1,
                rank=self.fabric.global_rank if "fabric" in globals() else 0,
                shuffle=True,
                seed=seed + 100 if "fabric" in globals() else 42,
            )
        else:
            raise ValueError(f"Unknown train_sampler type: {self.config['train_sampler']}")

        # print some info about the sampler
        print(f"Sampler info: num_samples = {self.train_sampler.num_samples}, "
              f"num_replicas = {self.train_sampler.num_replicas}, "
              f"rank = {self.train_sampler.rank}, "
              f"shuffle = {self.train_sampler.shuffle}, "
              f"seed = {self.train_sampler.seed}")

        self.train_batch_sampler = ResumableBatchSampler(
            self.train_sampler,
            batch_size=self.config.batch_per_gpu * num_of_gpus,
            drop_last=True,
        )

        # Initialize Training DataLoader
        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_sampler=self.train_batch_sampler,
            pin_memory=True,
            num_workers=0,
            worker_init_fn=worker_init,
            generator=train_generator,
            collate_fn=collate_fn,
        )
        self.test_sampler = ExactDistributedEvalSampler(
            self.test_dataset,
            num_replicas=self.fabric.world_size,
            rank=self.fabric.global_rank,
        )
        # Initialize Test DataLoader
        self.test_dataloader = DataLoader(
            self.test_dataset,
            batch_size=self.config.batch_per_gpu * num_of_gpus,
            sampler=self.test_sampler,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
            pin_memory=True,
            num_workers=0,  # Set to 0 for maximum determinism if needed
            worker_init_fn=worker_init,
            generator=test_generator,
        )

        print(f"RAM usage before loaders with more than 1 visit: {psutil.virtual_memory().percent}")
        self.train_morethan1_visit_sampler = DistributedSampler(
            self.train_dataset_with_morethan1_visit,
            num_replicas=self.fabric.world_size,
            rank=self.fabric.global_rank,
            shuffle=True,
            seed=int(os.getenv("PL_GLOBAL_SEED", 0)),
            drop_last=False,
        )
        self.train_morethan1_visit_batch_sampler = ResumableBatchSampler(
            self.train_morethan1_visit_sampler,
            batch_size=self.config.batch_per_gpu * num_of_gpus,
            drop_last=True,
        )

        # Initialize Training DataLoader with more than 1 visit
        self.train_dataloader_with_morethan1_visit = DataLoader(
            self.train_dataset_with_morethan1_visit,
            batch_sampler=self.train_morethan1_visit_batch_sampler,
            pin_memory=True,
            num_workers=0,
            worker_init_fn=worker_init,
            generator=train_generator,
            collate_fn=collate_fn,
        )
        self.test_morethan1_visit_sampler = ExactDistributedEvalSampler(
            self.test_dataset_with_morethan1_visit,
            num_replicas=self.fabric.world_size,
            rank=self.fabric.global_rank,
        )
        # Initialize Test DataLoader with more than 1 visit
        self.test_dataloader_with_morethan1_visit = DataLoader(
            self.test_dataset_with_morethan1_visit,
            batch_size=self.config.batch_per_gpu * num_of_gpus,
            sampler=self.test_morethan1_visit_sampler,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
            pin_memory=True,
            num_workers=0,  # Set to 0 for maximum determinism if needed
            worker_init_fn=worker_init,
            generator=test_generator,
        )

        # wrap in fabric.setup_dataloaders
        self.train_dataloader_with_morethan1_visit = self.fabric.setup_dataloaders(
            self.train_dataloader_with_morethan1_visit,
            use_distributed_sampler=False,
        )
        self.test_dataloader_with_morethan1_visit = self.fabric.setup_dataloaders(
            self.test_dataloader_with_morethan1_visit,
            use_distributed_sampler=False,
        )

        # print size of each
        print(f"Train size with more than 1 visit: {len(self.train_dataset_with_morethan1_visit)}")
        print(f"Test size with more than 1 visit: {len(self.test_dataset_with_morethan1_visit)}")
        # also log
        log_metrics({"misc/Train size with more than 1 visit": len(self.train_dataset_with_morethan1_visit)}, )
        log_metrics({"misc/Test size with more than 1 visit": len(self.test_dataset_with_morethan1_visit)}, )

    def _active_train_loader_key(self) -> str:
        # Retain the historical checkpoint labels: "oci" meant the full loader and
        # "non_oci" meant the multi-visit loader. Selection is now explicit.
        return "non_oci" if getattr(self.config, 'train_multi_visit_only', False) else "oci"

    def _active_train_dataloader(self):
        if getattr(self.config, 'train_multi_visit_only', False):
            return self.train_dataloader_with_morethan1_visit
        return self.train_dataloader

    def _active_train_cursor(self) -> ResumableBatchSampler:
        if getattr(self.config, 'train_multi_visit_only', False):
            return self.train_morethan1_visit_batch_sampler
        return self.train_batch_sampler

    def remove_aug_from_non_training(self):
        # Ragged train and evaluation views share one memory-mapped dataset.
        # EvaluationSubset already requests augment=False for every sample, so
        # mutating that shared object would also disable training augmentation.
        if getattr(self.dataset, 'is_ragged', False):
            return

        # remove augmentation from the test dataset
        self.test_dataset.dataset.augmentation_chance = 0
        self.test_dataset.dataset.diet_logging_removal_chance = 0
        self.test_dataset.dataset.augmentation_rate = 0
        self.test_dataset.dataset.random_removal_rate = 0
        self.test_dataset.dataset.random_removal_chance = 0
        self.test_dataset.dataset.random_block_removal_rate = 0
        self.test_dataset.dataset.random_block_removal_chance = 0
        self.test_dataset.dataset.random_block_removal_number = 0
        self.test_dataset.dataset.mix_up_identical_time_blocks_chance = 0
        self.test_dataset.dataset.random_modality_exclusion_chance = 0
        self.test_dataset.dataset.random_modality_subset_fraction = 0
        self.test_dataset.dataset.random_modality_subset_chance = 0
        self.test_dataset.dataset.chance_to_remove_time_series_data = 0
        self.test_dataset.dataset.Elis_augmentation_prob = 0

        # remove augmentation from the train and test dataset with more than 1 visit
        self.train_dataset_with_morethan1_visit.dataset.augmentation_chance = 0
        self.train_dataset_with_morethan1_visit.dataset.diet_logging_removal_chance = 0
        self.train_dataset_with_morethan1_visit.dataset.augmentation_rate = 0
        self.train_dataset_with_morethan1_visit.dataset.random_removal_rate = 0
        self.train_dataset_with_morethan1_visit.dataset.random_removal_chance = 0
        self.train_dataset_with_morethan1_visit.dataset.random_block_removal_rate = 0
        self.train_dataset_with_morethan1_visit.dataset.random_block_removal_chance = 0
        self.train_dataset_with_morethan1_visit.dataset.random_block_removal_number = 0
        self.train_dataset_with_morethan1_visit.dataset.mix_up_identical_time_blocks_chance = 0
        self.train_dataset_with_morethan1_visit.dataset.random_modality_exclusion_chance = 0
        self.train_dataset_with_morethan1_visit.dataset.random_modality_subset_fraction = 0
        self.train_dataset_with_morethan1_visit.dataset.random_modality_subset_chance = 0
        self.train_dataset_with_morethan1_visit.dataset.chance_to_remove_time_series_data = 0
        self.train_dataset_with_morethan1_visit.dataset.Elis_augmentation_prob = 0

        self.test_dataset_with_morethan1_visit.dataset.augmentation_chance = 0
        self.test_dataset_with_morethan1_visit.dataset.diet_logging_removal_chance = 0
        self.test_dataset_with_morethan1_visit.dataset.augmentation_rate = 0
        self.test_dataset_with_morethan1_visit.dataset.random_removal_rate = 0
        self.test_dataset_with_morethan1_visit.dataset.random_removal_chance = 0
        self.test_dataset_with_morethan1_visit.dataset.random_block_removal_rate = 0
        self.test_dataset_with_morethan1_visit.dataset.random_block_removal_chance = 0
        self.test_dataset_with_morethan1_visit.dataset.random_block_removal_number = 0
        self.test_dataset_with_morethan1_visit.dataset.mix_up_identical_time_blocks_chance = 0
        self.test_dataset_with_morethan1_visit.dataset.random_modality_exclusion_chance = 0
        self.test_dataset_with_morethan1_visit.dataset.random_modality_subset_fraction = 0
        self.test_dataset_with_morethan1_visit.dataset.random_modality_subset_chance = 0
        self.test_dataset_with_morethan1_visit.dataset.chance_to_remove_time_series_data = 0
        self.test_dataset_with_morethan1_visit.dataset.Elis_augmentation_prob = 0

    def remove_diet(self, padded_modality_indicators_tensor, padded_time_expanded_tensor, padded_tokens_tensor):
        # remove the diet values from the tokens - all those for which the value padded_modality_indicators_tensor is not 0
        # we will remove the corresponding value from the padded_tokens_tensor, and padded_modality_indicators_tensor, and padded_time_expanded_tensor
        # we will also recalculate the vocab_size, and number_of_modalities, and pad the tokens again to the new max length
        new_padded_tokens_tensor = []
        new_padded_modality_indicators_tensor = []
        new_padded_time_expanded_tensor = []
        # do it in a for loop over the samples
        for i in range(len(padded_modality_indicators_tensor)):
            # remove the diet values from the tokens
            tokens = padded_tokens_tensor[i][padded_modality_indicators_tensor[i] == 0]
            modalities = padded_modality_indicators_tensor[i][padded_modality_indicators_tensor[i] == 0]
            time_expanded = padded_time_expanded_tensor[i][padded_modality_indicators_tensor[i] == 0]
            # assert they are the same length
            assert len(tokens) == len(modalities) == len(time_expanded)
            new_padded_tokens_tensor.append(tokens)
            new_padded_modality_indicators_tensor.append(modalities)
            new_padded_time_expanded_tensor.append(time_expanded)
        # pad the tokens again to the new max length
        max_length = max(max(len(tokens) for tokens in new_padded_tokens_tensor),
                         max(len(modalities) for modalities in new_padded_modality_indicators_tensor))
        new_padded_tokens_tensor = [F.pad(tokens, (0, max_length - len(tokens)), mode='constant', value=0) for tokens in
                                    new_padded_tokens_tensor]
        new_padded_modality_indicators_tensor = [
            F.pad(modalities, (0, max_length - len(modalities)), mode='constant', value=self.number_of_modalities) for
            modalities
            in new_padded_modality_indicators_tensor]
        # for new_padded_time_expanded_tensor we will have to pad the first dim only
        # new_padded_time_expanded_tensor is a list of tensors, each of which has a shape of [n, 5], we want to keep the 5, and pad the n
        # such that in the end we have a tensor of shape [max length, 5]
        for i in range(len(new_padded_time_expanded_tensor)):
            len_of_sample = new_padded_time_expanded_tensor[i].shape[0]
            diff = max_length - len_of_sample
            zeros = new_padded_time_expanded_tensor[i].new_zeros(
                (diff, *new_padded_time_expanded_tensor[i].shape[1:])
            )
            new_padded_time_expanded_tensor[i] = torch.cat([new_padded_time_expanded_tensor[i], zeros], dim=0)
        padded_tokens_tensor = torch.stack(new_padded_tokens_tensor)
        padded_modality_indicators_tensor = torch.stack(new_padded_modality_indicators_tensor)
        padded_time_expanded_tensor = torch.stack(new_padded_time_expanded_tensor)
        # recalculate the vocab_size, and number_of_modalities
        flattened_tokens = padded_tokens_tensor.flatten()
        unique_values_in_tokens = torch.unique(flattened_tokens)
        all_values = torch.arange(unique_values_in_tokens[0], unique_values_in_tokens[-1] + 1)
        missing_values = np.setdiff1d(all_values.numpy(), unique_values_in_tokens.numpy())
        print(missing_values)
        vocab_size = max(flattened_tokens) + 1
        print(f"Vocab size: {vocab_size}")

        return padded_modality_indicators_tensor, padded_time_expanded_tensor, padded_tokens_tensor, vocab_size
