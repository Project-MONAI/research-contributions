# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from itertools import islice
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import BatchSampler, Dataset, DistributedSampler, Sampler, Subset


def _subject_modalities(dataset: Dataset, index: int) -> torch.Tensor:
    """Return one modality row without touching unrelated ragged tensors."""
    if getattr(dataset, "is_ragged", False):
        start = int(dataset.sequence_starts[index])
        stop = start + int(dataset.sequence_lengths[index])
        return dataset.modalities[start:stop]
    return dataset.modalities[index]


class ResumableBatchSampler:
    """Batch-level cursor that skips consumed index batches before dataset access."""

    STATE_VERSION = 1

    def __init__(self, sampler, batch_size: int, drop_last: bool):
        self._batch_sampler = BatchSampler(sampler, batch_size=batch_size, drop_last=drop_last)
        self._epoch = int(getattr(sampler, "epoch", 0))
        self.next_batch_index = 0

        dataset = getattr(sampler, "dataset", None)
        if dataset is None:
            raise TypeError("ResumableBatchSampler requires a sampler with a dataset attribute.")

        sampler_type = type(sampler)
        self._sampler_class = f"{sampler_type.__module__}.{sampler_type.__qualname__}"
        self._sampler_seed = int(getattr(sampler, "seed", 0))
        self._dataset_length = len(dataset)
        self._dataset_identity = self._build_dataset_identity(dataset)

    @staticmethod
    def _encode_ordered_integers(values) -> Optional[bytes]:
        """Serialize every integer losslessly using signed variable-length encoding."""
        if values is None:
            return None
        encoded = bytearray()
        for value in values:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError("Dataset identity values must be integers.")
            number = int(value)
            number = 2 * number if number >= 0 else -2 * number - 1
            while number >= 128:
                encoded.append((number & 127) | 128)
                number >>= 7
            encoded.append(number)
        return bytes(encoded)

    @classmethod
    def _build_dataset_identity(cls, dataset) -> Dict[str, Any]:
        if isinstance(dataset, Subset):
            view_indices = dataset.indices
            backing_index = getattr(dataset.dataset, "index", None)
            participant_ids = getattr(dataset, "index", None)
            if participant_ids is None and backing_index is not None:
                participant_ids = (backing_index[int(index)] for index in view_indices)
            view_identity = cls._encode_ordered_integers(view_indices)
            participant_identity = cls._encode_ordered_integers(participant_ids)
            backing_identity = cls._encode_ordered_integers(backing_index)
        else:
            backing_index = getattr(dataset, "index", None)
            view_identity = {"range": [0, len(dataset), 1]}
            participant_identity = cls._encode_ordered_integers(backing_index)
            backing_identity = participant_identity

        return {
            "dataset_identity_encoding": "signed-varint.v1",
            "dataset_view_indices": view_identity,
            "dataset_participant_ids": participant_identity,
            "backing_participant_ids": backing_identity,
        }

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def total_batches(self) -> int:
        return len(self._batch_sampler)

    def __iter__(self):
        if not 0 <= self.next_batch_index <= self.total_batches:
            raise RuntimeError(
                f"Invalid batch cursor {self.next_batch_index}; expected 0..{self.total_batches}."
            )
        return islice(iter(self._batch_sampler), self.next_batch_index, None)

    def __len__(self) -> int:
        return self.total_batches - self.next_batch_index

    def set_epoch(self, epoch: int):
        epoch = int(epoch)
        if epoch < 0:
            raise ValueError(f"Epoch must be non-negative, got {epoch}.")
        if epoch != self._epoch:
            if self.next_batch_index != 0:
                raise RuntimeError(
                    "Cannot change sampler epoch while a nonzero batch cursor is active."
                )
            self._epoch = epoch

        underlying_sampler = self._batch_sampler.sampler
        if hasattr(underlying_sampler, "set_epoch"):
            underlying_sampler.set_epoch(epoch)

    def mark_consumed(self, expected_absolute_index: int):
        expected_absolute_index = int(expected_absolute_index)
        required_index = self.next_batch_index + 1
        if expected_absolute_index != required_index:
            raise RuntimeError(
                "Batch cursor must advance by exactly one: "
                f"expected {required_index}, got {expected_absolute_index}."
            )
        if expected_absolute_index > self.total_batches:
            raise RuntimeError(
                f"Batch cursor {expected_absolute_index} exceeds total batches {self.total_batches}."
            )
        self.next_batch_index = expected_absolute_index

    def finish_epoch(self):
        if self.next_batch_index != self.total_batches:
            raise RuntimeError(
                "Cannot finish an incomplete sampler epoch: "
                f"consumed {self.next_batch_index} of {self.total_batches} batches."
            )
        self.next_batch_index = 0

    def state_dict(self) -> Dict[str, int]:
        return {
            "version": self.STATE_VERSION,
            "epoch": self.epoch,
            "next_batch_index": self.next_batch_index,
        }

    def load_state_dict(self, state: Dict[str, int]):
        if not isinstance(state, dict):
            raise TypeError("Batch cursor state must be a dictionary.")
        if int(state.get("version", -1)) != self.STATE_VERSION:
            raise RuntimeError(
                f"Unsupported batch cursor version {state.get('version')!r}; "
                f"expected {self.STATE_VERSION}."
            )
        if self.next_batch_index != 0:
            raise RuntimeError("Cannot restore a batch cursor over nonzero in-memory progress.")

        restored_epoch = int(state["epoch"])
        restored_next_batch = int(state["next_batch_index"])
        if not 0 <= restored_next_batch <= self.total_batches:
            raise RuntimeError(
                f"Restored batch cursor {restored_next_batch} is outside 0..{self.total_batches}."
            )

        self.set_epoch(restored_epoch)
        self.next_batch_index = restored_next_batch

    def structural_metadata(self) -> Dict[str, Any]:
        metadata = {
            "sampler_class": self._sampler_class,
            "sampler_seed": self._sampler_seed,
            "dataset_length": self._dataset_length,
            "batch_size": self._batch_sampler.batch_size,
            "batch_drop_last": self._batch_sampler.drop_last,
            "total_batches": self.total_batches,
        }
        metadata.update(self._dataset_identity)
        return metadata


class EvaluationSubset(Subset):
    """A dataset subset that always retrieves samples without augmentation."""

    def __getitem__(self, index):
        if isinstance(index, list):
            return [
                self.dataset.__getitem__(self.indices[item], augment=False)
                for item in index
            ]
        return self.dataset.__getitem__(self.indices[index], augment=False)

    def __getitems__(self, indices):
        return [
            self.dataset.__getitem__(self.indices[index], augment=False)
            for index in indices
        ]


class ExactDistributedEvalSampler(Sampler[int]):
    """Shard evaluation indices across ranks without padding or duplication."""

    def __init__(self, dataset: Dataset, num_replicas: int, rank: int):
        if isinstance(num_replicas, bool) or int(num_replicas) <= 0:
            raise ValueError("num_replicas must be a positive integer.")
        if isinstance(rank, bool) or not 0 <= int(rank) < int(num_replicas):
            raise ValueError("rank must be in [0, num_replicas).")
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self) -> int:
        remaining = len(self.dataset) - self.rank
        if remaining <= 0:
            return 0
        return (remaining + self.num_replicas - 1) // self.num_replicas


class AntitheticDistributedSampler(DistributedSampler):
    """
    A Distributed Sampler that pairs the longest and shortest sequences within
    each global step to balance both memory and computation. This is an
    implementation of the "snake" or "zigzag" pairing heuristic.

    It aims to ensure each rank receives exactly `self.num_samples` indices
    when `drop_last=True`.

    **Mechanism:**
    1.  Calculates lengths for all samples in the dataset (or subset).
    2.  At the start of each epoch:
        a. Creates a list of (local_idx, length) tuples for all samples.
        b. If shuffling, these tuples are shuffled. To improve length locality
           before snaking, a bucketing shuffle can be applied:
           - Samples are grouped into large buckets by length.
           - Buckets are shuffled.
           - Samples within each bucket are shuffled.
        c. The first `self.total_size` samples from this (potentially shuffled)
           list are considered for this epoch. `self.total_size` is determined
           by the parent `DistributedSampler` based on `drop_last`.
    3.  These `self.total_size` samples are processed in "global steps":
        a. For each chunk of `global_batch_size = self.batch_size * self.num_replicas`
           samples:
           i.  Sort this chunk by length (longest first).
           ii. Distribute these samples to `self.num_replicas` ranks using a
               "snaking" pattern. Each rank receives `self.batch_size` samples.
               - Row 0 (longest samples): GPU 0, GPU 1, ..., GPU N-1
               - Row 1 (next longest): GPU N-1, ..., GPU 1, GPU 0
               - And so on.
    4.  Each rank accumulates the local indices assigned to it.
    5.  The final list of indices for the current rank is guaranteed to be of
        length `self.num_samples`.

    Args:
        dataset (Dataset): The dataset to sample from.
        batch_size (int): The batch size *per GPU* used by the DataLoader.
        num_replicas (int, optional): Number of processes. Defaults to world size.
        rank (int, optional): Rank of the current process. Defaults to current rank.
        shuffle (bool, optional): If True (default), shuffle data each epoch.
        seed (int, optional): Random seed.
        drop_last (bool, optional): If True (default), drops tail to make dataset
                                    evenly divisible by `num_replicas`. The sampler
                                    will always ensure each rank gets `num_samples`.
        bucket_size_multiplier (int, optional): For the initial global shuffle,
                                                how many global batches form one large bucket.
                                                Default is 20. Affects randomness of initial
                                                length sort.
    """

    def __init__(self, dataset: Dataset, batch_size: int, num_replicas: int = None,
                 rank: int = None, shuffle: bool = True, seed: int = 0, drop_last: bool = True,
                 # Default drop_last to True
                 bucket_size_multiplier: int = 20):  # Reduced default for potentially faster init

        # Critical: Pass drop_last=True to parent to ensure self.num_samples and self.total_size
        # are calculated for the drop_last=True scenario by the parent.
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle,
                         seed=seed, drop_last=drop_last)

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if not self.drop_last:
            # This sampler's logic is heavily based on drop_last=True behavior.
            # If drop_last=False is needed, the padding logic for the *global* list of indices
            # before distribution would need to be handled here, similar to parent.
            # For simplicity and common use, we'll focus on drop_last=True.
            print("Warning: AntitheticDistributedSampler is designed primarily for drop_last=True. "
                  "Behavior with drop_last=False might not be optimal or fully robust without further adaptation.")

        self.batch_size = batch_size
        self.bucket_size_multiplier = bucket_size_multiplier

        # --- 1. Get sequence lengths for all LOCAL indices (0 to len(dataset)-1) ---
        base_dataset = dataset
        original_indices_map = None  # For Subset
        if isinstance(dataset, Subset):
            base_dataset = dataset.dataset
            original_indices_map = dataset.indices  # Global indices corresponding to local 0..N-1

        try:
            pad_mod_val = base_dataset.mask_modality_val

            self.samples_with_lengths: List[Tuple[int, int]] = []
            num_samples_in_current_dataset_view = len(dataset)

            for local_idx in range(num_samples_in_current_dataset_view):
                global_idx = original_indices_map[local_idx] if original_indices_map else local_idx
                if getattr(base_dataset, "is_ragged", False):
                    length = int(base_dataset.sequence_lengths[global_idx])
                else:
                    modalities = _subject_modalities(base_dataset, global_idx)
                    length = (modalities != pad_mod_val).sum().item()
                self.samples_with_lengths.append((local_idx, length))

            # For debugging or verification if needed later
            self.local_idx_to_len: Dict[int, int] = {idx: length for idx, length in self.samples_with_lengths}

        except AttributeError:
            raise TypeError(
                "The base dataset for AntitheticDistributedSampler "
                "must have 'modalities' and 'mask_modality_val' attributes."
            )
        if self.rank == 0:
            print(f"SnakePairedSampler: Initialized. Dataset size: {len(dataset)}, "
                  f"num_samples_per_replica: {self.num_samples}, total_size: {self.total_size}")

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)  # Critical for different shuffles each epoch

        # --- 2a. Get a list of (local_idx, length) for the current dataset view ---
        # self.samples_with_lengths is already [(local_idx_0, len_0), (local_idx_1, len_1), ...]
        current_epoch_samples_with_lengths = list(self.samples_with_lengths)

        # --- 2b. Global Shuffle (if enabled) ---
        if self.shuffle:
            # Option 1: Simple shuffle
            # random.Random(self.seed + self.epoch).shuffle(current_epoch_samples_with_lengths)

            # Option 2: Bucketed shuffle for better initial length grouping
            # This creates large buckets, shuffles order of buckets, shuffles within buckets.
            # The `global_batch_size` here defines the size of the super-chunks for initial length grouping.
            # It's different from the `global_batch_size` used for snaking distribution.
            initial_bucket_chunk_size = self.batch_size * self.num_replicas * self.bucket_size_multiplier
            if initial_bucket_chunk_size == 0: initial_bucket_chunk_size = len(
                current_epoch_samples_with_lengths)  # Handle tiny datasets

            initial_buckets = [current_epoch_samples_with_lengths[i: i + initial_bucket_chunk_size]
                               for i in range(0, len(current_epoch_samples_with_lengths), initial_bucket_chunk_size)]

            bucket_order_perm = torch.randperm(len(initial_buckets), generator=g).tolist()

            shuffled_for_epoch = []
            for i_bucket_idx in bucket_order_perm:
                bucket_content = initial_buckets[i_bucket_idx]
                perm_in_bucket = torch.randperm(len(bucket_content), generator=g).tolist()
                shuffled_for_epoch.extend([bucket_content[j_item_idx] for j_item_idx in perm_in_bucket])
            current_epoch_samples_with_lengths = shuffled_for_epoch
        # else: use original order (respects self.samples_with_lengths which is 0..N-1 if dataset not a subset)

        # --- 2c. Select `self.total_size` samples for the epoch (handles `drop_last`) ---
        # `self.total_size` is calculated by the parent `DistributedSampler`
        # It's `self.num_samples * self.num_replicas`.
        # If `len(current_epoch_samples_with_lengths)` is less than `self.total_size` (e.g. small dataset, drop_last=False),
        # this would need padding. But since we enforce drop_last=True in __init__ for parent,
        # `len(dataset)` >= `self.total_size` is implicitly assumed by parent.
        if len(current_epoch_samples_with_lengths) < self.total_size:
            # This should ideally not happen if drop_last=True was correctly handled by parent or dataset size is large enough.
            # If it does, it means the dataset is smaller than what's needed for all replicas.
            # The parent DistributedSampler (with drop_last=False) would pad `indices` list.
            # Here, we'd need to decide how to handle it if we are taking full responsibility.
            # For now, we'll assume `len(current_epoch_samples_with_lengths)` >= `self.total_size`
            # due to how `drop_last=True` makes `total_size` a floor division.
            if self.rank == 0:
                print(f"Warning: Total samples available ({len(current_epoch_samples_with_lengths)}) "
                      f"is less than self.total_size ({self.total_size}). This might lead to issues if not drop_last.")

        effective_epoch_indices_tuples = current_epoch_samples_with_lengths[:self.total_size]

        # --- 3. Distribute these `self.total_size` samples using snake pairing ---
        my_rank_indices_this_epoch: List[int] = []
        global_batch_size = self.batch_size * self.num_replicas

        for i_global_step_start in range(0, self.total_size, global_batch_size):
            # Get the chunk of (local_idx, length) for this global step
            current_global_chunk_tuples = effective_epoch_indices_tuples[
                i_global_step_start: i_global_step_start + global_batch_size
            ]

            if not current_global_chunk_tuples:  # Should not happen if total_size is multiple of global_batch_size
                continue

            # Sort this chunk by length (longest first) for snaking
            current_global_chunk_tuples.sort(key=lambda x: x[1], reverse=True)

            # Extract just the local indices for distribution
            chunk_local_indices = [item_tuple[0] for item_tuple in current_global_chunk_tuples]

            # Prepare lists to hold indices for each rank for this global step
            indices_for_ranks_this_step: List[List[int]] = [[] for _ in range(self.num_replicas)]

            # Perform snake distribution for this chunk
            for i_item_in_chunk, local_idx_to_assign in enumerate(chunk_local_indices):
                # Determine which "row" in the conceptual grid this item belongs to
                # Each row has `self.num_replicas` items.
                row_num_in_grid = i_item_in_chunk // self.num_replicas
                # Determine the "column" (initial rank assignment) in this row
                col_num_in_grid = i_item_in_chunk % self.num_replicas

                assigned_rank_idx: int
                if row_num_in_grid % 2 == 0:  # Even row: 0, 1, 2,...
                    assigned_rank_idx = col_num_in_grid
                else:  # Odd row: N-1, N-2,..., 0
                    assigned_rank_idx = self.num_replicas - 1 - col_num_in_grid

                # Assign if the rank's batch for this step is not full
                if len(indices_for_ranks_this_step[assigned_rank_idx]) < self.batch_size:
                    indices_for_ranks_this_step[assigned_rank_idx].append(local_idx_to_assign)
                # else: This implies current_global_chunk_tuples was not a multiple of num_replicas,
                # or batch_size * num_replicas doesn't perfectly divide.
                # If drop_last is True and total_size is used, this should assign perfectly.

            # Collect indices for the current rank
            my_rank_indices_this_epoch.extend(indices_for_ranks_this_step[self.rank])

        # --- 4. Final Verification and Return ---
        # At this point, `my_rank_indices_this_epoch` should contain `self.num_samples` indices.
        if len(my_rank_indices_this_epoch) != self.num_samples:
            # This is an error condition. It means the distribution logic or
            # the interaction with total_size/drop_last is flawed.
            # For robustness against hangs, we will pad/truncate, but this indicates an issue.
            if self.rank == 0:  # Log error only once
                print(f"CRITICAL SAMPLER ERROR on Rank {self.rank}: "
                      f"Expected {self.num_samples} indices, but got {len(my_rank_indices_this_epoch)}. "
                      f"epoch={self.epoch}, total_size={self.total_size}, len_dataset={len(self.dataset)}")
                # Forcing a common error can help debug if one rank prints this and others don't.
                # raise RuntimeError("Sampler length mismatch.")

            # Emergency pad/truncate to prevent hangs (though the root cause should be fixed)
            if len(my_rank_indices_this_epoch) > self.num_samples:
                my_rank_indices_this_epoch = my_rank_indices_this_epoch[:self.num_samples]
            else:  # len < self.num_samples
                padding_needed = self.num_samples - len(my_rank_indices_this_epoch)
                if my_rank_indices_this_epoch:  # If list is not empty, pad by repeating
                    my_rank_indices_this_epoch.extend(
                        (my_rank_indices_this_epoch * (padding_needed // len(my_rank_indices_this_epoch) + 1))[
                            :padding_needed]
                    )
                else:  # If list is empty, pad with 0s (highly problematic if self.num_samples > 0)
                    my_rank_indices_this_epoch.extend([0] * padding_needed)
                    if self.rank == 0 and self.num_samples > 0:
                        print(
                            f"CRITICAL SAMPLER WARNING on Rank {self.rank}: Padded with 0s as no indices were generated.")

        # Sanity check for duplicates within a rank's batch for one epoch (optional, for debugging)
        # if len(set(my_rank_indices_this_epoch)) != len(my_rank_indices_this_epoch):
        #     print(f"Warning: Rank {self.rank} has duplicate indices in its epoch batch!")

        return iter(my_rank_indices_this_epoch)

    def __len__(self) -> int:
        return self.num_samples  # Number of samples *per replica*


class EliFriendlyDistributedSampler(DistributedSampler):
    """
    A Distributed Sampler designed to maximize the chances of running augmentations
    that require specific properties across all samples in a global batch, such as
    the Elis augmentation which requires multi-visit data.

    **Mechanism:**
    1.  **Partitioning:** On initialization, the sampler scans the dataset and partitions
        all sample indices into two groups:
        - `multi_visit_indices`: Samples with two or more visit markers.
        - `single_visit_indices`: All other samples.
        It also pre-calculates the sequence length of every sample for sorting.

    2.  **Batch Creation:** At the start of each epoch:
        a. It shuffles both index lists independently.
        b. It creates as many full "global batches" (`batch_size * num_replicas`) as
           possible using *only* the `multi_visit_indices`. This ensures that these
           batches are composed entirely of Elis-eligible samples.
        c. Any remaining multi-visit samples are combined with the shuffled
           `single_visit_indices` to form mixed batches.

    3.  **Distribution (Snake Pairing):** For every global batch (whether it's pure
        multi-visit or mixed), it applies the "snake pairing" algorithm:
        a. The samples in the chunk are sorted by length.
        b. They are distributed to GPUs in a zigzag pattern to balance memory load
           and minimize padding.

    This strategy ensures that the `_all_min_bool(do_elis_local)` check in your
    training loop has the highest probability of passing, significantly increasing
    the frequency of your Elis augmentation, while retaining the memory and
    computational efficiency of antithetic sampling.
    """

    def __init__(self, dataset: Dataset, batch_size: int, num_replicas: int = None,
                 rank: int = None, shuffle: bool = True, seed: int = 0, drop_last: bool = True,
                 visit_marking_mod_num: int = -1):

        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle,
                         seed=seed, drop_last=drop_last)

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if visit_marking_mod_num == -1:
            raise ValueError("visit_marking_mod_num must be provided.")

        self.batch_size = batch_size
        self.visit_marking_mod_num = visit_marking_mod_num

        # --- 1. Partition dataset indices and pre-calculate lengths ---
        base_dataset = dataset
        original_indices_map = None
        if isinstance(dataset, Subset):
            base_dataset = dataset.dataset
            original_indices_map = dataset.indices

        try:
            pad_mod_val = base_dataset.mask_modality_val

            self.multi_visit_indices: List[int] = []
            self.single_visit_indices: List[int] = []
            self.local_idx_to_len: Dict[int, int] = {}

            print("EliFriendlySampler: Scanning dataset to partition multi-visit samples...")
            num_samples_in_view = len(dataset)
            for local_idx in range(num_samples_in_view):
                global_idx = original_indices_map[local_idx] if original_indices_map else local_idx

                mods_row = _subject_modalities(base_dataset, global_idx)
                if getattr(base_dataset, "is_ragged", False):
                    length = int(base_dataset.sequence_lengths[global_idx])
                else:
                    length = (mods_row != pad_mod_val).sum().item()
                self.local_idx_to_len[local_idx] = length

                num_visits = (mods_row == self.visit_marking_mod_num).sum().item()
                if num_visits >= 2:
                    self.multi_visit_indices.append(local_idx)
                else:
                    self.single_visit_indices.append(local_idx)

        except AttributeError:
            raise TypeError("The base dataset must have 'modalities' and 'mask_modality_val' attributes.")

        if self.rank == 0:
            print(f"EliFriendlySampler: Initialized. Dataset size: {len(dataset)}")
            print(f"  - Multi-visit samples: {len(self.multi_visit_indices)}")
            print(f"  - Single-visit samples: {len(self.single_visit_indices)}")
            print(f"  - Total samples per replica: {self.num_samples}, Total size for epoch: {self.total_size}")

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        # --- 2. Shuffle indices within each group for the new epoch ---
        if self.shuffle:
            multi_visit_shuffled = [self.multi_visit_indices[i] for i in
                                    torch.randperm(len(self.multi_visit_indices), generator=g)]
            single_visit_shuffled = [self.single_visit_indices[i] for i in
                                     torch.randperm(len(self.single_visit_indices), generator=g)]
        else:
            multi_visit_shuffled = list(self.multi_visit_indices)
            single_visit_shuffled = list(self.single_visit_indices)

        # --- 3. Create a combined list of indices, prioritizing multi-visit batches ---
        global_batch_size = self.batch_size * self.num_replicas

        num_full_multi_visit_batches = len(multi_visit_shuffled) // global_batch_size

        # Start with full batches of only multi-visit samples
        epoch_indices = multi_visit_shuffled[:num_full_multi_visit_batches * global_batch_size]

        # Combine remaining multi-visit samples with all single-visit samples
        remaining_indices = multi_visit_shuffled[
                                num_full_multi_visit_batches * global_batch_size:] + single_visit_shuffled

        # Shuffle the combined remainder to mix them up
        if self.shuffle:
            remaining_shuffled = [remaining_indices[i] for i in torch.randperm(len(remaining_indices), generator=g)]
        else:
            remaining_shuffled = remaining_indices

        epoch_indices.extend(remaining_shuffled)

        # --- 4. Truncate to total_size to handle drop_last=True ---
        effective_epoch_indices = epoch_indices[:self.total_size]

        # --- 5. Distribute using snake pairing ---
        my_rank_indices_this_epoch: List[int] = []

        for i_global_step in range(0, self.total_size, global_batch_size):
            global_chunk_indices = effective_epoch_indices[i_global_step: i_global_step + global_batch_size]
            if not global_chunk_indices: continue

            # Sort this chunk by pre-calculated length
            global_chunk_indices.sort(key=lambda idx: self.local_idx_to_len[idx], reverse=True)

            indices_for_ranks_this_step: List[List[int]] = [[] for _ in range(self.num_replicas)]

            for i_item, local_idx in enumerate(global_chunk_indices):
                row_num = i_item // self.num_replicas
                col_num = i_item % self.num_replicas

                assigned_rank = col_num if row_num % 2 == 0 else self.num_replicas - 1 - col_num

                if len(indices_for_ranks_this_step[assigned_rank]) < self.batch_size:
                    indices_for_ranks_this_step[assigned_rank].append(local_idx)

            my_rank_indices_this_epoch.extend(indices_for_ranks_this_step[self.rank])

        # --- 6. Final Verification and Return ---
        if len(my_rank_indices_this_epoch) != self.num_samples:
            if self.rank == 0:
                print(
                    f"CRITICAL SAMPLER WARNING: Expected {self.num_samples} indices, but got {len(my_rank_indices_this_epoch)}.")
            # Emergency padding/truncating to prevent hangs
            if len(my_rank_indices_this_epoch) > self.num_samples:
                my_rank_indices_this_epoch = my_rank_indices_this_epoch[:self.num_samples]
            else:
                padding_needed = self.num_samples - len(my_rank_indices_this_epoch)
                if my_rank_indices_this_epoch:
                    my_rank_indices_this_epoch.extend(
                        (my_rank_indices_this_epoch * (padding_needed // len(my_rank_indices_this_epoch) + 1))[
                            :padding_needed])
                else:
                    my_rank_indices_this_epoch.extend([0] * padding_needed)

        return iter(my_rank_indices_this_epoch)

    def __len__(self) -> int:
        return self.num_samples
