# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import datetime
import math
import random
from collections import defaultdict
from typing import List, Set, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from temporal import (
    _calendar_sort_key,
    _decode_calendar_features,
    _encode_calendar_features,
    _minute_bucket_minutes,
)


def _build_modality_ranges_from_offsets(cumulative_offsets, vocab_size):
    """Build deterministic inclusive token bounds from cumulative modality offsets.

    Adjacent modalities intentionally share their boundary token ID. The paired
    modality indicator disambiguates that token in the serialized data.
    """
    if not cumulative_offsets:
        raise ValueError("At least one cumulative modality offset is required.")
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive.")
    ordered_offsets = sorted(
        cumulative_offsets.items(),
        key=lambda item: (item[1], item[0]),
    )
    ranges = {
        modality: (start, next_start)
        for (modality, start), (_, next_start) in zip(
            ordered_offsets[:-1], ordered_offsets[1:]
        )
    }
    last_modality, last_start = ordered_offsets[-1]
    ranges[last_modality] = (last_start, vocab_size - 1)
    return ranges


def worker_init(worker_id):
    """Seed Python and NumPy in a DataLoader worker."""
    worker_seed = (torch.initial_seed() + worker_id) % 2 ** 32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def collate_sequences(batch, modality_padding_value):
    """Pad variable-length subject rows to the longest row in this batch."""
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    tokens, continuous_tokens, modalities, time_expanded, index = zip(*batch)
    return (
        pad_sequence(tokens, batch_first=True, padding_value=0),
        pad_sequence(continuous_tokens, batch_first=True, padding_value=0),
        pad_sequence(
            modalities,
            batch_first=True,
            padding_value=modality_padding_value,
        ),
        pad_sequence(time_expanded, batch_first=True, padding_value=0),
        torch.as_tensor(index),
    )


class CustomDataset(Dataset):
    """
    A PyTorch Dataset implementation that manages multi-modal, time-indexed sequences for training
    a generative model. Each sample in this dataset consists of tokens (categorical or binned
    continuous values) along with their associated modality labels and time-based metadata.

    This dataset also provides various optional data augmentations, including random token removal,
    random block removal, mix-up within identical time blocks, and noise injection. Such augmentations
    help regularize the model and improve robustness, especially when dealing with high-dimensional
    time-series and clinical or biological data.

    Args:
        tokens (Tensor):
            A 2D tensor of shape [num_samples, seq_len], representing tokenized discrete events
            (e.g., glucose measurements, diet entries) across each sample (patient, user, etc.).
            Each integer within a row corresponds to a particular binned or categorical token.

        continuous_tokens (Tensor):
            A 2D tensor of shape [num_samples, seq_len], holding continuous values corresponding
            to each token. For modalities that are binned (e.g., glucose in mg/dL), this can be
            the original continuous measurement. For categorical tokens, it may store the same
            integer or zeros.

        bins (dict):
            A mapping from modality name (str) to a list of bin edges (list of floats). Typically
            used for continuous modalities where each bin edge describes a range that was tokenized
            into discrete steps.

        modalities (Tensor):
            A 2D tensor of shape [num_samples, seq_len], indicating the modality index for each token.
            Each element corresponds to one modality (e.g., 0 for glucose, 1 for a dietary record, etc.).
            A special modality value is reserved for padding.

        time_expanded (Tensor):
            A 3D tensor of shape [num_samples, seq_len, num_time_features], storing time-related features
            (e.g., minute, hour, day of the week, etc.) for each token position.

        base_value_per_modality (dict):
            A dictionary mapping each modality ID to its maximum local token ID.
            Cumulative offsets place modalities in the shared vocabulary; adjacent
            modalities can share an endpoint that the modality indicator disambiguates.

        cum_base_value_per_modality (dict):
            A dictionary that maps modality name to the cumulative base offset, i.e., the starting token index
            of that modality in the overall vocabulary. Similar to `base_value_per_modality` but often used for
            direct indexing or range checks.

        modality_name_to_number (dict):
            A dictionary mapping each modality name (str) to an integer modality ID. For example, "glucose"
            might map to 0, "diet" to 1, etc.

        number_to_modality_name (dict):
            The inverse mapping of `modality_name_to_number`. This dictionary goes from integer ID back to
            the modality name.

        vals_per_modality (dict):
            A dictionary mapping each modality name (str) to a list of valid discrete token values (list of int)
            for that modality. For continuous modalities, these correspond to binned values for categorical
            modalities, these are category token IDs.

        vocab_size (int):
            The overall size of the discrete vocabulary across all modalities. The dataset ensures tokens
            do not exceed this range.

        temporal_vocab_size (list or tuple):
            A list specifying the vocabulary sizes or range for each of the time-based features (e.g.,
            day_of_week, hour, minute, etc.). The total number of time features is the length of this list.

        time_dim_order (list of str):
            Describes the ordering of time features within the `time_expanded` tensor (e.g.,
            ["day_of_week", "hour", "minute", "month", "year", "day_of_month", "sleep"]).

        number_of_modalities (int):
            The total count of different modalities. Used to set special padding or mask values
            in the dataset.

        range_per_modality_num (dict):
            A mapping from modality index (int) to an inclusive
            ``(min_value, max_value)`` token ID range in the global vocabulary.

        cat_cols (list of str):
            A list of modality names that are strictly categorical (i.e., not binned numeric values).
            Augmentations for these modalities may differ from continuous ones.

        index (list of int):
            A list that stores some form of unique ID (e.g., patient ID, record ID) for each sample.
            Useful for tracking or splitting sets (train/test).

        augmentation_chance (float, default=0.5):
            Probability of applying random noise augmentation (e.g., shifting continuous tokens
            within certain constraints) to a sample.

        augmentation_rate (float, default=0.5):
            Proportion of tokens within a modality to alter when the noise augmentation triggers.

        random_removal_rate (float, default=0.5):
            Fraction of tokens to remove randomly if random removal is triggered.

        random_removal_chance (float, default=0.5):
            Probability of removing random tokens in a sample.

        random_block_removal_rate (float, default=0.5):
            When random block removal is triggered, this fraction indicates how large the removed
            block is (relative to the total sequence length).

        random_block_removal_chance (float, default=0.5):
            Probability of removing one or more blocks of consecutive tokens in a sample.

        random_block_removal_number (int, default=2):
            Approximate number of blocks to remove if random block removal is triggered.

        mix_up_identical_time_blocks_chance (float, default=0.5):
            Probability to shuffle or permute tokens that occur within identical time spans
            (e.g., multiple events at the exact same minute).

        rna_mod_num (int):
            The integer ID for the "rna_gene" modality. Used in specialized logic for skipping
            or limiting certain augmentations on high-dimensional blocks.

        micro_mod_num (int):
            The integer ID for the "microbiome_species" modality, similarly used for augmentation
            skipping logic (e.g., these modalities can be extremely sparse or large).

    Attributes:
        tokens (Tensor):
            Internal reference to the input `tokens`.
        continuous_tokens (Tensor):
            Internal reference to the input `continuous_tokens`.
        bins (dict):
            Reference to bin-edge definitions per continuous modality.
        modalities (Tensor):
            Reference to the modality indicators for each token.
        time_expanded (Tensor):
            Reference to the time-based features for each token.
        base_value_per_modality (dict):
            See constructor argument.
        cum_base_value_per_modality (dict):
            See constructor argument.
        modality_name_to_number (dict):
            See constructor argument.
        number_to_modality_name (dict):
            See constructor argument.
        vals_per_modality (dict):
            See constructor argument.
        vocab_size (int):
            See constructor argument.
        temporal_vocab_size (list):
            See constructor argument.
        time_dim_order (list of str):
            See constructor argument.
        number_of_modalities (int):
            See constructor argument.
        range_per_modality_num (dict):
            See constructor argument.
        cat_cols (list of str):
            See constructor argument.
        index (list of int):
            Reference to sample indices/IDs.
        augmentation_chance (float):
            Probability for noise augmentation (constructor arg).
        augmentation_rate (float):
            Proportion of tokens to alter with noise.
        random_removal_rate (float):
            Fraction of tokens to randomly remove if triggered.
        random_removal_chance (float):
            Probability of random removal happening.
        random_block_removal_rate (float):
            Fraction of sequence to remove in a block if triggered.
        random_block_removal_chance (float):
            Probability of block removal happening.
        random_block_removal_number (int):
            Number of blocks to remove if block removal is triggered.
        mix_up_identical_time_blocks_chance (float):
            Probability to mix/shuffle tokens within identical time blocks.
        rna_mod_num (int):
            Modality ID for "rna_gene".
        micro_mod_num (int):
            Modality ID for "microbiome_species".
        mask_modality_val (int):
            Computed value representing the padding modality in the dataset.

    Methods:
        __len__():
            Returns the total number of samples in the dataset.

        __getitem__(idx, augment=True):
            Retrieves a single sample (tokens, continuous_tokens, modalities, time_expanded, index).
            If `augment` is True, applies the random augmentations described below.

            Augmentations performed (conditionally triggered by random probabilities):
              - Noise Injection: For certain continuous modalities, randomly perturbs token values.
              - Random Token Removal: Drops a fraction of tokens, then pads back.
              - Random Block Removal: Drops contiguous blocks of tokens, then pads back.
              - Mix Up Identical Time Blocks: Within a time block, permutes the token order.
              - (Optional) Additional custom logic like removing certain segments or adjusting
                to handle specific domain constraints.

    Note:
        - Augmentations are only applied if `augment` is set to True in `__getitem__`. This
          behavior is typically controlled in the DataLoader or the train/test splitting logic
          (i.e., applying augmentations in training but not in validation/test).
        - Padding positions use the declared ``number_of_modalities`` value
          (``mask_modality_val``), which lets training and evaluation skip them.
        - The dataset design is tailored to time-series modalities with heterogeneous features.
          For simpler use cases, certain augmentations and logic can be disabled by setting
          their probabilities to zero.
    """

    def __init__(self,
                 tokens,
                 continuous_tokens,
                 bins,
                 modalities,
                 time_expanded,
                 base_value_per_modality,
                 cum_base_value_per_modality,
                 modality_name_to_number,
                 number_to_modality_name,
                 vals_per_modality,
                 vocab_size,
                 temporal_vocab_size,
                 time_dim_order,
                 number_of_modalities,
                 range_per_modality_num,
                 cat_cols,
                 index,
                 modality_abundance,
                 mod2bininfo,
                 diet_modality_names,
                 visit_marking,
                 augmentation_chance=0.5,
                 augmentation_rate=0.1,
                 random_removal_rate=0.1,
                 random_removal_chance=0.1,
                 random_block_removal_rate=0.1,
                 random_block_removal_chance=0.1,
                 random_block_removal_number=5,
                 mix_up_identical_time_blocks_chance=0.1,
                 rna_mod_num=0,
                 micro_mod_num=0,
                 augment_all=True,
                 config=None,
                 sequence_starts=None,
                 sequence_lengths=None,
                 ):

        # if config.get("use_dedicated_sink_token", False):  # Add to your OmegaConf
        #     sink_token_tensor = torch.ones_like(tokens[:, 0]) * vocab_size
        #     sink_token_tensor = sink_token_tensor.unsqueeze(0)
        #     tokens = torch.cat((sink_token_tensor.T, tokens), dim=1)

        self.SINK_TOKEN_ID_TOKEN = vocab_size

        self.tokens = tokens
        self.continuous_tokens = continuous_tokens
        if (sequence_starts is None) != (sequence_lengths is None):
            raise ValueError(
                "sequence_starts and sequence_lengths must be provided together."
            )
        self.sequence_starts = sequence_starts
        self.sequence_lengths = sequence_lengths
        self.is_ragged = sequence_starts is not None
        if self.is_ragged:
            if len(sequence_starts) != len(sequence_lengths):
                raise ValueError(
                    "sequence_starts and sequence_lengths must have equal lengths."
                )
            if len(sequence_starts) != len(index):
                raise ValueError(
                    "Ragged sequence metadata must contain one row per participant."
                )
        self.bins = bins
        self.modalities = modalities
        self.time_expanded = time_expanded
        self.base_value_per_modality = base_value_per_modality
        self.cum_base_value_per_modality = cum_base_value_per_modality
        self.modality_name_to_number = modality_name_to_number
        self.number_to_modality_name = number_to_modality_name
        self.vals_per_modality = vals_per_modality
        self.vocab_size = vocab_size
        self.temporal_vocab_size = temporal_vocab_size
        self.time_dim_order = time_dim_order
        self.number_of_modalities = number_of_modalities
        self.range_per_modality_num = range_per_modality_num
        self.cat_cols = cat_cols
        self.index = index
        self.augmentation_chance = augmentation_chance
        self.modality_ranges = range_per_modality_num
        self.augmentation_rate = augmentation_rate
        self.random_removal_rate = random_removal_rate
        self.random_removal_chance = random_removal_chance
        self.random_block_removal_rate = random_block_removal_rate
        self.random_block_removal_chance = random_block_removal_chance
        self.random_block_removal_number = random_block_removal_number
        self.mix_up_identical_time_blocks_chance = mix_up_identical_time_blocks_chance
        self.random_modality_subset_chance = config.random_modality_subset_chance
        self.random_modality_exclusion_chance = config.random_modality_exclusion_chance
        self.chance_to_remove_time_series_data = config.chance_to_remove_time_series_data

        self.rna_mod_num = rna_mod_num
        self.micro_mod_num = micro_mod_num
        self.augment_all = augment_all
        self.modality_abundance = modality_abundance
        self.mod2bininfo = mod2bininfo
        self.diet_modality_names = diet_modality_names
        self.visit_marking = visit_marking

        self.config = config

        self.mask_modality_val = number_of_modalities

    def __len__(self):
        return len(self.sequence_starts) if self.is_ragged else len(self.tokens)


    def augment_noise_new(self, modalities, tokens, continuous_tokens):
        """
        Augment the token and continuous token sequences by adding noise.
        For selected continuous events, perturb the discrete token inside its
        modality and sample a matching value around the resulting bin midpoint.
        """
        for modality_name, modality_code in self.modality_name_to_number.items():
            # Each modality range includes both endpoints.
            min_val, max_val = self.modality_ranges[modality_code]
            bin_edges = self.bins.get(modality_name)
            # Bin metadata gives numeric modalities their exact token endpoints.
            if bin_edges is not None:
                min_val = self.cum_base_value_per_modality[modality_code]
                max_val = min_val + len(bin_edges) - 2
            # Find tokens in the sequence that belong to this modality.
            indices = (modalities == modality_code)

            # Only augment if there are some tokens and the modality is continuous (i.e. not in cat_cols)
            if indices.sum() > 0 and modality_name not in self.cat_cols:
                # Compute the number of tokens to change (a fraction of the non-padded tokens)
                modality_positions = torch.where(indices)[0]
                num_changes = int(len(modality_positions) * self.augmentation_rate)
                if num_changes == 0:
                    continue
                selected_positions = torch.randperm(
                    len(modality_positions), device=modality_positions.device
                )[:num_changes]
                change_indices = modality_positions[selected_positions]
                # Add discrete noise with amplitude 1 or 2.
                val = 1 if torch.rand(1).item() > 0.33 else 2
                noise = torch.randint(
                    -val,
                    val + 1,
                    (num_changes,),
                    device=tokens.device,
                )
                # Clamp to the modality's inclusive token endpoints.
                tokens[change_indices] = torch.clamp(
                    tokens[change_indices].to(dtype=noise.dtype) + noise,
                    min_val,
                    max_val,
                ).to(dtype=tokens.dtype)
                if bin_edges is None:
                    continue

                bin_edges_tensor = torch.as_tensor(
                    bin_edges,
                    device=continuous_tokens.device,
                    dtype=continuous_tokens.dtype,
                )
                base_val = self.cum_base_value_per_modality[modality_code]
                num_bins = len(bin_edges) - 1
                rel_bins = tokens[change_indices].long() - base_val
                valid = (rel_bins >= 0) & (rel_bins < num_bins)
                selected = change_indices[valid]
                rel_bins = rel_bins[valid]
                left = bin_edges_tensor[rel_bins]
                right = bin_edges_tensor[rel_bins + 1]
                midpoint = (left + right) / 2.0
                sampled = torch.normal(mean=midpoint, std=(right - left) / 6.0)
                continuous_tokens[selected] = torch.clamp(
                    sampled, min=left, max=right
                )

        return tokens, continuous_tokens

    def _filter_and_pad(
            self,
            tokens: torch.Tensor,
            continuous_tokens: torch.Tensor,
            modalities: torch.Tensor,
            time_expanded: torch.Tensor,
            keep_mask: torch.Tensor,
            original_length: int,
            continuous_padding_value: Union[int, float] = 0,
            skip_padding_when_unchanged: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply an existing keep mask and restore the caller's target length."""
        tokens_filtered = tokens[keep_mask]
        continuous_tokens_filtered = continuous_tokens[keep_mask]
        modalities_filtered = modalities[keep_mask]
        time_expanded_filtered = time_expanded[keep_mask]

        pad_len = original_length - len(tokens_filtered)
        if skip_padding_when_unchanged and pad_len == 0:
            return (
                tokens_filtered,
                continuous_tokens_filtered,
                modalities_filtered,
                time_expanded_filtered,
            )

        tokens_padded = F.pad(tokens_filtered, (0, pad_len), mode='constant', value=0)
        continuous_tokens_padded = F.pad(
            continuous_tokens_filtered,
            (0, pad_len),
            mode='constant',
            value=continuous_padding_value,
        )
        modalities_padded = F.pad(
            modalities_filtered,
            (0, pad_len),
            mode='constant',
            value=self.mask_modality_val,
        )
        time_expanded_padded = F.pad(
            time_expanded_filtered,
            (0, 0, 0, pad_len),
            mode='constant',
            value=0,
        )

        return tokens_padded, continuous_tokens_padded, modalities_padded, time_expanded_padded

    def remove_random_tokens_and_pad(self, tokens, continuous_tokens, modalities, time_expanded):

        """
        Randomly removes a subset of tokens from the sequence and pads the remaining tokens back to the original length.

        This augmentation technique helps improve model robustness by simulating missing or sparse data scenarios.
        It selectively removes a percentage of tokens based on the `random_removal_rate` and ensures that the
        sequence length remains consistent by padding with appropriate default values.

        Args:
            tokens (Tensor):
                A 1D tensor of shape `[seq_len]` containing the tokenized sequence. Each element represents a discrete token.

            continuous_tokens (Tensor):
                A 1D tensor of shape `[seq_len]` containing continuous values corresponding to each token. These values are used
                for modalities that represent continuous measurements.

            modalities (Tensor):
                A 1D tensor of shape `[seq_len]` indicating the modality index for each token. This tensor is used to identify
                which tokens belong to which modality.

            time_expanded (Tensor):
                A 2D tensor of shape `[seq_len, num_time_features]` containing time-related information for each token, such as
                timestamp or temporal attributes.

        Returns:
            Tuple[Tensor, Tensor, Tensor, Tensor]:
                - tokens (Tensor): The augmented token sequence, padded to the original length with a default token value (e.g., 0).
                - continuous_tokens (Tensor): The augmented continuous values, padded with zeros.
                - modalities (Tensor): The augmented modality indices, padded with a designated padding value (`self.mask_modality_val`).
                - time_expanded (Tensor): The augmented time information, padded with zeros.

        Notes:
            - The number of tokens to remove is calculated as a fraction (`random_removal_rate`) of the total tokens.
            - Padding ensures that all returned tensors maintain the original sequence length, which is essential for batch processing.
            - The input row length determines the amount of padding restored.
        """

        # Find indices of tokens to remove
        num_to_remove = max(1, int(len(tokens) * self.random_removal_rate))
        indices_to_remove = torch.randperm(len(tokens), device=tokens.device)[:num_to_remove]

        # make sure the there is no false on self.visit_marking in modalities
        idx_of_visits = torch.where(modalities == self.visit_marking)[0]
        if len(idx_of_visits) > 0:
            indices_to_remove = indices_to_remove[~torch.isin(indices_to_remove, idx_of_visits)]

        # Create masks to keep the tokens that are not removed
        keep_mask = torch.ones(len(tokens), dtype=torch.bool)
        keep_mask[indices_to_remove] = False

        # Padding the sequences back to original length
        original_length = len(tokens)
        return self._filter_and_pad(
            tokens,
            continuous_tokens,
            modalities,
            time_expanded,
            keep_mask,
            original_length,
        )

    def remove_random_token_block_and_pad(self, tokens, continuous_tokens, modalities, time_expanded):
        """
        Remove #self.random_block_removal_number random blocks of tokens and pad the sequence back to the original length.
        Size of blocks is determined by self.random_block_removal_chance
        :param tokens: The token sequence tensor
        :param continuous_tokens : The continuous token sequence tensor
        :param modalities: The modalities tensor associated with the tokens
        :param time_expanded: The time information tensor corresponding to each token
        :return: Updated tensors of tokens, modalities, and time_expanded, padded back to the original length
        """
        # Step 1: Determine original length
        original_length = len(tokens)

        # num is a rand integer around self.random_block_removal_number
        num = torch.randint(self.random_block_removal_number - 3, self.random_block_removal_number + 3, (1,))

        # Step 2: Define the number of blocks to remove
        num_blocks_to_remove = min(num, original_length)
        num_blocks_to_remove = max(num_blocks_to_remove, 1)

        # Step 3: Randomly select block start positions and block sizes
        block_starts = torch.randperm(original_length, device=tokens.device)[:num_blocks_to_remove]
        block_starts.sort()  # Sort block starts to remove them in order

        # set rate as a float from self.random_block_removal_rate - 15% to self.random_block_removal_rate + 15%
        perct = self.random_block_removal_rate * 0.01
        # nor rate to be between self.random_block_removal_rate - rate and self.random_block_removal_rate + rate
        rate = torch.rand(1) * (2 * perct) + self.random_block_removal_rate - perct

        # To define block size, we will use self.random_block_removal_rate to determine the size of each block
        block_sizes = [int(rate * original_length)] * num_blocks_to_remove

        # Create a mask to keep the tokens that are not in the selected blocks
        keep_mask = torch.ones(len(tokens), dtype=torch.bool)

        for start, block_size in zip(block_starts, block_sizes):
            end = min(start + block_size, original_length)
            keep_mask[start:end] = False

        # Protect visit markings from removal
        visit_positions = (modalities == self.visit_marking)
        keep_mask[visit_positions] = True

        return self._filter_and_pad(
            tokens,
            continuous_tokens,
            modalities,
            time_expanded,
            keep_mask,
            original_length,
        )

    def mixup_relevant_time_blocks_vectorized(self, tokens, continuous_tokens, modalities, time_expanded):
        # Save originals (optional)
        # original_tokens = tokens.clone()
        # original_continuous_tokens = continuous_tokens.clone()
        # original_modalities = modalities.clone()
        # original_time_expanded = time_expanded.clone()

        # --- indices for time features
        day_of_week_idx = 0
        hour_idx = 1
        minute_idx = 2
        month_idx = 3
        year_idx = 4
        day_of_month_idx = 5
        sleep_idx = 6

        # --- 1. Precompute a lookup table for relevant modality IDs ---
        max_mod_id = self.number_of_modalities + 1  # include the pad modality if needed
        relevant_suffixes = [
            "_BloodTestsLoader",
            "_ItamarSleepLoader",
            "_BodyMeasuresLoader",
            "_ECGTextLoader",
            "_ABILoader",
            "_UltrasoundLoader",
            "_DEXALoader",
            "_RetinaScanLoader",
            "_questionires",
            "_gait",
        ]
        rel_lookup = torch.zeros(max_mod_id, dtype=torch.bool, device=modalities.device)
        for mod_id in range(max_mod_id):
            mod_name = self.number_to_modality_name.get(mod_id, "")
            if any(mod_name.endswith(sfx) for sfx in relevant_suffixes):
                rel_lookup[mod_id] = True

        # --- 2. Create a vectorized “relevant mask” for the sequence ---
        # modalities is assumed to be a 1D tensor of shape [L]
        relevant_mask = rel_lookup[modalities]  # shape: [L]

        # --- 3. Determine where time changes occur ---
        # Extract the “month” (index 3) and “year” (index 4)
        years = time_expanded[:, year_idx]  # shape [L]
        months = time_expanded[:, month_idx]  # shape [L]
        month_diff = torch.abs(months[1:] - months[:-1])
        # Flag change if year changes OR the same-year month difference is greater than 1.
        time_change = (years[1:] != years[:-1]) | (month_diff > 1)
        # add false at the end
        time_change = torch.cat([time_change, torch.tensor([False], device=time_expanded.device)])

        # --- 4. Process only the relevant tokens ---
        # Find indices where tokens are relevant.
        rel_indices = torch.nonzero(relevant_mask).squeeze(1)  # shape: [R]
        if rel_indices.numel() == 0:
            # Nothing to mix if no tokens are relevant.
            return tokens, continuous_tokens, modalities, time_expanded

        # create a mask which is true when time_change is false, AND when relevant_mask is true
        final_mask = ~time_change & relevant_mask
        if not final_mask.any():
            return tokens, continuous_tokens, modalities, time_expanded

        # --- 5. Merge adjacent blocks if they are "close" ---
        # Instead of looping over final_mask with a Python loop, we do it vectorized.
        # final_mask is a 1D Boolean tensor of shape [L]
        # Convert to int (0/1) so we can take differences:
        mask_int = final_mask.int()  # 0 for False, 1 for True
        # Compute differences between adjacent entries:
        diff = mask_int[1:] - mask_int[:-1]  # shape [L-1]
        # A value of 1 indicates a transition from False -> True, so a block starts at that position (offset by 1)
        starts = torch.nonzero(diff == 1, as_tuple=False).squeeze(1) + 1
        # A value of -1 indicates a transition from True -> False, so a block ends at that index.
        ends = torch.nonzero(diff == -1, as_tuple=False).squeeze(1) + 1

        # If the very first element is True, then a block starts at 0.
        if mask_int[0] == 1:
            starts = torch.cat([torch.tensor([0], device=mask_int.device), starts])
        # If the last element is True, then that block extends to L.
        if mask_int[-1] == 1:
            ends = torch.cat([ends, torch.tensor([len(mask_int)], device=mask_int.device)])

        # Now, combine starts and ends into a tensor of shape [num_blocks, 2]
        groups_tensor = torch.stack([starts, ends], dim=1)  # each row is (start, end)
        if groups_tensor.shape[0] == 0:
            return tokens, continuous_tokens, modalities, time_expanded

        # --- 5.2. Merge adjacent groups if gap <= 1 ---
        # Compute gap between adjacent groups:
        if groups_tensor.shape[0] > 1:
            gaps = groups_tensor[1:, 0] - groups_tensor[:-1, 1]
            # Define a binary indicator: 1 when gap > 1 (i.e. not merge), 0 otherwise.
            merge_break = (gaps > 1).int()
            # Create group ids by cumulative sum.
            group_ids = torch.cat([torch.tensor([0], device=groups_tensor.device), merge_break]).cumsum(dim=0)
            # Now, for each unique group id, merge the groups.
            merged_groups = []
            for uid in torch.unique(group_ids):
                indices = (group_ids == uid).nonzero(as_tuple=True)[0]
                sub_groups = groups_tensor[indices]
                merged_start = sub_groups[:, 0].min().item()
                merged_end = sub_groups[:, 1].max().item()
                merged_groups.append((merged_start, merged_end))
        else:
            merged_groups = [tuple(groups_tensor[0].tolist())]

        # --- 6. For each valid group (of length > 5), randomly permute the tokens at those positions ---
        for start, end in merged_groups:
            if end - start > 5:
                # Create permutation for tokens whose original indices are between start and end.
                perm = torch.randperm(end - start, device=tokens.device) + start
                tokens[start:end] = tokens[perm]
                continuous_tokens[start:end] = continuous_tokens[perm]
                modalities[start:end] = modalities[perm]
                # Optionally, permute the time entries.
                # (If you want to preserve internal consistency of the time info,
                # you might decide not to shuffle time here we mix with 50% chance.)
                if torch.rand(1).item() > 0.5:
                    time_expanded[start:end] = time_expanded[perm]

        # --- 7. Return the updated tensors ---
        # Note: Tokens that were not relevant (not in any group) were never altered.
        return tokens, continuous_tokens, modalities, time_expanded

    def random_modality_subset_and_pad(
            self,
            tokens: torch.Tensor,
            continuous_tokens: torch.Tensor,
            modalities: torch.Tensor,
            time_expanded: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Randomly selects a subset of modality IDs and keeps only tokens from that
        subset, along with visit markers. Old padding and tokens from all other
        modalities are discarded before the sequence is padded back to its
        original length.

        Steps:
          1) Determine how many modalities to keep (via self.random_modality_subset_fraction).
          2) Randomly select that many modality IDs from the full range [0..(num_modalities-1)].
          3) Keep tokens belonging to the chosen modalities and all visit markers.
          4) Apply the mask, then re-pad the tokens/continuous/modalities/time_expanded
             to the original sequence length.
          5) Return the modified (tokens, continuous_tokens, modalities, time_expanded).

        Args:
            tokens (torch.Tensor):
                Shape [seq_len]. Integer token IDs.
            continuous_tokens (torch.Tensor):
                Shape [seq_len]. Continuous values (if applicable).
            modalities (torch.Tensor):
                Shape [seq_len]. Modality IDs for each token.
            time_expanded (torch.Tensor):
                Shape [seq_len, num_time_features]. Time-related features.

        Returns:
            (tokens, continuous_tokens, modalities, time_expanded) each re-padded to the
            original length after keeping only the chosen modalities and visit markers.
        """

        original_length = len(tokens)

        # 1) Decide how many modalities to keep
        #    For example, self.random_modality_subset_fraction = 0.5 keeps half
        num_to_keep = int(self.number_of_modalities * self.config.random_modality_subset_fraction)
        if num_to_keep < 1:
            # At least keep 1
            num_to_keep = 1
        elif num_to_keep > self.number_of_modalities:
            num_to_keep = self.number_of_modalities

        # 2) Randomly select a subset of modality IDs from the entire possible set
        #    (0..(number_of_modalities - 1)).  We skip the 'mask_modality_val' itself.
        all_possible_mods = list(range(self.number_of_modalities))
        # remove the padding modality from that list if needed:
        if self.mask_modality_val in all_possible_mods:
            all_possible_mods.remove(self.mask_modality_val)
            # also remove the visit marking modality
        if self.visit_marking in all_possible_mods:
            all_possible_mods.remove(self.visit_marking)
        num_to_keep = min(num_to_keep, len(all_possible_mods))
        if not all_possible_mods:
            return tokens, continuous_tokens, modalities, time_expanded

        # Choose among the retained subset-selection branches.
        hpp_glucose_modalities = (
            "GlucoseValue",
            "bt__glucose_BloodTestsLoader",
            "bt__hba1c_BloodTestsLoader",
        )
        if torch.rand(1).item() < self.config.chance_to_chose_romoval_of_modalities_at_dist:
            # Sample modalities to keep from their abundance distribution.
            modality_abundance_number_as_key = {self.modality_name_to_number[k]: v for k, v in
                                                self.modality_abundance.items()}

            # remove the padding modality and the visit marking modality
            if self.mask_modality_val in modality_abundance_number_as_key:
                modality_abundance_number_as_key.pop(self.mask_modality_val)
            if self.visit_marking in modality_abundance_number_as_key:
                modality_abundance_number_as_key.pop(self.visit_marking)

            distribution_of_modalities = [modality_abundance_number_as_key.get(i, 0) for i in
                                          range(self.number_of_modalities)]

            distribution_of_modalities = np.array(distribution_of_modalities)
            if distribution_of_modalities.sum() == 0:
                distribution_of_modalities[all_possible_mods] = 1
            distribution_of_modalities = distribution_of_modalities / distribution_of_modalities.sum()
            # Add a little noise to the normalized abundance distribution.
            distribution_of_modalities = distribution_of_modalities + np.abs(np.random.normal(0, 0.01,
                                                                                              size=distribution_of_modalities.shape))
            distribution_of_modalities = distribution_of_modalities / distribution_of_modalities.sum()

            # make sure distribution_of_modalities is non negative
            if np.any(distribution_of_modalities < 0):
                raise ValueError("Distribution of modalities contains negative values.")

            # Sample unique, non-padding, non-visit modality IDs.
            eligible_distribution = distribution_of_modalities[all_possible_mods]
            eligible_distribution = eligible_distribution / eligible_distribution.sum()
            chosen_mods = np.random.choice(
                all_possible_mods,
                num_to_keep,
                replace=False,
                p=eligible_distribution,
            )
            # Randomly choose 'num_to_keep' from this list
        elif torch.rand(1).item() < 0.1 and all(
                mod in self.modality_name_to_number for mod in hpp_glucose_modalities):
            # keep only CGMValue, sleep_event, diet_tokens, and bt__glucose, and bt__hba1c
            chosen_mods = [self.modality_name_to_number[mod] for mod in hpp_glucose_modalities]
            if torch.rand(1).item() < 0.5 and "sleep_event" in self.modality_name_to_number:
                chosen_mods.append(self.modality_name_to_number["sleep_event"])
            if torch.rand(1).item() < 0.5:
                for mod in self.diet_modality_names:
                    if mod in self.modality_name_to_number:
                        chosen_mods.append(self.modality_name_to_number[mod])
        elif torch.rand(1).item() < 0.9 and "GlucoseValue" in self.modality_name_to_number:
            # Keep GlucoseValue, with optional sleep and diet modalities.
            chosen_mod_sub_names = ["GlucoseValue"]
            chosen_mods = [self.modality_name_to_number[mod] for mod in chosen_mod_sub_names]
            if torch.rand(1).item() < 0.5 and "sleep_event" in self.modality_name_to_number:
                chosen_mods.append(self.modality_name_to_number["sleep_event"])
            if torch.rand(1).item() < 0.5:
                for mod in self.diet_modality_names:
                    if mod in self.modality_name_to_number:
                        chosen_mods.append(self.modality_name_to_number[mod])
        else:
            chosen_mods = random.sample(all_possible_mods, num_to_keep)

        # Normalize the selected IDs to a NumPy array.
        if isinstance(chosen_mods, list):
            chosen_mods = np.array(chosen_mods)

        # Visit markers are preserved separately, and old padding is always discarded.
        if self.visit_marking in chosen_mods:
            chosen_mods = chosen_mods[chosen_mods != self.visit_marking]
        if self.mask_modality_val in chosen_mods:
            chosen_mods = chosen_mods[chosen_mods != self.mask_modality_val]

        # 3) Keep only chosen modalities plus visit markers.
        keep_mask = (modalities == self.visit_marking)
        for m in chosen_mods:
            keep_mask |= (modalities == m)

        return self._filter_and_pad(
            tokens,
            continuous_tokens,
            modalities,
            time_expanded,
            keep_mask,
            original_length,
        )

    def random_modality_exclusion_and_pad(
            self,
            tokens: torch.Tensor,
            continuous_tokens: torch.Tensor,
            modalities: torch.Tensor,
            time_expanded: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Randomly selects a fraction of real modalities to exclude. Tokens from
        those modalities are removed, while other real modalities and visit
        markers are kept. Old padding is discarded before the sequence is padded
        back to its original length.

        Steps:
          1) Determine how many modalities to exclude, e.g. 10% of all possible
             modality IDs.
          2) Randomly select that many modality IDs.
          3) Remove tokens whose modality is in the exclusion set, while
             preserving visit markers and discarding old padding.
          4) Apply the mask, then re-pad (tokens, continuous_tokens, modalities,
             time_expanded) to the original sequence length.
          5) Return the modified versions.

        Args:
            tokens (torch.Tensor):
                shape [seq_len]. The discrete token IDs.
            continuous_tokens (torch.Tensor):
                shape [seq_len]. Continuous values for each token.
            modalities (torch.Tensor):
                shape [seq_len]. Modality IDs for each token.
            time_expanded (torch.Tensor):
                shape [seq_len, time_dim]. Time features for each token.

        Returns:
            (tokens, continuous_tokens, modalities, time_expanded) each re-padded
            to the original length after excluding the chosen modalities.
        """

        original_length = tokens.shape[0]

        # 1) Decide how many modalities to exclude.
        exclusion_fraction = 0.1
        num_to_exclude = int(self.number_of_modalities * exclusion_fraction)
        if num_to_exclude < 1:
            num_to_exclude = 1
        elif num_to_exclude > self.number_of_modalities - 1:
            num_to_exclude = self.number_of_modalities - 1

        # 2) Randomly select real modality IDs, excluding visit and padding IDs.
        all_possible_mods = list(range(self.number_of_modalities))
        if self.mask_modality_val in all_possible_mods:
            all_possible_mods.remove(self.mask_modality_val)
        if self.visit_marking in all_possible_mods:
            all_possible_mods.remove(self.visit_marking)

        if num_to_exclude > len(all_possible_mods):
            num_to_exclude = len(all_possible_mods)

        excluded_mods = random.sample(all_possible_mods, num_to_exclude)

        # 3) Keep all non-padding tokens except those from excluded modalities.
        keep_mask = (modalities != self.mask_modality_val)
        for m in excluded_mods:
            keep_mask &= (modalities != m)

        return self._filter_and_pad(
            tokens,
            continuous_tokens,
            modalities,
            time_expanded,
            keep_mask,
            original_length,
        )

    def remove_time_series_data(
            self,
            tokens: torch.Tensor,
            continuous_tokens: torch.Tensor,
            modalities: torch.Tensor,
            time_expanded: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Remove time series data from the input tensors based on modality names/suffixes.
        Modalities to remove: GlucoseValue, sleep_event, diet_tokens, _apple_google, _species, _gene, _questionires.

        Args:
            tokens (torch.Tensor): 1D tensor of token IDs.
            continuous_tokens (torch.Tensor): 1D tensor of corresponding continuous values.
            modalities (torch.Tensor): 1D tensor of modality IDs.
            time_expanded (torch.Tensor): 2D tensor of time features [seq_len, num_features].

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                The filtered and re-padded tensors (tokens, continuous_tokens, modalities, time_expanded).
        """
        original_length = len(tokens)
        if original_length == 0:  # Handle empty input case
            return tokens, continuous_tokens, modalities, time_expanded

        # 1. Define the modalities/patterns to remove
        exact_names_to_remove: Set[str] = {"GlucoseValue", "sleep_event"}
        # Use the diet names list provided in the context/init
        diet_names_to_remove: Set[str] = set(self.diet_modality_names) if hasattr(self,
                                                                                  'diet_modality_names') else set()
        suffixes_to_remove: List[str] = ["_apple_google", "_species", "_gene", "_questionires"]

        # 2. Collect the integer IDs of modalities to remove
        modalities_numbers_to_remove: Set[int] = set()
        for mod_name, mod_num in self.modality_name_to_number.items():
            remove_this = False
            # Check exact names
            if mod_name in exact_names_to_remove:
                remove_this = True
            # Check diet names
            elif mod_name in diet_names_to_remove:
                remove_this = True
            # Check suffixes
            else:
                for suffix in suffixes_to_remove:
                    if mod_name.endswith(suffix):
                        remove_this = True
                        break  # No need to check other suffixes for this name

            if remove_this:
                modalities_numbers_to_remove.add(mod_num)

        # 3. Create the keep mask (True for tokens we want to keep)
        keep_mask = torch.ones_like(modalities, dtype=torch.bool)
        for mod_num_to_remove in modalities_numbers_to_remove:
            keep_mask[modalities == mod_num_to_remove] = False

        # Ensure we don't accidentally remove padding itself if it was somehow included
        # (though padding should ideally not match any real modality number)
        if self.mask_modality_val in modalities_numbers_to_remove:
            print(
                f"Warning: Padding value {self.mask_modality_val} was marked for removal. Overriding to keep padding.")
            keep_mask[modalities == self.mask_modality_val] = True  # Explicitly keep padding

        tokens_padded, continuous_tokens_padded, modalities_padded, time_expanded_padded = \
            self._filter_and_pad(
                tokens,
                continuous_tokens,
                modalities,
                time_expanded,
                keep_mask,
                original_length,
                continuous_padding_value=0.0,
                skip_padding_when_unchanged=True,
            )

        # Ensure output shapes match original input length
        assert tokens_padded.shape[0] == original_length
        assert continuous_tokens_padded.shape[0] == original_length
        assert modalities_padded.shape[0] == original_length
        assert time_expanded_padded.shape[0] == original_length

        return tokens_padded, continuous_tokens_padded, modalities_padded, time_expanded_padded

    def remove_logging_segments(self, tokens, modalities, time_expanded):
        """
        Remove segments where modality != 0 (diet segments) as an augmentation technique
        :param tokens:
        :param modalities:
        :param time_expanded:
        :return:
        """
        # Find segments where modality != 0 (diet segments)
        pass
        return tokens, modalities, time_expanded

    def get_subject(self, idx, augment=False):
        """Return one subject, limiting ragged MEDS rows to the model context."""
        # print idx and fabric rank
        # if there is such a var fabric
        # if "fabric" in globals():
        #     original_print(f"rank: {fabric.global_rank}, idx: {idx}", flush=True)
        if self.is_ragged:
            start = int(self.sequence_starts[idx])
            length = int(self.sequence_lengths[idx])
            configured_length = getattr(
                getattr(self, 'config', None), 'max_seq_length', length)
            stop = start + min(length, int(configured_length))
            tokens = self.tokens[start:stop]
            continuous_tokens = self.continuous_tokens[start:stop]
            modalities = self.modalities[start:stop]
            time_expanded = self.time_expanded[start:stop]
        else:
            tokens = self.tokens[idx]
            continuous_tokens = self.continuous_tokens[idx]
            modalities = self.modalities[idx]
            time_expanded = self.time_expanded[idx]
        # The tokenizer stores modality IDs compactly as int16, while embedding
        # and indexed-lookup operations require int32 or int64 IDs.
        modalities = modalities.int()
        index = self.index[idx]
        augment = augment and self.augment_all
        if augment:
            tokens = tokens.clone()
            continuous_tokens = continuous_tokens.clone()
            modalities = modalities.clone()
            time_expanded = time_expanded.clone()
            if torch.rand(1) < self.augmentation_chance:
                tokens, continuous_tokens = self.augment_noise_new(modalities,
                                                                   tokens,
                                                                   continuous_tokens)

            if torch.rand(1) < self.random_removal_chance:
                tokens, continuous_tokens, modalities, time_expanded = self.remove_random_tokens_and_pad(tokens,
                                                                                                         continuous_tokens,
                                                                                                         modalities,
                                                                                                         time_expanded)
            if torch.rand(1) < self.random_block_removal_chance:
                tokens, continuous_tokens, modalities, time_expanded = self.remove_random_token_block_and_pad(tokens,
                                                                                                              continuous_tokens,
                                                                                                              modalities,
                                                                                                              time_expanded)
            if torch.rand(1) < self.mix_up_identical_time_blocks_chance:
                tokens, continuous_tokens, modalities, time_expanded = self.mixup_relevant_time_blocks_vectorized(
                    tokens,
                    continuous_tokens,
                    modalities,
                    time_expanded)
            if torch.rand(1) < self.random_modality_subset_chance:
                tokens, continuous_tokens, modalities, time_expanded = self.random_modality_subset_and_pad(tokens,
                                                                                                           continuous_tokens,
                                                                                                           modalities,
                                                                                                           time_expanded)

            if torch.rand(1) < self.random_modality_exclusion_chance:
                tokens, continuous_tokens, modalities, time_expanded = self.random_modality_exclusion_and_pad(tokens,
                                                                                                              continuous_tokens,
                                                                                                              modalities,
                                                                                                              time_expanded)
            if torch.rand(1) < self.chance_to_remove_time_series_data:
                tokens, continuous_tokens, modalities, time_expanded = self.remove_time_series_data(tokens,
                                                                                                    continuous_tokens,
                                                                                                    modalities,
                                                                                                    time_expanded)

        return tokens, continuous_tokens, modalities, time_expanded, index

    def __getitem__(self, idx, augment=True):
        return self.get_subject(idx, augment=augment)

    @staticmethod
    def augment_with_synthetic_interpolation(
            self,
            K=1,
            relevant_loader_suffixes=(
                    "BloodTestsLoader",
                    "BodyMeasuresLoader",
                    "ItamarSleepLoader",
                    "UltrasoundLoader",
                    "DEXALoader",
                    "ECGTextLoader",
                    "ABILoader",
                    "NightingaleLoader",
                    "questionires",
            ),
            synthetic_token_tensor_name="is_synthetic"
    ):
        """
        Augment this dataset by inserting linearly interpolated synthetic points
        between each pair of appearances of certain low-frequency modalities.

        Specifically:
          1. Identify events in each sample that belong to a "relevant" modality
             (e.g., "BodyMeasuresLoader"). List these events in ascending time.
          2. For every consecutive pair of events (E_i, E_{i+1}) in that modality,
             insert up to K distinct, evenly-spaced synthetic points in time between them:
               - Continuous interpolation => real_value => nearest bin => synthetic token.
               - Time interpolation => calendar-aware interpolation at the artifact's
                 minute resolution.
               - Mark these new points with `is_synthetic=1`.
          3. Merge these synthetic events with the original row's real events (`is_synthetic=0`),
             then sort everything by ascending time. In case of tie, real events come first.
          4. Re-pad rows to a new max length. Add a new tensor `self.is_synthetic`
             marking each final position (1 if synthetic, 0 if original).

        **Permanent**: Overwrites `self.tokens`, `self.modalities`, `self.continuous_tokens`,
        `self.time_expanded`, and creates `self.is_synthetic`.

        Args:
            K (int): Number of synthetic points to insert between each consecutive
                     pair of relevant-modality events. Default=1.
            relevant_loader_suffixes (tuple of str): Which modality suffixes are
                considered "relevant" for interpolation.
            synthetic_token_tensor_name (str): Name for the new tensor that marks
                synthetic vs. original tokens. Defaults to "is_synthetic".
        """

        if self.is_ragged:
            raise ValueError(
                "Synthetic interpolation is not supported for ragged datasets."
            )

        # ----------------------------------------------------------
        # 0) Identify relevant modalities & do a bin-info length check
        # ----------------------------------------------------------
        relevant_modality_nums = set()
        for mod_name, mod_num in self.modality_name_to_number.items():
            if any(mod_name.endswith(suffix) for suffix in relevant_loader_suffixes):
                relevant_modality_nums.add(mod_num)

        # Quick consistency check: for these relevant modalities, ensure
        # we have len(token_indices) == len(bin_midpoints).
        # If mismatch, raise an error or skip them.
        to_remove = []
        for mod_name, mod_num in self.modality_name_to_number.items():
            if mod_num in relevant_modality_nums:
                if mod_name not in self.mod2bininfo:
                    print(f"WARNING: {mod_name:50} is relevant but missing from self.mod2bininfo. Skipping.")
                    to_remove.append(mod_num)
                    continue
                token_indices, bin_midpoints = self.mod2bininfo[mod_name]
                if len(token_indices) != len(bin_midpoints):
                    print(
                        f"WARNING: Modality {mod_name:50} has mismatch "
                        f"({len(token_indices)} token indices vs. {len(bin_midpoints)} bin midpoints). "
                        f"Skipping interpolation for this modality."
                    )
                    to_remove.append(mod_num)

        # remove them from the relevant set if mismatched
        for r in to_remove:
            if r in relevant_modality_nums:
                relevant_modality_nums.remove(r)

        # Helper: map real continuous => nearest binned token
        # def real_value_to_token(mod_name, real_val):
        #     """Convert real_val => nearest bin token for modality = mod_name."""
        #     if mod_name not in self.mod2bininfo:
        #         # fallback
        #         return 0
        #     token_indices, bin_midpoints = self.mod2bininfo[mod_name]
        #     # If you prefer to clamp, you can do so here
        #     diffs = [abs(real_val - m) for m in bin_midpoints]
        #     best_idx = diffs.index(min(diffs))  # in range [0..len(bin_midpoints)-1]
        #     return token_indices[best_idx]

        def real_value_to_token(mod_name, real_val):
            """Convert real_val => nearest bin token for modality = mod_name."""
            if mod_name not in self.mod2bininfo:
                # fallback
                return 0
            token_indices, bin_midpoints = self.mod2bininfo[mod_name]
            # Clamp the real_val to be within the bin midpoints range
            min_val = min(bin_midpoints)
            max_val = max(bin_midpoints)
            real_val = max(min(real_val, max_val), min_val)
            # Compute differences and return the corresponding token
            diffs = [abs(real_val - m) for m in bin_midpoints]
            best_idx = diffs.index(min(diffs))  # in range [0..len(bin_midpoints)-1]
            return token_indices[best_idx]

        # We'll gather new data for each row here
        num_samples = len(self.tokens)

        augmented_tokens = []
        augmented_cont = []
        augmented_mods = []
        augmented_time = []
        augmented_is_syn = []  # 1 if synthetic, 0 if original

        mask_val = self.mask_modality_val
        time_dim = self.time_expanded.shape[-1]
        device = self.tokens.device
        calendar_year_origin = int(self.config.calendar_year_origin)
        minute_bucket_seconds = (
            _minute_bucket_minutes(self.time_dim_order, self.temporal_vocab_size) * 60
        )

        # ----------------------------------------------------------
        # 1) Process each sample (row)
        # ----------------------------------------------------------
        for i in range(num_samples):
            # Original row
            row_tokens = self.tokens[i]
            row_conts = self.continuous_tokens[i]
            row_mods = self.modalities[i]
            row_time = self.time_expanded[i]

            # Strip padded
            nonpad_mask = (row_mods != mask_val)
            row_tokens = row_tokens[nonpad_mask].tolist()
            row_conts = row_conts[nonpad_mask].tolist()
            row_mods = row_mods[nonpad_mask].tolist()
            row_time = row_time[nonpad_mask].cpu().numpy()  # shape [N, time_dim]

            n_events = len(row_tokens)
            if n_events < 2:
                # trivial
                augmented_tokens.append(row_tokens)
                augmented_cont.append(row_conts)
                augmented_mods.append(row_mods)
                augmented_time.append(row_time)
                augmented_is_syn.append([0] * n_events)
                continue

            # Build list-of-events: (time_vec, token, cont, mod, is_syn=0)
            events = []
            for ev_idx in range(n_events):
                t_arr = row_time[ev_idx]  # shape [time_dim]
                tk = row_tokens[ev_idx]
                cc = row_conts[ev_idx]
                mm = row_mods[ev_idx]
                events.append((t_arr, tk, cc, mm, 0))

            # For each relevant mod, find consecutive pairs in ascending time
            synthetic_events = []
            mod2indices = defaultdict(list)
            for idx_e, (t_, tk_, c_, m_, syn_) in enumerate(events):
                if m_ in relevant_modality_nums:
                    mod2indices[m_].append(idx_e)

            # Insert new points
            for m_ in mod2indices:
                idx_list = mod2indices[m_]
                if len(idx_list) < 2:
                    continue
                # Sort by ascending time
                idx_list_sorted = sorted(
                    idx_list,
                    key=lambda ix: _calendar_sort_key(events[ix][0], self.time_dim_order),
                )
                for pair_i in range(len(idx_list_sorted) - 1):
                    iA = idx_list_sorted[pair_i]
                    iB = idx_list_sorted[pair_i + 1]
                    tA, tokA, cA, mmA, _ = events[iA]
                    tB, tokB, cB, mmB, _ = events[iB]
                    if mmA != mmB:
                        continue  # mismatch is unlikely but check
                    mod_name = self.number_to_modality_name[mmA]

                    start_time = _decode_calendar_features(
                        tA,
                        self.time_dim_order,
                        self.temporal_vocab_size,
                        calendar_year_origin,
                    )
                    end_time = _decode_calendar_features(
                        tB,
                        self.time_dim_order,
                        self.temporal_vocab_size,
                        calendar_year_origin,
                    )
                    if end_time <= start_time:
                        continue

                    total_steps = int((end_time - start_time).total_seconds() // minute_bucket_seconds)
                    if total_steps <= 1:
                        continue

                    candidate_offsets = []
                    for k_i in range(1, K + 1):
                        offset = math.floor((total_steps * k_i) / (K + 1) + 0.5)
                        if 0 < offset < total_steps:
                            candidate_offsets.append(offset)

                    # Insert distinct interior timestamps at the stored temporal resolution.
                    for offset in sorted(set(candidate_offsets)):
                        frac = offset / total_steps
                        new_calendar_time = start_time + datetime.timedelta(
                            seconds=offset * minute_bucket_seconds
                        )
                        sleep_idx = self.time_dim_order.index('sleep')
                        sleep_value = tA[sleep_idx] if 2 * offset <= total_steps else tB[sleep_idx]
                        new_t = _encode_calendar_features(
                            new_calendar_time,
                            sleep_value,
                            self.time_dim_order,
                            self.temporal_vocab_size,
                            calendar_year_origin,
                        )

                        # Continuous interpolation
                        new_c = cA + frac * (cB - cA)
                        # get discrete token
                        new_tk = real_value_to_token(mod_name, new_c)

                        # Mark synthetic=1
                        synthetic_events.append((
                            new_t,
                            new_tk,
                            new_c,
                            mmA,
                            1
                        ))

            # Merge synthetic with original, then sort
            all_events = events + synthetic_events

            # stable sort key => sort by time, then real(0) < synthetic(1)
            def sort_key(ev):
                t_arr, _, _, _, is_syn = ev
                return _calendar_sort_key(t_arr, self.time_dim_order) + (is_syn,)

            all_events.sort(key=sort_key)

            # Convert to final lists
            new_tokens_row = []
            new_cont_row = []
            new_mods_row = []
            new_times_row = []
            new_syns_row = []

            for (tA, tkA, cA, mA, synA) in all_events:
                new_tokens_row.append(tkA)
                new_cont_row.append(cA)
                new_mods_row.append(mA)
                new_times_row.append(tA)
                new_syns_row.append(synA)

            augmented_tokens.append(new_tokens_row)
            augmented_cont.append(new_cont_row)
            augmented_mods.append(new_mods_row)
            augmented_time.append(np.array(new_times_row, dtype=np.int64))
            augmented_is_syn.append(new_syns_row)

        # ----------------------------------------------------------
        # 2) Re-pad rows to the new max length
        # ----------------------------------------------------------
        max_len = max(len(seq) for seq in augmented_tokens)
        num_samples = len(augmented_tokens)
        time_dim = self.time_expanded.shape[-1]

        new_tokens_tensor = torch.full((num_samples, max_len), 0,
                                       dtype=self.tokens.dtype, device=device)
        new_cont_tensor = torch.full((num_samples, max_len), 0.0,
                                     dtype=self.continuous_tokens.dtype, device=device)
        new_mods_tensor = torch.full((num_samples, max_len), self.mask_modality_val,
                                     dtype=self.modalities.dtype, device=device)
        new_time_tensor = torch.zeros((num_samples, max_len, time_dim),
                                      dtype=self.time_expanded.dtype, device=device)
        new_synthetic_tensor = torch.zeros((num_samples, max_len),
                                           dtype=torch.int32, device=device)

        for i in range(num_samples):
            seq_len = len(augmented_tokens[i])
            new_tokens_tensor[i, :seq_len] = torch.tensor(augmented_tokens[i],
                                                          dtype=new_tokens_tensor.dtype, device=device)
            new_cont_tensor[i, :seq_len] = torch.tensor(augmented_cont[i],
                                                        dtype=new_cont_tensor.dtype, device=device)
            new_mods_tensor[i, :seq_len] = torch.tensor(augmented_mods[i],
                                                        dtype=new_mods_tensor.dtype, device=device)

            t_arr = torch.tensor(augmented_time[i], dtype=new_time_tensor.dtype, device=device)
            new_time_tensor[i, :seq_len, :] = t_arr

            syn_arr = torch.tensor(augmented_is_syn[i], dtype=new_synthetic_tensor.dtype, device=device)
            new_synthetic_tensor[i, :seq_len] = syn_arr

        # ----------------------------------------------------------
        # 3) Overwrite dataset tensors + store the is_synthetic
        # ----------------------------------------------------------
        self.tokens = new_tokens_tensor
        self.continuous_tokens = new_cont_tensor
        self.modalities = new_mods_tensor
        self.time_expanded = new_time_tensor

        setattr(self, synthetic_token_tensor_name, new_synthetic_tensor)

        # If you track max_seq_length in self.config, update
        if hasattr(self, "config") and hasattr(self.config, "max_seq_length"):
            print(f"old max_seq_length: {self.config.max_seq_length}")
            print(f"new max_seq_length: {max_len}")
            if max_len > self.config.max_seq_length:
                self.config.max_seq_length = max_len
        return self.config.max_seq_length
