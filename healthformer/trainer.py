# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Composition root and initialization for the HealthFormer trainer."""

from runtime import log_metrics

import datetime
import io
import json
import random
import time

import numpy as np
import psutil
import torch
from omegaconf import OmegaConf

from dataset import CustomDataset, _build_modality_ranges_from_offsets
from model import MultiModalTransformer
from runtime import original_print, print_rank_zero as print
from trainer_checkpointing import TrainerCheckpointingMixin
from healthformer_meds.targets import resolve_context_only_token_ids
from trainer_data import RAGGED_ARTIFACT_SCHEMA, TrainerDataMixin, _load_correlation_mask
from trainer_evaluation import TrainerEvaluationMixin
from trainer_longitudinal import TrainerLongitudinalMixin
from trainer_training import TrainerTrainingMixin


class Trainer(
        TrainerDataMixin,
        TrainerEvaluationMixin,
        TrainerLongitudinalMixin,
        TrainerTrainingMixin,
        TrainerCheckpointingMixin,
):
    TRAIN_CURSOR_CHECKPOINT_VERSION = 3
    ACCUMULATION_CHECKPOINT_VERSION = 1

    @staticmethod
    def _validate_accumulate_grad_batches(value) -> int:
        """Return a valid microbatch accumulation count."""
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError("accumulate_grad_batches must be an integer greater than or equal to 1.")
        value = int(value)
        if value < 1:
            raise ValueError("accumulate_grad_batches must be greater than or equal to 1.")
        return value

    @staticmethod
    def _optimizer_steps_per_epoch(total_batches: int, accumulation: int) -> int:
        """Return the number of optimizer updates, including a short epoch tail."""
        if isinstance(total_batches, (bool, np.bool_)) or not isinstance(total_batches, (int, np.integer)):
            raise TypeError("total_batches must be a non-negative integer.")
        total_batches = int(total_batches)
        if total_batches < 0:
            raise ValueError("total_batches must be non-negative.")
        accumulation = Trainer._validate_accumulate_grad_batches(accumulation)
        return (total_batches + accumulation - 1) // accumulation

    @staticmethod
    def _validate_distributed_elis_sync_configuration(config, world_size: int):
        """Require unused-parameter discovery when ELIS can add branch-only gradients."""
        elis_active = (
            float(config.Elis_augmentation_prob) > 0
            and float(config.elis_loss_weight) > 0
        )
        if int(world_size) > 1 and elis_active and not bool(config.find_unused_parameters):
            raise ValueError(
                "Distributed ELIS training requires find_unused_parameters=True so "
                "ELIS-only gradients are synchronized at the standard boundary backward."
            )

    def __init__(self, config, fabric, augment_all=True, time_=time.time()):

        self.augment_all = augment_all

        # take time when we start
        self.start_time = time_

        self.fabric = fabric

        self.config = OmegaConf.create(config)
        self.data_stats_only = bool(self.config.data_stats_only)
        self.autocast_dtype = torch.bfloat16
        self.config.accumulate_grad_batches = self._validate_accumulate_grad_batches(
            self.config.accumulate_grad_batches
        )
        self._validate_distributed_elis_sync_configuration(
            self.config,
            self.fabric.world_size,
        )
        self.pending_microbatches = 0
        self.pending_window_loss = 0.0

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_acc_top1 = 0
        self.best_val_acc_top5 = 0
        self.best_val_acc_top10 = 0

        self.best_tracked_metrics = {}

        print(f"RAM usage before datasets init: {psutil.virtual_memory().percent}")
        data = self._load_training_artifact()
        self._validate_training_artifact(data)
        self.config.context_only_token_ids = resolve_context_only_token_ids(data,self.config)
        self.is_ragged = data.get('artifact_schema') == RAGGED_ARTIFACT_SCHEMA
        if 'calendar_year_origin' in data:
            self.config.calendar_year_origin = int(data['calendar_year_origin'])

        # print the data keys names
        for key in data.keys():
            print(key)

        print(f"Number of samples in the dataset: {len(data['index'])}!\n" * 11)

        # get number of all non_padding tokens
        padding_val = data['number_of_modalities']
        if self.is_ragged:
            num_non_padding_tokens = data['modalities'].numel()
            seq_lens = data['sequence_lengths']
        else:
            num_non_padding_tokens = (data['modalities'] != padding_val).sum().item()
            seq_lens = (data['modalities'] != padding_val).sum(dim=1)
        print(f"Number of non-padding tokens: {num_non_padding_tokens}")
        # pretty number for print
        num_non_padding_tokens = f"{num_non_padding_tokens:,}"


        # quick description of our data:
        # tokens: tensor of shape [num_samples, max_seq_length], where each row is a person, each entry in the row is an event
        # in the person's life. The events are tokenized, and the tokens are the same for all people.
        # continuous_tokens: tensor of shape [num_samples, max_seq_length], the un-tokenized version of the tokens (in actual
        # continuous values, with meaning)
        # modalities: tensor of shape [num_samples, max_seq_length], where each row is a person, each entry in the row is the modality
        # of the event in the person's life. The modalities are tokenized, and the tokens are the same for all people.
        # time_expanded: tensor of shape [num_samples, max_seq_length, 7], where each row is a person, each entry in the row is
        # the time of the event in the person's life. The time is expanded to 7 values:
        # 0 - day of week
        # 1 - hour
        # 2 - minute
        # 3 - month
        # 4 - year
        # 5 - day of month
        # 6 - sleep - 1 if the person was asleep at the time of the event, 0 otherwise
        # base_value_per_modality: dict, where the key is the modality name, and the value is the base value of the modality
        # cum_base_value_per_modality: dict, where the key is the modality name, and the value is the cumulative base value of the modality
        # modality_name_to_number: dict, where the key is the modality name, and the value is the modality number
        # number_to_modality_name: dict, where the key is the modality number, and the value is the modality name
        # vals_per_modality: dict, where the key is the modality name, and the value is the values of the modality
        # vocab_size: int, the size of the vocabulary
        # temporal_vocab_size: feature vocabulary sizes, including reserved masking IDs
        # time_dim_order: list of 7 strings, the order of the time features in the time_expanded tensor
        # number_of_modalities: int, the number of modalities
        # cat_cols: list of strings, the names of the categorical columns
        # nutritional_cols: list of strings naming nutritional columns
        # index: list of ints, the index of the samples in the original dataset (pid's)
        # bins: dict of continuous modalities to their bins edges (for the tokenization).
        # so the key is the modality name, and the value is a list of the bin edges

        self.padded_tokens_tensor = data['tokens']
        self.padded_modality_indicators_tensor = data['modalities']
        self.padded_time_expanded_tensor = (
            data['time_expanded'] if self.is_ragged else data['time_expanded'].int()
        )
        self.base_value_per_modality, self.cum_base_value_per_modality \
            = data['base_value_per_modality'], data['cum_base_value_per_modality']
        self.modality_name_to_number, self.number_to_modality_name, self.vals_per_modality \
            = data['modality_name_to_number'], data['number_to_modality_name'], data['vals_per_modality']
        self.vocab_size, self.temporal_vocab_size, self.time_dim_order \
            = data['vocab_size'], data['temporal_vocab_size'], data['time_dim_order']
        self.number_of_modalities = data['number_of_modalities']
        self.cat_cols = data['cat_cols']
        self.medication_order_categories = data.get('medication_order_categories', {})

        self.year_idx = self.time_dim_order.index('year')

        self.continuous_tokens = data['continuous_tokens']
        self.bins = data['bins']
        self.index = data['index']
        self.subject_splits = list(data['split']) if 'split' in data else None
        self.sequence_starts = data.get('sequence_starts')
        self.sequence_lengths = data.get('sequence_lengths')
        # Statistics-only runs report stored lengths; training caps them to the model context.
        if self.is_ragged and not self.data_stats_only:
            self.sequence_lengths = self.sequence_lengths.clamp(
                max=int(self.config.max_seq_length)
            )

        # Preserve the original local-run sample cap as an explicit portable setting.
        max_samples = self.config.get('max_samples')
        if max_samples is not None and not self.data_stats_only:
            clipped_len = int(max_samples)
            if self.is_ragged:
                clipped_len = min(clipped_len, len(self.index))
                event_stop = (
                    int(self.sequence_starts[clipped_len - 1] + self.sequence_lengths[clipped_len - 1])
                    if clipped_len else 0
                )
                self.sequence_starts = self.sequence_starts[:clipped_len]
                self.sequence_lengths = self.sequence_lengths[:clipped_len]
            else:
                event_stop = clipped_len
            self.padded_tokens_tensor = self.padded_tokens_tensor[:event_stop]
            self.padded_modality_indicators_tensor = self.padded_modality_indicators_tensor[:event_stop]
            self.padded_time_expanded_tensor = self.padded_time_expanded_tensor[:event_stop]
            self.continuous_tokens = self.continuous_tokens[:event_stop]
            self.index = self.index[:clipped_len]
            if self.subject_splits is not None:
                self.subject_splits = self.subject_splits[:clipped_len]

            print(f"Clipped data to {clipped_len} samples for testing purposes.\n" * 20)

        # assert all are the same length
        event_lengths = {
            len(self.padded_tokens_tensor), len(self.padded_modality_indicators_tensor),
            len(self.padded_time_expanded_tensor), len(self.continuous_tokens),
        }
        assert len(event_lengths) == 1, "Serialized event fields have mismatched lengths."
        if self.is_ragged:
            assert len(self.sequence_starts) == len(self.sequence_lengths) == len(self.index)
        else:
            assert len(self.padded_tokens_tensor) == len(self.index)
        if self.subject_splits is not None and len(self.subject_splits) != len(self.index):
            raise ValueError(
                "Training artifact field 'split' became misaligned while clipping samples."
            )


        self.diet_modality_names = [
            "Alcohol, ethyl", "Cholesterol", "Calcium, Ca", "Iron, Fe", "weight", "Energy", "Vitamin K", "Starch",
            "Fatty acids, total polyunsaturated", "Carbohydrate, by difference", "Vitamin B-12", "Sucrose",
            "Fructose", "Fatty acids, total trans", "Fatty acids, total saturated",
            "Fatty acids, total monounsaturated", "Vitamin A, IU", "Fatty acids, total trans-polyenoic",
            "Galactose", "Glucose", "Protein", "Vitamin D (D2 + D3)",
            "Fatty acids, total trans-monoenoic", "Maltose", "Vitamin C, total ascorbic acid",
            "Sugars, Total", "Caffeine", "Vitamin E (alpha-tocopherol)", "Lactose", "Total lipid (fat)",
            "Fiber, total dietary", "Sodium, Na", "Vitamin A, RAE", "Water", "Vitamin B-6"
        ]

        # check is there are any modality names which end with '_DietLoging', if so, add to self.diet_modality_names that suffix
        diet_suffix = False
        for mod_name in self.modality_name_to_number.keys():
            if mod_name.endswith('_DietLoging'):
                diet_suffix = True
                print(f"Found diet modality name with suffix '_DietLoging': {mod_name}")
                break

        if diet_suffix:
            # add the suffix to the diet modality names
            self.diet_modality_names = [f"{mod_name}_DietLoging" for mod_name in self.diet_modality_names]


        if self.config.remove_mods_for_now is None:
            remove_mods_for_now = []
        else:
            remove_mods_for_now = self.config.remove_mods_for_now

        if isinstance(remove_mods_for_now, str):
            try:
                remove_mods_for_now = json.loads(remove_mods_for_now)
            except json.JSONDecodeError as exc:
                raise ValueError("remove_mods_for_now is not in valid JSON format.") from exc
        remove_mods_for_now = list(remove_mods_for_now)
        if self.is_ragged and remove_mods_for_now:
            raise ValueError("remove_mods_for_now is not supported for ragged MEDS artifacts.")
        removal_substrings = [name for name in remove_mods_for_now if name != "diet_tokens"]
        if "diet_tokens" in remove_mods_for_now:
            removal_substrings += self.diet_modality_names
        if remove_mods_for_now and all(
                any(substr in mod_name for substr in removal_substrings)
                for mod_name in self.modality_name_to_number):
            raise ValueError("remove_mods_for_now would remove every modality in the artifact.")

        # remove the modalities in that list if oci
        if not self.is_ragged and not self.data_stats_only:
            if self.fabric.global_rank == 0:
                # print(f"Removing the following modalities from the dataset: {self.config.remove_mods_for_now}")

                # Convert string to list using json.loads instead of eval for safety and speed.
                if isinstance(remove_mods_for_now, str):
                    try:
                        remove_mods_for_now = json.loads(remove_mods_for_now)
                    except json.JSONDecodeError:
                        raise ValueError("remove_mods_for_now is not in valid JSON format.")

                # Ensure it's a list
                remove_mods_for_now = list(remove_mods_for_now)

                # if diet is a modality - remove it, and replace it with the diet modalities
                if "diet_tokens" in remove_mods_for_now:
                    remove_mods_for_now.remove("diet_tokens")
                    for diet_mod in self.diet_modality_names:
                        if diet_mod not in remove_mods_for_now:
                            remove_mods_for_now.append(diet_mod)

                # make it unique
                remove_mods_for_now = list(set(remove_mods_for_now))

                for mod_name in remove_mods_for_now:
                    # print(f"Will remove any modality containing: {mod_name}")
                    pass

                print(f"..\n" * 3)
                M = self.padded_modality_indicators_tensor  # shape: (batch_size, seq_len)
                batch_size = M.size(0)
                print(f"Batch size: {batch_size}")
                print("Number of unique modalities before filtering:", len(M.unique()))
                print(
                    " Number of non masked tokens: "
                    f"{M.numel() - (M == self.number_of_modalities).sum().item()}"
                )

                eligible_modalities = []
                # Correct the logic: if none of the removal substrings appear in the modality name, it’s eligible.
                for mod_name, mod_num in self.modality_name_to_number.items():
                    if not any(substr in mod_name for substr in remove_mods_for_now):
                        eligible_modalities.append(mod_num)
                    else:
                        # print(f"Removing {mod_name} from the dataset")
                        pass

                print(f"..\n" * 3)
                if eligible_modalities:
                    print("removing (vectorized)")
                    self._filter_modalities_and_repad(eligible_modalities)
                    M = self.padded_modality_indicators_tensor
                    print("Padding completed...")
                    print("Filtered tokens based on eligible modalities.")
                    print("New shapes:")
                    print(f"padded_tokens_tensor: {self.padded_tokens_tensor.shape}")
                    print(f"continuous_tokens: {self.continuous_tokens.shape}")
                    print(f"padded_modality_indicators_tensor: {self.padded_modality_indicators_tensor.shape}")
                    print(f"padded_time_expanded_tensor: {self.padded_time_expanded_tensor.shape}")
                    print(f"Unique modalities: {torch.unique(self.padded_modality_indicators_tensor).shape}")
                    print(
                        "Number of non masked tokens: "
                        f"{M.numel() - (M == self.number_of_modalities).sum().item()}"
                    )

            print("broadcasting")
            # now that we did it all in rank 0, we will broadcast it all other ranks
            self.padded_tokens_tensor = self.fabric.broadcast(self.padded_tokens_tensor, src=0)
            self.continuous_tokens = self.fabric.broadcast(self.continuous_tokens, src=0)
            self.padded_modality_indicators_tensor = self.fabric.broadcast(self.padded_modality_indicators_tensor,
                                                                           src=0)
            self.padded_time_expanded_tensor = self.fabric.broadcast(self.padded_time_expanded_tensor, src=0)
            print("broadcasted")
            # fabric barrier to ensure all ranks have the same data
            self.fabric.barrier()

        # fabric barrier to ensure all ranks have the same data
        print("pre barrier")
        self.fabric.barrier()
        print("pre barrier")

        # assert
        assert len(self.index) == len(set(self.index)), "Participant IDs must be unique."
        event_count = len(self.padded_tokens_tensor)
        assert event_count == len(self.padded_modality_indicators_tensor) == \
               len(self.padded_time_expanded_tensor) == len(self.continuous_tokens)
        if self.is_ragged:
            assert len(self.sequence_starts) == len(self.sequence_lengths) == len(self.index)
        else:
            assert event_count == len(self.index)

        self.fabric.barrier()

        self.mod2bininfo = {}
        for mod_name in self.bins.keys():
            bin_edges = self.bins[mod_name]  # length N+1
            bin_midpoints = [
                (bin_edges[i] + bin_edges[i + 1]) / 2.0
                for i in range(len(bin_edges) - 1)
            ]
            bin_midpoints = np.array(bin_midpoints, dtype=np.float32)

            if mod_name not in self.vals_per_modality:
                continue

            # Store absolute token IDs in the unified vocabulary.
            mod_num = self.modality_name_to_number[mod_name]
            token_indices = np.array(
                sorted(self.vals_per_modality[mod_name]), dtype=np.int64
            ) + self.cum_base_value_per_modality[mod_num]

            self.mod2bininfo[mod_name] = (token_indices, bin_midpoints)

        self.fabric.barrier()
        self.fabric.barrier()
        self.rna_mod_num = self.modality_name_to_number.get('rna_gene', -1)
        self.micro_mod_num = self.modality_name_to_number.get('microbiome_species', -1)
        self.fabric.barrier()
        # each modality name ends with _ModalityGroup
        # I want to print how many entries we have for each modality group
        # i.e - how many modalities in each group
        groups = {}
        for modality_name, vals in self.vals_per_modality.items():
            group = modality_name.split("_")[-1]
            if group not in groups:
                groups[group] = 0
            groups[group] += len(vals)
        for group, num in groups.items():
            print(f"Group {group}: {num} modalities")

        training_modality_counts = self._training_modality_counts(
            self.padded_modality_indicators_tensor,
            self.subject_splits,
            self.sequence_starts,
            self.sequence_lengths,
        )
        self.visit_marking = self._resolve_visit_marking(
            self.modality_name_to_number,
            training_modality_counts,
            self.config.get('visit_modality'),
        )
        if self.visit_marking < 0:
            print("No visit modality configured or inferred; visit-based features are inactive.")

        self.fabric.barrier()

        original_print(
            f"rank:{self.fabric.global_rank}  RAM usage after datasets init: {psutil.virtual_memory().percent}")
        self.fabric.barrier()

        indecies_with_more_than_1_year = []
        if self.visit_marking >= 0:
            for i in range(len(self.index)):
                if self.is_ragged:
                    start = int(self.sequence_starts[i])
                    stop = start + int(self.sequence_lengths[i])
                    row = self.padded_modality_indicators_tensor[start:stop]
                    year_row = self.padded_time_expanded_tensor[start:stop, self.year_idx]
                else:
                    row = self.padded_modality_indicators_tensor[i]
                    year_row = self.padded_time_expanded_tensor[i, :, self.year_idx]
                mask = row == self.visit_marking
                years = year_row[mask]
                if len(set(years.tolist())) >= 2:
                    assert mask.sum().item() >= 2
                    indecies_with_more_than_1_year.append(i)

        # First, still create the list of PIDs for use later in your code.
        self.indexes_with_more_than_1_visit = [self.index[i] for i in indecies_with_more_than_1_year]

        original_print(f"rank:{self.fabric.global_rank}  Assertion passed successfully.")

        print("Calculating training modality abundance...")
        self.modality_abundance = {}
        for modality, vals in self.vals_per_modality.items():
            mod_num = self.modality_name_to_number[modality]
            # Check if the mod_num exists in the counts (in case some modalities count as 0)
            if mod_num < len(training_modality_counts):
                count = training_modality_counts[mod_num].item()
            else:
                count = 0
            self.modality_abundance[modality] = count
            # log to local metrics
            log_metrics({f"Modality Abundance/{modality}": count})
            log_metrics({f"Random Chance/{modality}": 1 / len(vals)})
        # print in order of modality_abundance, from most abundant to least abundant
        self.modality_abundance = dict(
            sorted(self.modality_abundance.items(), key=lambda item: item[1], reverse=True))
        # print(self.modality_abundance)

        print("\n\n\n" + "-" * 100 + "\n\n\n")

        # sort the modality_abundance dict by values (most abundant first)
        self.modality_abundance = dict(sorted(self.modality_abundance.items(), key=lambda item: item[1], reverse=True))

        # print some stats in a nice way - like numbers of tokens, number of modalities, seq length, etc.

        print(f"Vocab size: {self.vocab_size}")
        print(f"Temporal vocab size: {self.temporal_vocab_size}")
        print(f"Number of modalities: {self.number_of_modalities}")
        print(f"Number of subjects: {len(self.index)}")
        sequence_length = (
            int(self.sequence_lengths.max()) if self.is_ragged
            else len(self.padded_tokens_tensor[0])
        )
        print("Sequence length: ", sequence_length)
        # another pront with the actual amount of non padded tokens
        mask_modality_val = self.number_of_modalities
        # count how many values in self.padded_modality_indicators_tensor are not mask_modality_val
        non_padded_tokens = (self.padded_modality_indicators_tensor.ne(mask_modality_val)).sum().item()

        print(f"\n\n\n\nNon padded tokens: {non_padded_tokens}\n\n\n\n")

        # calculate a new dict named self.range_per_modality
        # where the key is the modality number, and the value is the range of values for that modality
        # calculated from self.cum_base_value_per_modality

        self.range_per_modality_num = _build_modality_ranges_from_offsets(
            self.cum_base_value_per_modality,
            self.vocab_size,
        )
        print(f"RAM usage before datasets init: {psutil.virtual_memory().percent}")

        # Create an instance of the dataset
        self.dataset = CustomDataset(self.padded_tokens_tensor,
                                     self.continuous_tokens,
                                     self.bins,
                                     self.padded_modality_indicators_tensor,
                                     self.padded_time_expanded_tensor,
                                     self.base_value_per_modality,
                                     self.cum_base_value_per_modality,
                                     self.modality_name_to_number,
                                     self.number_to_modality_name,
                                     self.vals_per_modality,
                                     self.vocab_size,
                                     self.temporal_vocab_size,
                                     self.time_dim_order,
                                     self.number_of_modalities,
                                     self.range_per_modality_num,
                                     self.cat_cols,
                                     self.index,
                                     self.modality_abundance,
                                     self.mod2bininfo,
                                     self.diet_modality_names,
                                     self.visit_marking,
                                     augmentation_chance=self.config.augmentation_chance,
                                     augmentation_rate=self.config.augmentation_rate,
                                     random_removal_rate=self.config.random_removal_rate,
                                     random_removal_chance=self.config.random_removal_chance,
                                     random_block_removal_rate=self.config.random_block_removal_rate,
                                     random_block_removal_chance=self.config.random_block_removal_chance,
                                     random_block_removal_number=self.config.random_block_removal_number,
                                     mix_up_identical_time_blocks_chance=self.config.mix_up_identical_time_blocks_chance,
                                     rna_mod_num=self.rna_mod_num,
                                     micro_mod_num=self.micro_mod_num,
                                     augment_all=self.augment_all,
                                     config=self.config,
                                     sequence_starts=self.sequence_starts,
                                     sequence_lengths=self.sequence_lengths,
                                     )
        print(f"RAM usage after first dataset init: {psutil.virtual_memory().percent}")
        # print context len
        print(f"Context len: {sequence_length}")
        log_metrics({"misc/Context len": sequence_length}, )

        self.show_data_stats()

        if self.data_stats_only:
            print("Data statistics complete; skipping model construction and training.")
            return
        self._build_dataset_views(config)

        self.remove_aug_from_non_training()


        if self.is_ragged and self.config.synthetic_k > 0:
            raise ValueError(
                "synthetic_k is not supported for ragged MEDS artifacts."
            )
        if self.config.synthetic_k > 0 and self.augment_all:
            # do only on rank 0 and broadcast all
            if self.fabric.global_rank == 0:
                print(f"Using synthetic augmentation with K={self.config.synthetic_k}\n" * 10)
                time__ = datetime.datetime.now()
                # get amount of token we will train on (non-padded tokens)
                training_tokens_pre = (
                        self.train_dataset.dataset.tokens != self.train_dataset.dataset.mask_modality_val).sum().item()
                max_len_new = self.train_dataset.dataset.augment_with_synthetic_interpolation(
                    self.train_dataset.dataset,
                    K=self.config.synthetic_k)
                training_tokens_new = (
                        self.train_dataset.dataset.tokens != self.train_dataset.dataset.mask_modality_val).sum().item()
                # count synthetic tokens from self.train_dataset.dataset.is_synthetic
                synthetic_tokens = (self.train_dataset.dataset.is_synthetic == 1).sum().item()
                print(
                    f"time taken for synthetic augmentation (mins): {(datetime.datetime.now() - time__).seconds / 60}")
                print(
                    f"Training tokens before: {training_tokens_pre}, after: {training_tokens_new}, with {synthetic_tokens} synthetic tokens")

                print(f"previous max seq length: {self.config.max_seq_length}")
                self.config.max_seq_length = max_len_new
                print(f"New max seq length: {self.config.max_seq_length}")

            # broadcast the dataset and the new max seq length
            self.train_dataset = self.fabric.broadcast(self.train_dataset, 0)
            self.config.max_seq_length = self.fabric.broadcast(self.config.max_seq_length, 0)

            self.train_dataset.dataset.tokens = self.fabric.broadcast(self.train_dataset.dataset.tokens, src=0)
            self.train_dataset.dataset.continuous_tokens = self.fabric.broadcast(
                self.train_dataset.dataset.continuous_tokens,
                src=0)
            self.train_dataset.dataset.modalities = self.fabric.broadcast(self.train_dataset.dataset.modalities, src=0)
            self.train_dataset.dataset.time_expanded = self.fabric.broadcast(self.train_dataset.dataset.time_expanded,
                                                                             src=0)
            # self.train_dataset.dataset.is_synthetic = self.fabric.broadcast(
            #         self.train_dataset.dataset.is_synthetic, src=0)

            self.fabric.barrier()

        # print and log number of tokens we will train on
        if self.is_ragged:
            training_token_count = int(
                self.sequence_lengths[self.train_dataset_index].sum().item()
            )
        else:
            # The backing dense tensor also holds evaluation rows; count training rows only.
            train_modalities = self.train_dataset.dataset.modalities[self.train_dataset.indices]
            training_token_count = int((
                train_modalities != self.number_of_modalities
            ).sum().item())
        original_print(f"rank {self.fabric.global_rank}: Number of tokens we will train on: "
                       f"{training_token_count}")
        log_metrics({"misc/training tokens": training_token_count})

        self.init_dataloaders()
        if self._active_train_cursor().total_batches == 0:
            raise ValueError(
                f"The training loader has no full batches: "
                f"{len(self.train_dataset_index)} train subjects with "
                f"batch_per_gpu={self.config.batch_per_gpu} and drop_last=True. "
                "Use a smaller batch_per_gpu or more train subjects."
            )

        print(f"RAM usage after loader init: {psutil.virtual_memory().percent}")

        # Parameters for instantiation
        self.num_modalities = self.number_of_modalities

        # Model dimensions and architecture parameters
        self.embed_dim = self.config.n_embd  # Embedding dimension
        self.num_heads = self.config.n_heads  # Number of attention heads
        self.num_layers = self.config.n_layers  # Number of transformer layers
        self.dropout = self.config.dropout  # Dropout rate
        self.dim_feedforward_scaling = self.config.dim_feedforward_scaling  # Feedforward dimension
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # if mps available, use it
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        try:
            print("Setting float32_matmul_precision to high")
            torch.set_float32_matmul_precision('high')
            log_metrics({"float32_matmul_precision": 1})
        except:
            print("Could not set float32_matmul_precision to high ")
            log_metrics({"float32_matmul_precision": 0})
        mask_modality_val = self.number_of_modalities
        self.mask_modality_val = mask_modality_val
        self.continuous_min_max_stats = None
        self.mod2stats = None

        self.fabric.barrier()

        # do on rank 0 only, and broadcast to all ranks
        if self.fabric.global_rank == 0:
            self.mod2stats = self.compute_modality_stats()
            self.continuous_min_max_stats = self._compute_continuous_min_max() if self.config.use_yoads_encoding_for_tokens else None
        else:
            time_now = datetime.datetime.now()
            # sleep for a minute and then print hi
            # for _ in range(8):
            #     time.sleep(60)  # sleeping for 1 minute
            #     mins_spent_here = (int((datetime.datetime.now() - time_now).total_seconds()) // 60)
            #     original_print(
            #         f"Rank {self.fabric.global_rank} is waiting for rank 0 to compute stats, mins: {mins_spent_here}")

        self.fabric.barrier()
        # broadcast the continuous_min_max_stats and mod2stats to all ranks
        self.continuous_min_max_stats = self.fabric.broadcast(self.continuous_min_max_stats, src=0)
        self.mod2stats = self.fabric.broadcast(self.mod2stats, src=0)

        self.fabric.barrier()

        modality_correlation_mask = _load_correlation_mask(
            self.config.correlation_mask_path,
            self.mask_modality_val,
        )
        self.modality_correlation_mask = (
            None if modality_correlation_mask is None else modality_correlation_mask.to(self.device)
        )

        print(f"RAM usage before model init: {psutil.virtual_memory().percent}")
        # Create the model instance
        with self.fabric.init_module():
            self.model = MultiModalTransformer(self.num_modalities,
                                               self.vocab_size,
                                               mask_modality_val,
                                               self.temporal_vocab_size,
                                               self.config.max_seq_length,
                                               self.embed_dim,
                                               self.num_heads,
                                               self.config,
                                               self.num_layers,
                                               self.dropout,
                                               self.dim_feedforward_scaling,
                                               self.vals_per_modality,
                                               self.modality_name_to_number,
                                               self.number_to_modality_name,
                                               self.cum_base_value_per_modality,
                                               self.range_per_modality_num,
                                               self.cat_cols,
                                               self.mod2bininfo,
                                               self.bins,
                                               self.mod2stats,
                                               self.fabric,
                                               temporal_modeling=self.config.temporal_modeling,
                                               modality_token=self.config.modality_token,
                                               temporal_positional_encodings=self.config.temporal_positional_encodings,
                                               continuous_min_max_stats=self.continuous_min_max_stats,
                                               )

        # assert that both self.model and dataset have the same self.SINK_TOKEN_ID_TOKEN
        assert self.model.SINK_TOKEN_ID_TOKEN == self.dataset.SINK_TOKEN_ID_TOKEN, \
            f"Model SINK_TOKEN_ID_TOKEN: {self.model.SINK_TOKEN_ID_TOKEN}, " \
            f"Dataset SINK_TOKEN_ID_TOKEN: {self.dataset.SINK_TOKEN_ID_TOKEN}"

        print(f"RAM usage after model init:  {psutil.virtual_memory().percent}")
        if self.fabric.global_rank == 0:
            buffer = io.BytesIO()
            torch.save(self.model.state_dict(), buffer)
            size_in_bytes = buffer.tell()
            size_in_megabytes = size_in_bytes / (1024 * 1024)
            print(f"Model size: {size_in_megabytes:.2f} MB")
            log_metrics({"Model size": size_in_megabytes}, )
            buffer.close()

        # log and print learnble and nonlearble params of te model
        num_learnable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        num_nonlearnable_params = sum(p.numel() for p in self.model.parameters() if not p.requires_grad)
        print(f"Number of learnable parameters: {num_learnable_params:,}")
        print(f"Number of non-learnable parameters: {num_nonlearnable_params:,}")
        log_metrics({"Number of learnable parameters": num_learnable_params}, )
        log_metrics({"Number of non-learnable parameters": num_nonlearnable_params}, )

        self.max_lr = float(self.config.lr)
        self.min_lr = self.max_lr * self.config.gamma
        self.warmup_steps = self.config.warmup_steps

        self.optimizer = self.model.configure_optimizers(float(self.config.weight_decay), float(self.config.lr), device)
        self.it = 0
        self.current_batch_index = 0

        # self.maybe_resume()
        self.fabric.barrier()
        self.model, self.optimizer = self.fabric.setup(self.model, self.optimizer)

        self.train_dataloader = self.fabric.setup_dataloaders(
            self.train_dataloader,
            use_distributed_sampler=False,
        )
        self.test_dataloader = self.fabric.setup_dataloaders(
            self.test_dataloader,
            use_distributed_sampler=False,
        )

        self.max_steps = self._optimizer_steps_per_epoch(
            self._active_train_cursor().total_batches,
            self.config.accumulate_grad_batches,
        ) * self.config.epochs
        print(f"Max steps: {self.max_steps} ")

        original_print(f"{self.fabric.global_rank}: Done init", flush=True)

        if hasattr(config, 'compile') and config.compile:
            # complie model
            print("Compiling model")
            # import torch._dynamo
            # torch._dynamo.config.cache_size_limit = 64  # or 128, or more
            self.uncompiled_model, self.model = self.model, torch.compile(self.model)
            print("Model compiled")
            log_metrics({"misc/Model compiled": 1})

        self.model.train()
