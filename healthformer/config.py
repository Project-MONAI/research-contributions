# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HealthFormer experiment defaults."""


# Below is the config dictionary with short explanations for each hyperparameter.
config = dict(

    dataset_version='v1',
    # Stable identifier used for caches, baselines, and checkpoint compatibility.

    data_path='data/healthformer_tokenized.pt',
    # Serialized, already-tokenized training artifact.

    stats_dir='.',
    # Root directory for generated modality and min/max statistics caches.

    llm_embeddings_path='data/medical_embeddings_modern_BERT_bio.csv',
    # Optional precomputed modality-text embeddings.

    baseline_results_dir='linear results',
    # Optional longitudinal baseline results.

    metrics_dir='logs',
    # Rank-zero metrics are appended to metrics.jsonl in this local directory.

    num_gpus=1,
    # Number of devices passed to Lightning Fabric.

    precision='bf16',
    # Floating-point precision used by Fabric and explicit autocast regions.

    max_samples=2000,
    # Preserve the original local-run cap; set to None to use the full artifact.

    max_eval_batches=2,
    # Preserve the original local-run evaluation cap; set to None for all batches.

    correlation_log_interval=10,
    # Training steps between correlation summaries.

    calendar_year_origin=1880,
    # Encoded year 0 in the current training artifact corresponds to calendar year 1880.

    visit_modality=None,
    # Optional modality name marking visits; HPP artifacts retain the historical DEXA fallback.

    second_visit_prediction_modalities=[
        "bmi_BodyMeasuresLoader",
        "sitting_blood_pressure_systolic_BodyMeasuresLoader",
        "total_scan_vat_mass_DEXALoader",
        "bt__glucose_BloodTestsLoader",
        "ahi_ItamarSleepLoader",
    ],
    # Modalities predicted at the second visit from the first after each evaluation
    # (evaluate=True). Defaults are HPP names; names absent from the artifact are skipped.
    # Other HPP options: waist_BodyMeasuresLoader,
    # sitting_blood_pressure_diastolic_BodyMeasuresLoader, total_scan_vat_volume_DEXALoader,
    # body_comp_total_fat_free_mass_DEXALoader, body_comp_legs_fat_mass_DEXALoader,
    # bt__triglycerides_BloodTestsLoader, bt__ldl_cholesterol_BloodTestsLoader,
    # bt__hdl_cholesterol_BloodTestsLoader, r_ms_aVL_ECGTextLoader.

    compile=False,
    # Whether to compile the model or not.

    seed=42,
    # Random seed for reproducibility.

    embed_skip_connections=True,
    embed_skip_init=0.0,

    use_value_extras=True,
    n_value_extras=4,
    v_extra_gate_init_bias=-2.0,

    use_sparse_attn_gate=True,
    sparse_gate_init_bias=2.0,

    log_metric_every_k=10,
    # Frequency of local metric logging in optimizer iterations.

    train_data_percentage=100,
    # how much train data to keep

    train_multi_visit_only=False,
    # If True, train on the historical multi-visit subset; otherwise use the full selected training set.

    use_dedicated_sink_token=False,  # True False
    # Whether to use a dedicated sink token for the model.

    reduce_context_in_train=True,
    # Whether to reduce the context length during training.

    context_only_modalities=['birth_event', 'gender', 'gender_at_birth', 'hospital_admission'],
    # Retain as context, exclude from loss and evaluation. [] restores historical scoring.

    exclude_missing_drug_names=False,
    # Opt in for drug-name artifacts; resolve the null-category ID from their metadata.
    context_only_token_ids=[],
    checkpoint_dir=None,
    # Explicit checkpoint folder; None uses the local checkpoints/ directory.

    remove_mods_for_now=[],  # ["rna_gene", "microbiome_species", "apple_google"],
    # List of modalities to remove for the current run (if any). if None - all modalities will be used.

    epochs=200,
    # Number of training epochs.

    lr=3e-5,
    # Base learning rate.

    b1=0.88,
    # Beta1 parameter for optimizers (e.g., Adam/AdamW).

    b2=0.99,
    # Beta2 parameter for optimizers.

    weight_decay=0.0,
    # Weight decay coefficient (L2 regularization).

    gamma=0.001,
    # Lower-bound factor for learning rate decay (used in cosine decay or scheduled methods).

    dropout=0.0,
    # Dropout probability within the model.

    batch_per_gpu=2,
    # Batch size per GPU device.

    optimizer='adamw',
    # Type of optimizer to use (options: 'adam', 'adamw', 'adagrad', 'rmsprop', 'sgd').

    n_embd=320,
    # Dimensionality of each token / embedding.

    n_heads=1,
    # Number of attention heads in the transformer.

    n_layers=1,
    # Number of transformer blocks/layers.

    dim_feedforward_scaling=1,
    # Multiplier for the hidden dimension in the feed-forward layer (e.g., 4 would mean 4 * n_embd).

    embd_scaling=1,
    # Additional scaling factor for embedding transformations (e.g., in MLP expansions).

    max_seq_length=25_000,
    # Maximum sequence length used by the dataset and model.

    eval_len_cut_off=10_000,
    # Maximum sequence length for evaluation (context window).

    Elis_augmentation_prob=1,
    # Probability for a custom augmentation that restricts attention in the second half of a sequence.

    elis_min_len=8000,
    # Minimum length for the Elis augmentation to be applied.

    elis_loss_weight=0.01,
    # Weight for the Elis augmentation loss term.

    not_elis_loss_weight=1,
    # Weight for the Elis augmentation loss term.

    attention_masking_by_correlation_inc_epoch_chance=0.01,
    # Probability for a custom augmentation that masks tokens by correlation.

    max_attention_masking_by_correlation_chance=0.7,
    # Maximum chance for a custom augmentation that masks tokens by correlation.

    correlation_mask_path="data/correlation_mask.pt",
    # Precomputed Boolean correlation mask; set to None to disable correlation masking.

    max_corr_to_select_num=10,
    # Maximum number of tokens to select by correlation.

    temporal_masking_chance=0.2,
    # Probability for a custom augmentation that masks tokens by temporal correlation.

    temporal_masking_k_mean=3,
    # Mean of the normal distribution for the number of tokens to hide by temporal correlation.

    temporal_masking_k_std=5,
    # Standard deviation of the normal distribution for the number of tokens to hide by temporal correlation.

    temporal_masking_subset_fraction=0.5,
    # Fraction of tokens to hide by temporal correlation.

    take_loss_only_on_mod_vocab=True,
    # If True, compute loss only over the tokens that belong to each modality's own vocabulary (experimental).

    add_mae_loss_on_continuous_metrics=True,
    # If True, then add a mean absolute error loss term on continuous metrics (e.g., glucose values).

    mae_loss_scale=0.1,
    # Coefficient for the MAE loss term.

    add_emd_loss='none',  # none 'reg' or 'by_bins'
    # How to calculate the emd, if to take into account the size if the bins or not

    emd_loss_scale=0.0,
    # How heavily to weight the EMD term relative to cross-entropy

    accumulate_grad_batches=1,
    # Number of steps to accumulate gradients before performing an optimizer step.

    warmup_steps=500,
    # Number of steps for linear warmup of the learning rate.

    do_liors_matrix=False,
    # Weight tying between token embeddings and the output layer is not implemented; True only warns.

    max_grad_norm=1,
    # Gradient clipping norm.

    tanh_norm=30,
    # Norm for tanh activation in the GPT model.

    replace_gelu_with_squared_relu=False,
    # If True, replace GELU with a custom squared ReLU activation (experimental).

    add_rms_norm=True,
    # If True, use RMS normalization in certain attention/FFN parts (experimental).

    zero_init_mlp=True,
    # If True, initialize MLP projections with zero weights (a particular initialization scheme).

    evaluate=False,
    # Whether to run evaluation steps at certain intervals during training.

    reg_positional_encodings=True,
    # If True, use regular (sine-cosine) positional encodings in addition to other encodings.

    temporal_modeling=True,
    # If True, enable separate embeddings for time features (minute, hour, etc.).

    temporal_positional_encodings=True,
    # If True, add additional sine-cosine embeddings for the time dimension.

    yoads_temporal_enconding=True,
    # If True, use a custom temporal encoding scheme (Yoad's temporal encoding).

    use_learned_token_embds=True,
    # If True, use (standard) learned token embeddings for each token instead of fixed embeddings.

    use_yoads_encoding_for_tokens=True,
    # If True, use a custom token encoding scheme for tokens (Yoad's encoding).

    continuous_pe_base_dim=8,
    # Base dimension for continuous positional encodings (if used).

    use_modality_specific_mlp_for_cont_pe=False,  # True False
    # If True, use a modality-specific MLP to process continuous positional encodings.

    modality_token=True,  # True False
    # If True, add learned embeddings to indicate each token’s modality.

    complex_mod_time_emb=True,
    # If True, apply an MLP transform to the modality/time embeddings before combining with token embeddings.

    soft_labels=True,
    # Whether to apply soft-label (Gaussian-like) targets instead of hard one-hot.

    soft_labels_scale=1,
    # Scaling factor for the soft-label targets.

    SL_sigma=0.01,
    # Standard deviation used in the Gaussian soft-label approach.

    regularize_initial_embds_with_gaussians=False,
    # Whether to add a loss term that encourages embeddings of consecutive bins to be smoothly arranged.

    scaling_factor_reg_gaussian_loss=0.0,
    # Coefficient for the smoothness regularization term.

    sigma_reg_gaussian_loss=1 / 1.5,
    # Sigma for the Gaussian embedding regularization.

    add_extra_loss_for_top_logits_from_other_modalities=True,
    # If True, adds an extra penalty if the predicted top logit belongs to the wrong modality.

    scaling_factor_extra_loss_for_top_logits_from_other_modalities=0,
    # Coefficient for the above extra modality mismatch loss.

    augmentation_rate=0.2,
    # Proportion of tokens to alter during noise augmentation.

    augmentation_chance=0.2,
    # Probability to apply noise augmentation on a given sequence.

    random_removal_rate=0.2,
    # Fraction of tokens randomly removed when random_removal_chance is triggered.

    random_removal_chance=0.2,
    # Probability to trigger random token removal.

    random_block_removal_rate=0.2,
    # Relative size of each random block removal if triggered.

    random_block_removal_chance=0.2,
    # Probability to trigger random block removal.

    random_block_removal_number=2,
    # Number of blocks to remove if random block removal is triggered.

    mix_up_identical_time_blocks_chance=0.2,
    # Probability to randomly shuffle tokens within identical time blocks.

    random_modality_subset_chance=0.2,
    # Probability to select only a subset of modalities for a given sequence.

    random_modality_subset_fraction=0.2,
    # Fraction of modalities to keep if random_modality_subset_chance is triggered.

    chance_to_chose_romoval_of_modalities_at_dist=0.2,
    # Probability to use abundance-weighted sampling for the modality subset to keep.

    chance_to_remove_time_series_data=0.2,
    # Probability to remove time series data from the current modality.

    random_modality_exclusion_chance=0.2,
    # Probability to exclude a random set of modalities from a given sequence.

    synthetic_k=0,
    # Number of synthetic samples to generate for each real sample.

    use_LLM_mod_text_embd=False,  # True False
    # If True, use a large language model to generate text embeddings for the input text.

    add_age_gender_as_pe=True,  # True False
    # If True, adds positional encodings for age and gender to each token's embedding.

    find_unused_parameters=True,  # True False does this make it slower? probably
    # If True, allows for DDP runs, that skip gradient updates on unused params. Use with caution.

    data_stats_only=False,
    # If True, report dataset statistics and exit before model construction or training.

    percent_test=20,
    # Legacy HPP test percentage, used only when the artifact has no split vector.

    evaluation_split='tuning',
    # MEDS evaluation split; use 'held_out' only for a separate final evaluation run.

    train_sampler='eli_friendly',  # 'antithetic', 'distributed' 'eli_friendly'
    # Type of sampler to use for training data.
    # 'antithetic' uses a custom antithetic sampling strategy,
    # while 'distributed' uses a distributed sampler.

)
