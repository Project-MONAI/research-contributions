# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One target policy shared by training and evaluation; inputs stay intact."""

CONTEXT_ONLY_MODALITIES = (
    "birth_event", "gender", "gender_at_birth", "hospital_admission",
)


def prediction_target_mask(modalities, modality_name_to_number, padding_modality, config, tokens=None):
    valid = modalities != padding_modality
    for name in getattr(config, "context_only_modalities", ()):
        number = modality_name_to_number.get(name)
        if number is not None:
            valid = valid & (modalities != number)
    ignored=getattr(config,'context_only_token_ids',())
    if ignored:
        if tokens is None or tokens.shape!=modalities.shape:
            raise ValueError('Token-aligned targets are required for context_only_token_ids')
        for token in ignored:
            valid=valid & (tokens!=token)
    return valid


def resolve_context_only_token_ids(artifact, config):
    """Resolve target exclusions from the artifact's categorical vocabulary."""
    from .medication import encode_drug_name_value
    ids=list(getattr(config,'context_only_token_ids',()))
    if getattr(config,'exclude_missing_drug_names',False):
        categories=artifact.get('medication_name_categories',{}).get('medication')
        if not categories:
            raise ValueError('exclude_missing_drug_names requires drug-name artifact metadata')
        label=encode_drug_name_value(None)
        if categories.count(label)!=1:
            raise ValueError('Artifact must encode one explicit missing drug-name category')
        modality=artifact['modality_name_to_number']['medication']
        ids.append(artifact['cum_base_value_per_modality'][modality]+categories.index(label))
    if any(isinstance(i,bool) or not isinstance(i,int) or i<0 or i>=artifact['vocab_size'] for i in ids):
        raise ValueError('context_only_token_ids must be integer IDs inside the artifact vocabulary')
    return sorted(set(ids))
