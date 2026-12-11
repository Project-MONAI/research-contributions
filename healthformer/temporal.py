# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import datetime

import numpy as np


def _time_feature_indices(time_dim_order):
    """Return named indices for the active seven-feature temporal schema."""
    return {name: time_dim_order.index(name) for name in time_dim_order}


def _calendar_sort_key(time_features, time_dim_order):
    """Sort encoded timestamps chronologically without using weekday or sleep."""
    indices = _time_feature_indices(time_dim_order)
    return (
        int(time_features[indices['year']]),
        int(time_features[indices['month']]),
        int(time_features[indices['day_of_month']]),
        int(time_features[indices['hour']]),
        int(time_features[indices['minute']]),
    )


def _minute_bucket_minutes(time_dim_order, temporal_vocab_size):
    """Infer minute resolution while reserving the final temporal ID for masking."""
    minute_idx = time_dim_order.index('minute')
    minute_cardinality = int(temporal_vocab_size[minute_idx]) - 1
    if minute_cardinality <= 0 or 60 % minute_cardinality != 0:
        raise ValueError(
            "Minute temporal vocabulary must contain a positive number of real IDs "
            "that evenly divides 60, plus one reserved ID."
        )
    return 60 // minute_cardinality


def _validate_real_time_features(time_features, time_dim_order, temporal_vocab_size):
    """Reject negative, reserved, and out-of-range temporal feature IDs."""
    for feature_name, feature_idx in _time_feature_indices(time_dim_order).items():
        value = int(time_features[feature_idx])
        upper_bound_exclusive = int(temporal_vocab_size[feature_idx]) - 1
        if value < 0 or value >= upper_bound_exclusive:
            raise ValueError(
                f"Temporal feature '{feature_name}' has value {value}; expected a real ID in "
                f"[0, {upper_bound_exclusive})."
            )


def _decode_calendar_features(time_features, time_dim_order, temporal_vocab_size, calendar_year_origin):
    """Decode the normalized temporal vector into a calendar datetime."""
    _validate_real_time_features(time_features, time_dim_order, temporal_vocab_size)
    indices = _time_feature_indices(time_dim_order)
    minute_bucket_minutes = _minute_bucket_minutes(time_dim_order, temporal_vocab_size)
    try:
        return datetime.datetime(
            int(calendar_year_origin) + int(time_features[indices['year']]),
            int(time_features[indices['month']]) + 1,
            int(time_features[indices['day_of_month']]) + 1,
            int(time_features[indices['hour']]),
            int(time_features[indices['minute']]) * minute_bucket_minutes,
        )
    except ValueError as exc:
        raise ValueError(f"Invalid encoded calendar timestamp: {list(map(int, time_features))}.") from exc


def _encode_calendar_features(
        calendar_time,
        sleep_value,
        time_dim_order,
        temporal_vocab_size,
        calendar_year_origin,
):
    """Encode a calendar datetime into the normalized temporal vector."""
    minute_bucket_minutes = _minute_bucket_minutes(time_dim_order, temporal_vocab_size)
    if calendar_time.second != 0 or calendar_time.microsecond != 0 or \
            calendar_time.minute % minute_bucket_minutes != 0:
        raise ValueError("Synthetic timestamp is not aligned to the artifact's minute resolution.")

    indices = _time_feature_indices(time_dim_order)
    encoded = np.zeros(len(time_dim_order), dtype=np.int64)
    encoded[indices['day_of_week']] = calendar_time.weekday()
    encoded[indices['hour']] = calendar_time.hour
    encoded[indices['minute']] = calendar_time.minute // minute_bucket_minutes
    encoded[indices['month']] = calendar_time.month - 1
    encoded[indices['year']] = calendar_time.year - int(calendar_year_origin)
    encoded[indices['day_of_month']] = calendar_time.day - 1
    encoded[indices['sleep']] = int(sleep_value)
    _validate_real_time_features(encoded, time_dim_order, temporal_vocab_size)
    return encoded
