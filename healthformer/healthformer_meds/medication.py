# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit joint medication categories; never infer order attributes from NDC."""

import json
import math
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation

ORDER_PREFIX = "MEDICATION_ORDER_V1:"
ORDER_FIELDS = ("drug", "ndc", "dose", "dose_unit", "route", "frequency")
MEDICATION_COLUMNS = ("route", "frequency", "dose_val_rx", "dose_unit_rx")
_MAX_FIXED_DOSE_EXPONENT = 24


def _text(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("medication attributes must be strings, numbers or null")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("medication attributes must be finite")
    result = str(value).strip()
    return None if result in {"", "UNK"} else result


def _strip_trailing_zeros(numeric: Decimal) -> Decimal:
    """Like Decimal.normalize(), but exact: it never rounds to the context precision."""
    sign, digits, exponent = numeric.as_tuple()
    digits = list(digits)
    if not any(digits):
        return Decimal((sign, (0,), 0))
    while digits[-1] == 0:
        digits.pop()
        exponent += 1
    return Decimal((sign, tuple(digits), exponent))


def medication_order(row: Mapping):
    """Extract recorded attributes, retaining missingness and product identity.

    Dose is the prescribed dose, not product strength or administered dose.
    Decimal formatting normalizes 500 vs 500.0; ranges/text are preserved.
    Drug names are not treated as a validated ingredient crosswalk.
    """
    code = row["code"]
    if not code.startswith("MEDICATION//START//"):
        raise ValueError("medication_order_v1 requires a MEDICATION//START code")
    parts = code[len("MEDICATION//START//"):].rsplit("//", 1)
    if len(parts) != 2:
        raise ValueError("medication code must contain name and NDC")
    dose = _text(row.get("dose_val_rx"))
    if dose is not None:
        try:
            numeric = Decimal(dose)
        except InvalidOperation:
            pass
        else:
            if not numeric.is_finite():
                raise ValueError("medication dose must be finite")
            canonical = _strip_trailing_zeros(numeric)
            # Fixed notation for ordinary magnitudes; scientific notation keeps
            # out-of-range exponents (e.g. 1e999999) from expanding into huge strings.
            fixed = abs(canonical.adjusted()) <= _MAX_FIXED_DOSE_EXPONENT
            dose = format(canonical, "f" if fixed else "E")
    return dict(zip(ORDER_FIELDS, (
        _text(parts[0]), _text(parts[1]), dose,
        _text(row.get("dose_unit_rx")), _text(row.get("route")),
        _text(row.get("frequency")),
    )))


def encode_order(row):
    return ORDER_PREFIX + json.dumps(medication_order(row), sort_keys=True,
                                     separators=(",", ":"), ensure_ascii=False)


def decode_order(category):
    if not category.startswith(ORDER_PREFIX):
        return None
    value = json.loads(category[len(ORDER_PREFIX):])
    if not isinstance(value, dict) or set(value) != set(ORDER_FIELDS):
        raise ValueError("invalid medication order category")
    if any(v is not None and not isinstance(v, str) for v in value.values()):
        raise ValueError("invalid medication order attribute")
    return value


def attribute_matches(observed, predicted):
    """Missing target fields are unscored, never credited as correct."""
    return {name: None if observed[name] is None else
            predicted is not None and predicted[name] == observed[name]
            for name in ORDER_FIELDS}


def order_attribute_counts(categories, target_ids, predicted_ids):
    """Attribute counts for native evaluation, restricted to known target orders.

    Tokens alone cannot recover attributes of OOV combinations. Return coverage
    explicitly; missing targets never earn attribute accuracy credit.
    """
    counts = {name: {"correct": 0, "count": 0} for name in ORDER_FIELDS}
    known = 0
    for target, predicted in zip(target_ids, predicted_ids, strict=True):
        observed = decode_order(categories[target]) if categories[target] else None
        guess = decode_order(categories[predicted]) if categories[predicted] else None
        if observed is None:
            continue
        known += 1
        for name, match in attribute_matches(observed, guess).items():
            if match is not None:
                counts[name]['count'] += 1
                counts[name]['correct'] += int(match)
    return known, counts


DRUG_NAME_PREFIX = "MEDICATION_DRUG_NAME_V1:"


def recorded_drug_name(row: Mapping):
    """Read only the recorded name; never inspect dose, route, or product ID."""
    code = row['code']
    prefix = 'MEDICATION//START//'
    if not isinstance(code, str) or not code.startswith(prefix):
        raise ValueError('medication_drug_name_v1 requires a MEDICATION//START code')
    parts = code[len(prefix):].rsplit('//', 1)
    if len(parts) != 2:
        raise ValueError('medication source code must contain name and NDC')
    return _text(parts[0])


def encode_drug_name_value(name):
    # A null marker stays distinct from both a real name and vocabulary OOV.
    return DRUG_NAME_PREFIX + json.dumps(_text(name), ensure_ascii=False)


def encode_drug_name(row):
    return encode_drug_name_value(recorded_drug_name(row))


def decode_drug_name(category):
    if not category.startswith(DRUG_NAME_PREFIX):
        raise ValueError('not a medication drug-name category')
    value = json.loads(category[len(DRUG_NAME_PREFIX):])
    if value is not None and (not isinstance(value, str) or not value or value != value.strip()):
        raise ValueError('invalid medication drug-name category')
    return value
