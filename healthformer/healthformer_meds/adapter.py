# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map dataset-specific MEDS events to HealthFormer modalities."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from .medication import encode_drug_name, encode_order

ADAPTER_SCHEMA = "healthformer_meds.adapter.v1"
ValueKind = Literal["categorical", "numeric"]

_VALUE_KINDS = frozenset({"categorical", "numeric"})
_FLOAT32_MAX = 3.4028234663852886e38
_DOCUMENT_FIELDS = frozenset({"schema", "name", "rules"})
_NUMERIC_FIELDS = frozenset({"scale", "offset", "valid_min", "valid_max"})
_RULE_FIELDS = (
    frozenset({"code", "prefix", "modality", "kind", "category", "static", "category_encoding"})
    | _NUMERIC_FIELDS
)


class AdapterError(ValueError):
    """The adapter or a matched MEDS event is invalid."""


class MissingNumericValue(AdapterError):
    """A selected numeric event has no usable measurement value."""


def _object(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise AdapterError(f"{field} must be a JSON object")
    return value


def _string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise AdapterError(f"{field} must be a non-empty, trimmed string")
    return value


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdapterError(f"{field} must be a finite number")
    try:
        result = float(value)
    except OverflowError:
        raise AdapterError(f"{field} must be a finite number") from None
    if not math.isfinite(result):
        raise AdapterError(f"{field} must be a finite number")
    return result


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise AdapterError(f"duplicate JSON field: {key!r}")
        result[key] = value
    return result


@dataclass(frozen=True, slots=True)
class Rule:
    """One exact-code or code-prefix mapping rule."""

    modality: str
    kind: ValueKind
    code: str | None = None
    prefix: str | None = None
    category: str | None = None
    static: bool = False
    category_encoding: str | None = None
    scale: float = 1.0
    offset: float = 0.0
    valid_min: float | None = None
    valid_max: float | None = None

    @classmethod
    def from_dict(cls, value: object, index: int) -> "Rule":
        rule = _object(value, f"rules[{index}]")
        unknown = set(rule) - _RULE_FIELDS
        if unknown:
            raise AdapterError(
                f"rules[{index}] has unknown fields: {', '.join(sorted(unknown))}"
            )

        code = rule.get("code")
        prefix = rule.get("prefix")
        if (code is None) == (prefix is None):
            raise AdapterError(f"rules[{index}] must contain exactly one of code or prefix")
        if code is not None:
            code = _string(code, f"rules[{index}].code")
        if prefix is not None:
            prefix = _string(prefix, f"rules[{index}].prefix")

        modality = _string(rule.get("modality"), f"rules[{index}].modality")
        kind = rule.get("kind")
        if not isinstance(kind, str) or kind not in _VALUE_KINDS:
            raise AdapterError(f"rules[{index}].kind must be categorical or numeric")

        category = rule.get("category")
        if category is not None:
            category = _string(category, f"rules[{index}].category")
        static = rule.get("static", False)
        if not isinstance(static, bool):
            raise AdapterError(f"rules[{index}].static must be true or false")

        category_encoding = rule.get("category_encoding")
        if category_encoding is not None and (
            not isinstance(category_encoding, str)
            or category_encoding not in {"medication_order_v1", "medication_drug_name_v1"} or kind != "categorical"
            or category is not None or static
            or prefix != "MEDICATION//START//"
        ):
            raise AdapterError(
                f"rules[{index}] {category_encoding} requires a categorical "
                "MEDICATION//START// prefix without category or static"
            )

        valid_min = (
            _number(rule["valid_min"], f"rules[{index}].valid_min")
            if "valid_min" in rule
            else None
        )
        valid_max = (
            _number(rule["valid_max"], f"rules[{index}].valid_max")
            if "valid_max" in rule
            else None
        )
        if valid_min is not None and valid_max is not None and valid_min > valid_max:
            raise AdapterError(f"rules[{index}].valid_min must not exceed valid_max")

        if kind == "numeric":
            if prefix is not None:
                raise AdapterError(f"rules[{index}] numeric rules must match one exact code")
            if category is not None or static:
                raise AdapterError(
                    f"rules[{index}] numeric rules cannot use category or static"
                )
        elif _NUMERIC_FIELDS & rule.keys():
            raise AdapterError(
                f"rules[{index}] may use numeric fields only for numeric values"
            )

        return cls(
            modality=modality,
            kind=kind,
            code=code,
            prefix=prefix,
            category=category,
            static=static,
            category_encoding=category_encoding,
            scale=(
                _number(rule["scale"], f"rules[{index}].scale")
                if "scale" in rule
                else 1.0
            ),
            offset=(
                _number(rule["offset"], f"rules[{index}].offset")
                if "offset" in rule
                else 0.0
            ),
            valid_min=valid_min,
            valid_max=valid_max,
        )

    @property
    def selector(self) -> tuple[str, str]:
        if self.code is not None:
            return ("code", self.code)
        assert self.prefix is not None
        return ("prefix", self.prefix)

    def convert_numeric(self, value: object) -> float:
        if value is None:
            raise MissingNumericValue("numeric_value must be a finite number")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AdapterError("numeric_value must be a finite number")
        result = float(value)
        if not math.isfinite(result):
            raise MissingNumericValue("numeric_value must be a finite number")
        result = result * self.scale + self.offset
        if not math.isfinite(result):
            raise AdapterError("converted numeric_value must be finite")
        if self.valid_min is not None and result < self.valid_min:
            raise MissingNumericValue(
                f"converted numeric_value is below valid_min {self.valid_min}"
            )
        if self.valid_max is not None and result > self.valid_max:
            raise MissingNumericValue(
                f"converted numeric_value is above valid_max {self.valid_max}"
            )
        if abs(result) > _FLOAT32_MAX:
            raise AdapterError("converted numeric_value exceeds the float32 range")
        return result


@dataclass(frozen=True, slots=True)
class MappedEvent:
    """The small, dataset-independent event representation used by preparation."""

    source_code: str
    modality: str
    kind: ValueKind
    time: datetime | None
    category: str | None
    numeric_value: float | None


@dataclass(frozen=True, slots=True)
class Adapter:
    """Validated mapping shared by generic MEDS datasets and MIMIC-IV."""

    name: str
    rules: tuple[Rule, ...]

    @classmethod
    def load(cls, path: str | Path) -> "Adapter":
        with Path(path).open(encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle, object_pairs_hook=_unique_object))

    @classmethod
    def from_dict(cls, value: object) -> "Adapter":
        document = _object(value, "adapter")
        unknown = set(document) - _DOCUMENT_FIELDS
        if unknown:
            raise AdapterError(f"adapter has unknown fields: {', '.join(sorted(unknown))}")
        if document.get("schema") != ADAPTER_SCHEMA:
            raise AdapterError(f"adapter.schema must be {ADAPTER_SCHEMA!r}")

        name = _string(document.get("name"), "adapter.name")
        raw_rules = document.get("rules")
        if not isinstance(raw_rules, list) or not raw_rules:
            raise AdapterError("adapter.rules must be a non-empty JSON array")
        rules = tuple(Rule.from_dict(rule, index) for index, rule in enumerate(raw_rules))

        selectors = [rule.selector for rule in rules]
        if len(selectors) != len(set(selectors)):
            raise AdapterError("adapter contains a duplicate code or prefix selector")

        kinds: dict[str, str] = {}
        for rule in rules:
            previous = kinds.setdefault(rule.modality, rule.kind)
            if previous != rule.kind:
                raise AdapterError(
                    f"modality {rule.modality!r} has both categorical and numeric rules"
                )
            if rule.modality == "birth_event" and (rule.kind != "categorical" or rule.static):
                raise AdapterError("birth_event must be categorical and timestamped")
            if rule.modality in {"gender", "gender_at_birth"} and (
                rule.kind != "categorical"
                or not rule.static
                or rule.category not in {"0", "1"}
            ):
                raise AdapterError(
                    f"{rule.modality} must be static and map to category '0' or '1'"
                )
        return cls(name=name, rules=rules)

    @property
    def modalities(self) -> dict[str, ValueKind]:
        """Return each output modality and its single declared value kind."""
        return {rule.modality: rule.kind for rule in self.rules}

    def resolve(self, code: str) -> Rule | None:
        """Resolve a code using exact-match, then longest-prefix precedence."""
        _string(code, "code")
        return self._resolve(code)

    def _resolve(self, code: str) -> Rule | None:
        for rule in self.rules:
            if rule.code == code:
                return rule
        prefixes = (
            rule for rule in self.rules if rule.prefix is not None and code.startswith(rule.prefix)
        )
        return max(prefixes, key=lambda rule: len(rule.prefix or ""), default=None)

    def map_event(self, row: Mapping[str, object]) -> MappedEvent | None:
        """Map one MEDS row; return ``None`` only when its code is not selected."""
        event = _object(row, "event")
        raw_code = event.get("code")
        rule = self._resolve(raw_code) if isinstance(raw_code, str) else None
        if rule is None:
            return None
        source_code = _string(raw_code, "event.code")

        time = event.get("time")
        if rule.static:
            if time is not None:
                raise AdapterError(f"static event {source_code!r} must have a null time")
        elif not isinstance(time, datetime):
            raise AdapterError(f"event {source_code!r} must have a timestamp")

        if rule.kind == "numeric":
            category = None
            numeric_value = rule.convert_numeric(event.get("numeric_value"))
        else:
            try:
                if rule.category_encoding == "medication_drug_name_v1":
                    category = encode_drug_name(event)
                elif rule.category_encoding == "medication_order_v1":
                    category = encode_order(event)
                else:
                    category = rule.category or source_code
            except ValueError as error:
                raise AdapterError(str(error)) from error
            numeric_value = None

        return MappedEvent(
            source_code=source_code,
            modality=rule.modality,
            kind=rule.kind,
            time=time,
            category=category,
            numeric_value=numeric_value,
        )
