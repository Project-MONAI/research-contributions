# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from healthformer_meds.adapter import (
    ADAPTER_SCHEMA,
    Adapter,
    AdapterError,
    MissingNumericValue,
)


def adapter(*rules):
    return {"schema": ADAPTER_SCHEMA, "name": "test", "rules": list(rules)}


def rule(selector, value, *, modality="events", kind="categorical", **extra):
    return {selector: value, "modality": modality, "kind": kind, **extra}


NOW = datetime(2026, 1, 2, 3, 4)


class AdapterTests(unittest.TestCase):
    def test_loads_and_maps_the_documented_example(self):
        path = Path(__file__).parents[1] / "docs/examples/meds_mapping.json"
        mapper = Adapter.load(path)

        event = mapper.map_event(
            {"code": "LAB//GLUCOSE//mg/dL", "time": NOW, "numeric_value": 95.0}
        )

        self.assertEqual(event.modality, "glucose")
        self.assertEqual(event.numeric_value, 95.0)
        self.assertIsNone(mapper.map_event({"code": "UNMAPPED"}))

    def test_static_category_can_alias_a_source_code(self):
        path = Path(__file__).parents[1] / "docs/examples/meds_mapping.json"
        mapper = Adapter.load(path)

        event = mapper.map_event({"code": "GENDER//F", "time": None})

        self.assertEqual(event.modality, "gender_at_birth")
        self.assertEqual(event.category, "0")
        self.assertIsNone(event.time)

    def test_mimic_example_uses_the_existing_mapping_contract(self):
        path = Path(__file__).parents[1] / "docs/examples/mimic_iv_demo_mapping.json"
        mapper = Adapter.load(path)

        self.assertEqual(len(mapper.rules), 18)
        self.assertEqual(len(mapper.modalities), 15)
        admission = mapper.map_event(
            {"code": "HOSPITAL_ADMISSION//EW EMER.", "time": NOW}
        )
        self.assertEqual(admission.category, "admission")
        self.assertEqual(
            mapper.map_event({"code": "DIAGNOSIS//I10", "time": NOW}).modality,
            "medical_condition_code",
        )
        self.assertEqual(
            mapper.map_event({"code": "MEDICATION//START//Heparin", "time": NOW}).modality,
            "medication",
        )
        temperature = mapper.map_event(
            {"code": "LAB//223761//°F", "time": NOW, "numeric_value": 98.6}
        )
        self.assertAlmostEqual(temperature.numeric_value, 37.0)
        for code in (
            "LAB//220052//mmHg",
            "LAB//220181//mmHg",
            "LAB//225312//mmHg",
        ):
            with self.subTest(code=code):
                mean_pressure = mapper.map_event(
                    {"code": code, "time": NOW, "numeric_value": 70.0}
                )
                self.assertEqual(mean_pressure.modality, "blood_pressure_mean")
                self.assertEqual(mean_pressure.numeric_value, 70.0)

    def test_exact_rule_takes_priority_over_prefix(self):
        mapper = Adapter.from_dict(
            adapter(
                rule("prefix", "LAB//", modality="laboratory"),
                rule("code", "LAB//GLUCOSE", modality="glucose"),
            )
        )

        self.assertEqual(mapper.resolve("LAB//GLUCOSE").modality, "glucose")

    def test_longest_prefix_wins_regardless_of_rule_order(self):
        rules = (
            rule("prefix", "DIAGNOSIS//", modality="diagnosis"),
            rule("prefix", "DIAGNOSIS//ICD//", modality="diagnosis_icd"),
        )
        for ordered in (rules, rules[::-1]):
            with self.subTest(first=ordered[0]["prefix"]):
                mapper = Adapter.from_dict(adapter(*ordered))

                self.assertEqual(
                    mapper.resolve("DIAGNOSIS//ICD//10//A00").modality,
                    "diagnosis_icd",
                )

    def test_numeric_rule_applies_affine_conversion(self):
        mapper = Adapter.from_dict(
            adapter(
                rule(
                    "code",
                    "LAB//TEMPERATURE//F",
                    modality="temperature_c",
                    kind="numeric",
                    scale=5 / 9,
                    offset=-32 * 5 / 9,
                    valid_min=37,
                    valid_max=37,
                )
            )
        )

        event = mapper.map_event(
            {"code": "LAB//TEMPERATURE//F", "time": NOW, "numeric_value": 98.6}
        )
        self.assertAlmostEqual(event.numeric_value, 37.0)
        with self.assertRaisesRegex(MissingNumericValue, "below valid_min"):
            mapper.map_event(
                {"code": "LAB//TEMPERATURE//F", "time": NOW, "numeric_value": 50}
            )
        with self.assertRaisesRegex(MissingNumericValue, "above valid_max"):
            mapper.map_event(
                {"code": "LAB//TEMPERATURE//F", "time": NOW, "numeric_value": 200}
            )
        with self.assertRaisesRegex(AdapterError, "must not exceed"):
            Adapter.from_dict(
                adapter(rule("code", "A", kind="numeric", valid_min=2, valid_max=1))
            )

    def test_matched_non_static_event_requires_time(self):
        mapper = Adapter.from_dict(adapter(rule("code", "A")))

        with self.assertRaisesRegex(AdapterError, "timestamp"):
            mapper.map_event({"code": "A", "time": None})

    def test_invalid_unmatched_code_is_ignored_but_invalid_matched_code_fails(self):
        mapper = Adapter.from_dict(adapter(rule("prefix", "SELECTED//")))

        self.assertIsNone(mapper.map_event({"code": " UNSELECTED "}))
        with self.assertRaisesRegex(AdapterError, "trimmed string"):
            mapper.map_event({"code": "SELECTED//A "})

    def test_numeric_event_requires_a_finite_value(self):
        mapper = Adapter.from_dict(adapter(rule("code", "A", kind="numeric")))

        for value in (None, float("nan"), float("inf"), float("-inf")):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(MissingNumericValue, "finite"),
            ):
                mapper.map_event({"code": "A", "time": NOW, "numeric_value": value})

        mapped = mapper.map_event({"code": "A", "time": NOW, "numeric_value": 0})
        self.assertEqual(mapped.numeric_value, 0.0)

    def test_malformed_numeric_value_is_not_skippable(self):
        mapper = Adapter.from_dict(adapter(rule("code", "A", kind="numeric")))

        for value in ("missing", True, 1e300):
            with self.subTest(value=value), self.assertRaises(AdapterError) as caught:
                mapper.map_event({"code": "A", "time": NOW, "numeric_value": value})

            self.assertNotIsInstance(caught.exception, MissingNumericValue)

    def test_rejects_duplicate_selectors(self):
        with self.assertRaisesRegex(AdapterError, "duplicate"):
            Adapter.from_dict(
                adapter(
                    rule("prefix", "LAB//", modality="first"),
                    rule("prefix", "LAB//", modality="second"),
                )
            )

    def test_rejects_mixed_kinds_for_one_modality(self):
        with self.assertRaisesRegex(AdapterError, "both categorical and numeric"):
            Adapter.from_dict(
                adapter(
                    rule("code", "A", modality="measurement"),
                    rule("code", "B", modality="measurement", kind="numeric"),
                )
            )

    def test_multiple_numeric_sources_can_share_one_modality(self):
        mapper = Adapter.from_dict(
            adapter(
                rule("code", "LAB//A", modality="lab", kind="numeric"),
                rule(
                    "code",
                    "LAB//B",
                    modality="lab",
                    kind="numeric",
                    scale=0.1,
                ),
            )
        )

        first = mapper.map_event(
            {"code": "LAB//A", "time": NOW, "numeric_value": 2.0}
        )
        converted = mapper.map_event(
            {"code": "LAB//B", "time": NOW, "numeric_value": 20.0}
        )
        self.assertEqual(first.modality, "lab")
        self.assertEqual(converted.modality, "lab")
        self.assertEqual(first.numeric_value, converted.numeric_value)

    def test_rejects_invalid_reserved_demographic_rules(self):
        with self.assertRaisesRegex(AdapterError, "birth_event"):
            Adapter.from_dict(
                adapter(rule("code", "MEDS_BIRTH", modality="birth_event", static=True))
            )
        with self.assertRaisesRegex(AdapterError, "gender_at_birth"):
            Adapter.from_dict(
                adapter(
                    rule(
                        "code",
                        "GENDER//F",
                        modality="gender_at_birth",
                        category="female",
                        static=True,
                    )
                )
            )

    def test_rejects_numeric_prefixes(self):
        with self.assertRaisesRegex(AdapterError, "exact code"):
            Adapter.from_dict(adapter(rule("prefix", "LAB//", kind="numeric")))

    def test_rejects_non_string_kind_with_adapter_error(self):
        with self.assertRaisesRegex(AdapterError, "kind"):
            Adapter.from_dict(adapter(rule("code", "A", kind=[])))

    def test_rejects_explicit_null_conversion(self):
        with self.assertRaisesRegex(AdapterError, "finite number"):
            Adapter.from_dict(adapter(rule("code", "A", kind="numeric", scale=None)))
        with self.assertRaisesRegex(AdapterError, "finite number"):
            Adapter.from_dict(
                adapter(rule("code", "A", kind="numeric", valid_min=float("nan")))
            )

    def test_rejects_conversion_on_categorical_rule(self):
        for field in ("scale", "valid_min"):
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(AdapterError, "only for numeric"),
            ):
                Adapter.from_dict(adapter(rule("code", "A", **{field: 2})))

    def test_rejects_unknown_fields_instead_of_ignoring_typos(self):
        with self.assertRaisesRegex(AdapterError, "unknown fields"):
            Adapter.from_dict(adapter(rule("code", "A", modallity="misspelled")))

    def test_load_rejects_duplicate_json_fields(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.json"
            path.write_text(
                '{"schema":"healthformer_meds.adapter.v1",'
                '"name":"first","name":"second","rules":[]}',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(AdapterError, "duplicate JSON field"):
                Adapter.load(path)


if __name__ == "__main__":
    unittest.main()
