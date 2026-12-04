"""Contract tests for specs/io_contract.md and specs/schema_format.md."""

from __future__ import annotations

import copy
import unittest

from data.schema import (
    SchemaError,
    canonical_json,
    canonical_schema,
    field_descriptor,
    schema_hash,
    schema_sha256,
    validate_prompt,
    validate_schema,
)

VALID = {
    "schema_id": "snake.v1",
    "fields": [
        {"name": "move", "type": "enum", "options": ["left", "right", "forward"]},
        {"name": "sprint", "type": "bool"},
        {"name": "target_x", "type": "number", "min": 0, "max": 63, "dtype": "int"},
        {"name": "target_y", "type": "number", "min": 0, "max": 63, "dtype": "int"},
    ],
}


def expect_code(test: unittest.TestCase, schema: object, code: str) -> None:
    with test.assertRaises(SchemaError) as raised:
        validate_schema(schema)
    test.assertEqual(raised.exception.code, code)


class SchemaValidationTests(unittest.TestCase):
    def test_valid_schema(self) -> None:
        validate_schema(VALID)

    def test_schema_not_object(self) -> None:
        expect_code(self, [], "SCHEMA_NOT_OBJECT")

    def test_unknown_top_level_key(self) -> None:
        schema = copy.deepcopy(VALID)
        schema["extra"] = True
        expect_code(self, schema, "SCHEMA_UNKNOWN_KEY")

    def test_missing_schema_id(self) -> None:
        expect_code(self, {"fields": []}, "SCHEMA_ID_MISSING")

    def test_invalid_schema_id(self) -> None:
        for bad in ("", "-bad", "has space", "x" * 129, 12):
            schema = copy.deepcopy(VALID)
            schema["schema_id"] = bad
            expect_code(self, schema, "SCHEMA_ID_INVALID")

    def test_fields_missing_and_not_array(self) -> None:
        expect_code(self, {"schema_id": "x"}, "FIELDS_MISSING")
        expect_code(self, {"schema_id": "x", "fields": {}}, "FIELDS_NOT_ARRAY")

    def test_field_count(self) -> None:
        expect_code(self, {"schema_id": "x", "fields": []}, "FIELD_COUNT")
        fields = [
            {"name": f"f{i}", "type": "bool"} for i in range(65)
        ]
        expect_code(
            self, {"schema_id": "x", "fields": fields}, "FIELD_COUNT"
        )

    def test_field_not_object(self) -> None:
        expect_code(
            self, {"schema_id": "x", "fields": [True]}, "FIELD_NOT_OBJECT"
        )

    def test_field_name(self) -> None:
        expect_code(
            self, {"schema_id": "x", "fields": [{"type": "bool"}]},
            "FIELD_NAME_MISSING",
        )
        for bad in ("1x", "x-y", "", "a" * 33, 3):
            expect_code(
                self,
                {"schema_id": "x", "fields": [{"name": bad, "type": "bool"}]},
                "FIELD_NAME_INVALID",
            )

    def test_duplicate_field_name(self) -> None:
        expect_code(
            self,
            {
                "schema_id": "x",
                "fields": [
                    {"name": "a", "type": "bool"},
                    {"name": "a", "type": "bool"},
                ],
            },
            "FIELD_NAME_DUPLICATE",
        )

    def test_field_type(self) -> None:
        expect_code(
            self, {"schema_id": "x", "fields": [{"name": "a"}]},
            "FIELD_TYPE_MISSING",
        )
        for bad in ("string", "object", "array", 1):
            expect_code(
                self,
                {"schema_id": "x", "fields": [{"name": "a", "type": bad}]},
                "FIELD_TYPE_INVALID",
            )

    def test_enum_options(self) -> None:
        base = {"name": "a", "type": "enum"}
        expect_code(
            self, {"schema_id": "x", "fields": [base]}, "ENUM_OPTIONS_MISSING"
        )
        expect_code(
            self,
            {"schema_id": "x", "fields": [dict(base, options="ab")]},
            "ENUM_OPTIONS_NOT_ARRAY",
        )
        for options in (["a"], [str(i) for i in range(17)]):
            expect_code(
                self,
                {"schema_id": "x", "fields": [dict(base, options=options)]},
                "ENUM_OPTION_COUNT",
            )
        for options in (["a", "a"], ["a", 2], ["a", ""], ["a", "x" * 33]):
            expect_code(
                self,
                {"schema_id": "x", "fields": [dict(base, options=options)]},
                "ENUM_OPTION_INVALID" if options[1] != "a" else "ENUM_OPTION_DUPLICATE",
            )

    def test_bool_unknown_key(self) -> None:
        expect_code(
            self,
            {"schema_id": "x", "fields": [{"name": "a", "type": "bool", "min": 0}]},
            "FIELD_UNKNOWN_KEY",
        )

    def test_number_validation(self) -> None:
        base = {"name": "a", "type": "number"}
        expect_code(
            self, {"schema_id": "x", "fields": [base]}, "NUMBER_BOUNDS_MISSING"
        )
        expect_code(
            self,
            {"schema_id": "x", "fields": [dict(base, min=0, max=1)]},
            "NUMBER_DTYPE_INVALID",
        )
        for low, high in ((1, 1), (2, 1)):
            expect_code(
                self,
                {
                    "schema_id": "x",
                    "fields": [dict(base, min=low, max=high, dtype="int")],
                },
                "NUMBER_RANGE_INVALID",
            )
        for low, high in ((0.0, 1.0), (0, 1.0), (0.0, 1)):
            expect_code(
                self,
                {
                    "schema_id": "x",
                    "fields": [dict(base, min=low, max=high, dtype="int")],
                },
                "NUMBER_INT_BOUND_INVALID",
            )
        for low, high in ((0, "1"), (0, float("nan")), (0, float("inf"))):
            expect_code(
                self,
                {
                    "schema_id": "x",
                    "fields": [dict(base, min=low, max=high, dtype="float")],
                },
                "NUMBER_BOUND_INVALID",
            )
        validate_schema(
            {
                "schema_id": "x",
                "fields": [
                    {"name": "a", "type": "number", "min": -1.5, "max": 2.5,
                     "dtype": "float"}
                ],
            }
        )

    def test_prompt(self) -> None:
        validate_prompt("")
        validate_prompt("hello")
        with self.assertRaises(SchemaError) as raised:
            validate_prompt(3)
        self.assertEqual(raised.exception.code, "PROMPT_NOT_STRING")


class CanonicalizationTests(unittest.TestCase):
    def test_key_order_does_not_change_hash(self) -> None:
        reordered = {
            "fields": [
                {"type": "enum", "options": ["left", "right", "forward"], "name": "move"},
                {"type": "bool", "name": "sprint"},
            ],
            "schema_id": "snake.v1",
        }
        other = {
            "schema_id": "snake.v1",
            "fields": [
                {"name": "move", "type": "enum", "options": ["left", "right", "forward"]},
                {"name": "sprint", "type": "bool"},
            ],
        }
        self.assertEqual(schema_hash(reordered), schema_hash(other))
        self.assertEqual(canonical_json(reordered), canonical_json(other))
        self.assertRegex(schema_hash(other), r"^[0-9a-f]{8}$")
        self.assertRegex(schema_sha256(other), r"^[0-9a-f]{64}$")

    def test_semantic_changes_change_hash(self) -> None:
        base = copy.deepcopy(VALID)
        changed_field_order = copy.deepcopy(base)
        changed_field_order["fields"].reverse()
        changed_name = copy.deepcopy(base)
        changed_name["fields"][0]["name"] = "action"
        changed_option_order = copy.deepcopy(base)
        changed_option_order["fields"][0]["options"].reverse()
        changed_bound = copy.deepcopy(base)
        changed_bound["fields"][2]["max"] = 64
        hashes = {
            schema_hash(base),
            schema_hash(changed_field_order),
            schema_hash(changed_name),
            schema_hash(changed_option_order),
            schema_hash(changed_bound),
        }
        self.assertEqual(len(hashes), 5)

    def test_canonical_shape(self) -> None:
        canonical = canonical_schema(VALID)
        self.assertEqual(list(canonical), ["schema_id", "fields"])
        self.assertEqual(
            list(canonical["fields"][0]), ["name", "type", "options"]
        )
        self.assertEqual(list(canonical["fields"][1]), ["name", "type"])
        self.assertEqual(
            list(canonical["fields"][2]),
            ["name", "type", "min", "max", "dtype"],
        )

    def test_descriptors(self) -> None:
        self.assertEqual(
            field_descriptor(VALID["fields"][0]),
            "move :: enum :: left | right | forward",
        )
        self.assertEqual(field_descriptor(VALID["fields"][1]), "sprint :: bool ::")
        self.assertEqual(
            field_descriptor(VALID["fields"][2]),
            "target_x :: number :: min=0 | max=63 | dtype=int",
        )


if __name__ == "__main__":
    unittest.main()
