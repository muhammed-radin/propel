"""Strict schema validation, canonicalization, and hashing for Propel v1.

This module is the Python reference implementation of specs/schema_format.md.
It deliberately depends only on the standard library so data generation and
tests run on a bare Python install.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Mapping

SCHEMA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
FIELD_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,31}$")

MAX_FIELDS = 64
MIN_ENUM_OPTIONS = 2
MAX_ENUM_OPTIONS = 16
MAX_OPTION_CHARS = 32
MAX_SCHEMA_ID_CHARS = 128
MAX_PROMPT_CHARS = 4096


class SchemaError(ValueError):
    """A stable, machine-readable schema validation error."""

    def __init__(self, code: str, path: str, message: str) -> None:
        self.code = code
        self.path = path
        self.message = message
        super().__init__(f"{code} at {path}: {message}")

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "path": self.path, "message": self.message}


def _fail(code: str, path: str, message: str) -> None:
    raise SchemaError(code, path, message)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return _is_number(value) and math.isfinite(value)


def _check_unknown_keys(
    obj: Mapping[str, Any], allowed: set[str], path: str, code: str
) -> None:
    for key in obj:
        if key not in allowed:
            _fail(code, f"{path}.{key}", f"unknown key {key!r}")


def validate_prompt(prompt: Any) -> None:
    """Validate the prompt envelope. Empty prompts are allowed."""
    if not isinstance(prompt, str):
        raise SchemaError("PROMPT_NOT_STRING", "prompt", "prompt must be a string")
    # The contract accepts longer prompts and truncates them; this is only a
    # sanity guard against accidental binary payloads.
    if len(prompt) > MAX_PROMPT_CHARS * 16:
        raise SchemaError(
            "PROMPT_TOO_LONG",
            "prompt",
            f"prompt exceeds {MAX_PROMPT_CHARS * 16} characters; "
            "the model only reads 128 tokens",
        )


def validate_schema(schema: Any) -> None:
    """Raise SchemaError unless *schema* satisfies specs/schema_format.md."""
    if not isinstance(schema, dict):
        _fail("SCHEMA_NOT_OBJECT", "schema", "schema must be a JSON object")

    _check_unknown_keys(schema, {"schema_id", "fields"}, "schema", "SCHEMA_UNKNOWN_KEY")

    if "schema_id" not in schema:
        _fail("SCHEMA_ID_MISSING", "schema.schema_id", "schema_id is required")
    schema_id = schema["schema_id"]
    if not isinstance(schema_id, str):
        _fail("SCHEMA_ID_INVALID", "schema.schema_id", "schema_id must be a string")
    if not (1 <= len(schema_id) <= MAX_SCHEMA_ID_CHARS):
        _fail(
            "SCHEMA_ID_INVALID",
            "schema.schema_id",
            f"schema_id length must be 1..{MAX_SCHEMA_ID_CHARS}",
        )
    if not SCHEMA_ID_RE.match(schema_id):
        _fail(
            "SCHEMA_ID_INVALID",
            "schema.schema_id",
            "schema_id must match ^[A-Za-z0-9][A-Za-z0-9_.-]*$",
        )

    if "fields" not in schema:
        _fail("FIELDS_MISSING", "schema.fields", "fields is required")
    fields = schema["fields"]
    if not isinstance(fields, list):
        _fail("FIELDS_NOT_ARRAY", "schema.fields", "fields must be an array")
    if not (1 <= len(fields) <= MAX_FIELDS):
        _fail(
            "FIELD_COUNT",
            "schema.fields",
            f"field count must be 1..{MAX_FIELDS}, got {len(fields)}",
        )

    seen_names: set[str] = set()
    for index, field in enumerate(fields):
        _validate_field(field, f"schema.fields[{index}]", seen_names)


def _validate_field(field: Any, path: str, seen_names: set[str]) -> None:
    if not isinstance(field, dict):
        _fail("FIELD_NOT_OBJECT", path, "field must be a JSON object")

    if "name" not in field:
        _fail("FIELD_NAME_MISSING", f"{path}.name", "field name is required")
    name = field["name"]
    if not isinstance(name, str):
        _fail("FIELD_NAME_INVALID", f"{path}.name", "field name must be a string")
    if not FIELD_NAME_RE.match(name):
        _fail(
            "FIELD_NAME_INVALID",
            f"{path}.name",
            "field name must match ^[a-zA-Z_][a-zA-Z0-9_]{0,31}$",
        )
    if name in seen_names:
        _fail(
            "FIELD_NAME_DUPLICATE",
            f"{path}.name",
            f"duplicate field name {name!r}",
        )
    seen_names.add(name)

    if "type" not in field:
        _fail("FIELD_TYPE_MISSING", f"{path}.type", "field type is required")
    field_type = field["type"]
    if field_type not in {"enum", "bool", "number"}:
        _fail(
            "FIELD_TYPE_INVALID",
            f"{path}.type",
            f"field type must be enum, bool, or number; got {field_type!r}",
        )

    if field_type == "enum":
        _validate_enum_field(field, path)
    elif field_type == "bool":
        _validate_bool_field(field, path)
    else:
        _validate_number_field(field, path)


def _validate_enum_field(field: Mapping[str, Any], path: str) -> None:
    _check_unknown_keys(
        field, {"name", "type", "options"}, path, "FIELD_UNKNOWN_KEY"
    )
    if "options" not in field:
        _fail("ENUM_OPTIONS_MISSING", f"{path}.options", "enum options are required")
    options = field["options"]
    if not isinstance(options, list):
        _fail("ENUM_OPTIONS_NOT_ARRAY", f"{path}.options", "options must be an array")
    if not (MIN_ENUM_OPTIONS <= len(options) <= MAX_ENUM_OPTIONS):
        _fail(
            "ENUM_OPTION_COUNT",
            f"{path}.options",
            f"enum option count must be {MIN_ENUM_OPTIONS}..{MAX_ENUM_OPTIONS}, "
            f"got {len(options)}",
        )
    seen: set[str] = set()
    for index, option in enumerate(options):
        option_path = f"{path}.options[{index}]"
        if not isinstance(option, str):
            _fail("ENUM_OPTION_INVALID", option_path, "option must be a string")
        if not (1 <= len(option) <= MAX_OPTION_CHARS):
            _fail(
                "ENUM_OPTION_INVALID",
                option_path,
                f"option length must be 1..{MAX_OPTION_CHARS}",
            )
        if option in seen:
            _fail(
                "ENUM_OPTION_DUPLICATE",
                option_path,
                f"duplicate option {option!r}",
            )
        seen.add(option)


def _validate_bool_field(field: Mapping[str, Any], path: str) -> None:
    _check_unknown_keys(field, {"name", "type"}, path, "FIELD_UNKNOWN_KEY")


def _validate_number_field(field: Mapping[str, Any], path: str) -> None:
    _check_unknown_keys(
        field, {"name", "type", "min", "max", "dtype"}, path, "FIELD_UNKNOWN_KEY"
    )
    for bound in ("min", "max"):
        if bound not in field:
            _fail(
                "NUMBER_BOUNDS_MISSING",
                f"{path}.{bound}",
                f"number field requires {bound}",
            )
        if not _is_finite_number(field[bound]):
            _fail(
                "NUMBER_BOUND_INVALID",
                f"{path}.{bound}",
                f"{bound} must be a finite JSON number",
            )

    low, high = field["min"], field["max"]
    if not low < high:
        _fail(
            "NUMBER_RANGE_INVALID",
            f"{path}",
            f"requires min < max, got {low!r} >= {high!r}",
        )

    if "dtype" not in field:
        _fail("NUMBER_DTYPE_INVALID", f"{path}.dtype", "dtype is required")
    dtype = field["dtype"]
    if dtype not in {"int", "float"}:
        _fail(
            "NUMBER_DTYPE_INVALID",
            f"{path}.dtype",
            f"dtype must be 'int' or 'float', got {dtype!r}",
        )
    if dtype == "int":
        if not isinstance(low, int) or isinstance(low, bool):
            _fail(
                "NUMBER_INT_BOUND_INVALID",
                f"{path}.min",
                "dtype 'int' requires an integer min",
            )
        if not isinstance(high, int) or isinstance(high, bool):
            _fail(
                "NUMBER_INT_BOUND_INVALID",
                f"{path}.max",
                "dtype 'int' requires an integer max",
            )
        if high - low < 1:
            _fail(
                "NUMBER_INT_RANGE_TOO_SMALL",
                f"{path}",
                "dtype 'int' requires max - min >= 1",
            )


def canonical_schema(schema: Any) -> dict[str, Any]:
    """Return a validated schema in canonical key order.

    Field order and option order are preserved. Object key order is fixed so
    hashing is independent of how the caller serialized the JSON.
    """
    validate_schema(schema)
    out: dict[str, Any] = {
        "schema_id": schema["schema_id"],
        "fields": [],
    }
    for field in schema["fields"]:
        if field["type"] == "enum":
            out["fields"].append(
                {
                    "name": field["name"],
                    "type": "enum",
                    "options": list(field["options"]),
                }
            )
        elif field["type"] == "bool":
            out["fields"].append({"name": field["name"], "type": "bool"})
        else:
            out["fields"].append(
                {
                    "name": field["name"],
                    "type": "number",
                    "min": field["min"],
                    "max": field["max"],
                    "dtype": field["dtype"],
                }
            )
    return out


def canonical_json(schema: Any) -> str:
    """Canonical JSON serialization used for hashing and parity tests."""
    normalized = canonical_schema(schema)
    return json.dumps(
        normalized,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def canonical_bytes(schema: Any) -> bytes:
    return canonical_json(schema).encode("utf-8")


def schema_hash(schema: Any) -> str:
    """8 lowercase hex characters, per specs/schema_format.md."""
    return hashlib.sha256(canonical_bytes(schema)).hexdigest()[:8]


def schema_sha256(schema: Any) -> str:
    """Full digest for debug builds and collision-safe cache keys."""
    return hashlib.sha256(canonical_bytes(schema)).hexdigest()


def field_descriptor(field: Mapping[str, Any]) -> str:
    """Descriptor string consumed by the schema encoder.

    The field is assumed to have been validated already.
    """
    field_type = field["type"]
    if field_type == "enum":
        options = " | ".join(field["options"])
        return f"{field['name']} :: enum :: {options}"
    if field_type == "bool":
        return f"{field['name']} :: bool ::"
    if field_type == "number":
        return (
            f"{field['name']} :: number :: min={field['min']} | "
            f"max={field['max']} | dtype={field['dtype']}"
        )
    raise SchemaError(
        "FIELD_TYPE_INVALID",
        "schema.fields",
        f"unknown field type {field_type!r}",
    )


def schema_descriptors(schema: Any) -> list[str]:
    validate_schema(schema)
    return [field_descriptor(field) for field in schema["fields"]]


__all__ = [
    "SchemaError",
    "validate_schema",
    "validate_prompt",
    "canonical_schema",
    "canonical_json",
    "canonical_bytes",
    "schema_hash",
    "schema_sha256",
    "field_descriptor",
    "schema_descriptors",
]
