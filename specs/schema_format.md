# Propel Schema Format (v1)

Status: **FROZEN at M1**. This file defines the exact schema language,
canonicalization, descriptor strings, and schema hash used by the Python
reference and the JS runtime.

## 1. Grammar

A schema is a JSON object:

```json
{
  "schema_id": "snake.v1",
  "fields": [
    { "name": "move",     "type": "enum",   "options": ["left", "right", "forward"] },
    { "name": "sprint",   "type": "bool" },
    { "name": "target_x", "type": "number", "min": 0, "max": 63, "dtype": "int" }
  ]
}
```

### 1.1 JSON Schema

The following JSON Schema describes the accepted shape. Cross-field
constraints that JSON Schema cannot express (unique field names, integer
bounds for `dtype: "int"`) are enforced by the validator described in
Section 2.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://propel.dev/schemas/v1/schema.json",
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_id", "fields"],
  "properties": {
    "schema_id": {
      "type": "string",
      "minLength": 1,
      "maxLength": 128,
      "pattern": "^[A-Za-z0-9][A-Za-z0-9_.-]*$"
    },
    "fields": {
      "type": "array",
      "minItems": 1,
      "maxItems": 64,
      "items": { "$ref": "#/$defs/field" }
    }
  },
  "$defs": {
    "field": {
      "oneOf": [
        { "$ref": "#/$defs/enumField" },
        { "$ref": "#/$defs/boolField" },
        { "$ref": "#/$defs/numberField" }
      ]
    },
    "name": {
      "type": "string",
      "pattern": "^[a-zA-Z_][a-zA-Z0-9_]{0,31}$"
    },
    "enumField": {
      "type": "object",
      "additionalProperties": false,
      "required": ["name", "type", "options"],
      "properties": {
        "name": { "$ref": "#/$defs/name" },
        "type": { "const": "enum" },
        "options": {
          "type": "array",
          "minItems": 2,
          "maxItems": 16,
          "uniqueItems": true,
          "items": { "type": "string", "minLength": 1, "maxLength": 32 }
        }
      }
    },
    "boolField": {
      "type": "object",
      "additionalProperties": false,
      "required": ["name", "type"],
      "properties": {
        "name": { "$ref": "#/$defs/name" },
        "type": { "const": "bool" }
      }
    },
    "numberField": {
      "type": "object",
      "additionalProperties": false,
      "required": ["name", "type", "min", "max", "dtype"],
      "properties": {
        "name": { "$ref": "#/$defs/name" },
        "type": { "const": "number" },
        "min": { "type": "number" },
        "max": { "type": "number" },
        "dtype": { "enum": ["int", "float"] }
      }
    }
  }
}
```

## 2. Semantic validation rules

A schema is valid only if all of the following hold. Validation is strict:
unknown keys are errors, not warnings.

1. The top level has exactly `schema_id` and `fields`.
2. `schema_id` matches `^[A-Za-z0-9][A-Za-z0-9_.-]*$`, length 1..128.
3. `fields` has 1..64 entries.
4. Every field name matches `^[a-zA-Z_][a-zA-Z0-9_]{0,31}$` and names are
   unique (case-sensitive).
5. Every `type` is one of `enum`, `bool`, `number`.
6. `enum` fields have exactly the keys `name`, `type`, `options`.
   `options` has 2..16 unique strings, each 1..32 Unicode code points.
7. `bool` fields have exactly the keys `name`, `type`.
8. `number` fields have exactly the keys `name`, `type`, `min`, `max`,
   `dtype`.
   - `min`, `max`, and (for integer ranges) `dtype` are finite.
   - `min < max`.
   - `dtype` is `"int"` or `"float"`.
   - If `dtype == "int"`, both bounds are integers and `max - min >= 1`.
9. JSON `NaN`, `Infinity`, and `-Infinity` are rejected.
10. No field may be an array, object, or free-form string; those types do
    not exist in v1.

### 2.1 Stable error codes

The Python validator raises `SchemaError(code, path, message)`. The JS
runtime throws an `Error` carrying the same three values. Current codes:

| Code | Meaning |
| --- | --- |
| `SCHEMA_NOT_OBJECT` | Schema is not a JSON object. |
| `SCHEMA_UNKNOWN_KEY` | Unknown key in schema or field object. |
| `SCHEMA_ID_MISSING` | `schema_id` absent. |
| `SCHEMA_ID_INVALID` | `schema_id` wrong type/length/pattern. |
| `FIELDS_MISSING` | `fields` absent. |
| `FIELDS_NOT_ARRAY` | `fields` is not an array. |
| `FIELD_COUNT` | Field count outside 1..64. |
| `FIELD_NOT_OBJECT` | A field entry is not an object. |
| `FIELD_NAME_MISSING` | Field has no `name`. |
| `FIELD_NAME_INVALID` | Field name fails the pattern. |
| `FIELD_NAME_DUPLICATE` | Field name repeats within the schema. |
| `FIELD_TYPE_MISSING` | Field has no `type`. |
| `FIELD_TYPE_INVALID` | `type` is not enum/bool/number. |
| `FIELD_UNKNOWN_KEY` | Unknown key for the field's type. |
| `ENUM_OPTIONS_MISSING` | Enum field has no `options`. |
| `ENUM_OPTIONS_NOT_ARRAY` | `options` is not an array. |
| `ENUM_OPTION_COUNT` | Option count outside 2..16. |
| `ENUM_OPTION_INVALID` | Option is not a 1..32 character string. |
| `ENUM_OPTION_DUPLICATE` | Duplicate option text. |
| `NUMBER_BOUNDS_MISSING` | Number field lacks `min`/`max`. |
| `NUMBER_BOUND_INVALID` | Bound is not a finite number. |
| `NUMBER_RANGE_INVALID` | `min >= max`. |
| `NUMBER_DTYPE_INVALID` | `dtype` is not int/float. |
| `NUMBER_INT_BOUND_INVALID` | `dtype == int` but a bound is not integral. |
| `NUMBER_INT_RANGE_TOO_SMALL` | `dtype == int` and `max - min < 1`. |

## 3. Canonicalization

The canonical form is used for hashing, caching, and cross-language tests.
It preserves declared field order and declared option order, but fixes
object key order.

```text
schema        := {"schema_id": <string>, "fields": [<field>, ...]}
enum field    := {"name": <string>, "type": "enum", "options": [<string>, ...]}
bool field    := {"name": <string>, "type": "bool"}
number field  := {"name": <string>, "type": "number", "min": <number>,
                  "max": <number>, "dtype": "int"|"float"}
```

Serialization rules:

- UTF-8, no BOM.
- No insignificant whitespace: `,` and `:` separators only.
- Key order exactly as shown above.
- Strings use JSON escaping with non-ASCII characters emitted as UTF-8
  (`ensure_ascii=False` in Python).
- Number formatting follows ECMAScript `JSON.stringify` for the value:
  integers without a decimal point; finite floats in shortest round-trip
  form. Python uses `json.dumps(..., allow_nan=False)` and the generator
  only emits integers in v1 seed schemas. Cross-language float parity for
  arbitrary float bounds is covered by the parity test in M5.

## 4. Schema hash

```text
schema_hash = lowercase_hex(sha256(canonical_json_bytes))[0:8]
```

- Exactly 8 lowercase hex characters, matching `^[0-9a-f]{8}$`.
- It depends on `schema_id`, field order, field names, types, options, and
  numeric bounds.
- It does **not** depend on JSON object key order, whitespace, or the
  `verbose` timing fields.
- 8 hex characters is a 32-bit identifier. The runtime cache compares the
  canonical schema as well as the hash, so a collision cannot return the
  wrong compiled queries. The full 64-character SHA-256 is available in
  debug builds.
- The Python reference implementation is in `data/schema.py`.

## 5. Field descriptors

The schema encoder consumes one descriptor string per field:

| Type | Descriptor |
| --- | --- |
| `enum` | `<name> :: enum :: <opt1> \| <opt2> \| ...` |
| `bool` | `<name> :: bool ::` |
| `number` | `<name> :: number :: min=<min> \| max=<max> \| dtype=<dtype>` |

Notes:

- The literal separator is space-colon-colon-space (`" :: "`).
- The enum option separator is space-pipe-space (`" | "`).
- Descriptors are tokenized with the same byte-level BPE tokenizer as the
  prompt. They are not normalized, lowercased, or stripped.
- The trailing `" ::"` for `bool` is intentional: it keeps the descriptor
  shape regular. The number metadata is included because range and dtype
  are part of the field definition and are useful conditioning signal.
- Descriptor token sequences are cached per schema; they are not rebuilt on
  each inference.

This is an implementation decision within the frozen schema format. It is
called out in the M2 approval report because the engineering specification
only shows the enum descriptor explicitly.

## 6. Schema augmentation (training only)

Augmentation is applied by `data/augment.py` and must preserve every
invariant in this document.

- Field order may be shuffled.
- Fields may be dropped. At least one field remains. Targets for dropped
  fields remain available in the sample's `oracle` object.
- Field names may be replaced by aliases from a synonym table, provided the
  new names are valid and unique.
- Enum option order may be shuffled.
- Enum option count may be reduced to a subset of at least 2 options, and
  the correct target option must remain present.
- Enum option count is not increased with fabricated options for the snake
  domain, because fabricated direction labels have no defined semantics.
  The generic validator and augmentation API support 2..16 options; the
  snake generator exercises 2..3. Form/config domains will exercise larger
  enums in M4.
- Validation (Section 2) runs on the augmented schema before emission.

Validation, test, and benchmark schemas are never augmented with dropped
fields or renamed fields. They use the canonical schema for the domain, or
a deliberately held-out schema variant for the unseen-schema split.

## 7. Split policy

Splits are partitioned by **template family**, not by sample:

- `train` 80%, `val` 10%, `test` 10% of families.
- Every paraphrase of a state rendered by the same family stays in that
  family's split.
- A state is owned by exactly one family for the lifetime of the dataset.
- Unseen-schema and unseen-option evaluation sets are built from schema
  variants that never appear in training. See `specs/snake_domain.md` for
  the M2 implementation and `manifests/` for the per-run manifest.
