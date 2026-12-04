# Propel I/O Contract (v1)

Status: **FROZEN at M1**. Changes require explicit approval under Section 12
of the engineering specification.

This document is normative. If implementation and this document disagree,
the implementation is wrong.

## 1. Request

```json
{
  "prompt": "string",
  "schema": {
    "schema_id": "snake.v1",
    "fields": [
      { "name": "move",     "type": "enum",   "options": ["left", "right", "forward"] },
      { "name": "sprint",   "type": "bool" },
      { "name": "target_x", "type": "number", "min": 0, "max": 63, "dtype": "int" },
      { "name": "target_y", "type": "number", "min": 0, "max": 63, "dtype": "int" }
    ]
  }
}
```

### 1.1 Prompt

- `prompt` is a string.
- Maximum accepted length is 4096 Unicode code points. Longer prompts are
  accepted and truncated by the model to 128 BPE tokens; the runtime reports
  the actual token count in `verbose.tokens`.
- An empty prompt is valid. The model is expected to return low-confidence
  scores.
- Prompts are never parsed as JSON and never evaluated as code.

### 1.2 Schema

The schema object is exactly:

```json
{
  "schema_id": "snake.v1",
  "fields": [ ... ]
}
```

- `schema_id`: non-empty string, at most 128 characters, matching
  `^[A-Za-z0-9][A-Za-z0-9_.-]*$`.
- `fields`: array of 1..64 field objects, in caller-defined order.
- Unknown keys anywhere in the schema object are rejected. The contract is
  frozen and strict; accepting unknown keys would make cache keys and
  cross-language parity ambiguous.
- Field names match `^[a-zA-Z_][a-zA-Z0-9_]{0,31}$` and are unique within a
  schema (case-sensitive).
- Field order is semantically significant for output assembly. It is not
  significant for the enum head.

Field objects:

| `type` | Required keys | Forbidden keys |
| --- | --- | --- |
| `enum` | `name`, `type`, `options` | `min`, `max`, `dtype` |
| `bool` | `name`, `type` | `options`, `min`, `max`, `dtype` |
| `number` | `name`, `type`, `min`, `max`, `dtype` | `options` |

Enum:

- `options` is an array of 2..16 unique strings.
- Each option is 1..32 characters.
- Option order is preserved in `score` key order but must not affect the
  model's probabilities (the enum head is order-invariant by construction).

Bool:

- No additional keys.

Number:

- `min` and `max` are finite JSON numbers, inclusive.
- `min < max` is required.
- `dtype` is `"int"` or `"float"`.
- For `dtype == "int"`, `min` and `max` are integers and
  `max - min >= 1`; the range therefore contains at least two representable
  integers.
- For `dtype == "float"`, `min` and `max` are finite and `min < max`.

## 2. Response

The response is exactly:

```json
{
  "result": {
    "move": "left",
    "sprint": false,
    "target_x": 12,
    "target_y": 34
  },
  "score": {
    "move":     { "left": 0.79, "right": 0.03, "forward": 0.18 },
    "sprint":   { "p_true": 0.12 },
    "target_x": { "value": 12.4, "std": 0.9 },
    "target_y": { "value": 33.7, "std": 1.1 }
  },
  "verbose": {
    "ms_total": 1.8,
    "ms_encode": 1.1,
    "ms_fields": 0.4,
    "tokens": 47,
    "schema_hash": "a3f9c2e1",
    "model_version": "propel-0.1.0-int8",
    "backend": "wasm"
  }
}
```

### 2.1 `result`

- `result` contains exactly the schema's field names, in the schema's field
  order, with no missing and no extra keys. Missing or extra keys is a hard
  runtime error; partial results are never returned.
- `enum`: the selected option string, exactly as supplied in the schema.
- `bool`: a JSON boolean.
- `number` with `dtype == "int"`: a JSON integer obtained by
  `round(mu * (max - min) + min)`, clamped to `[min, max]`.
- `number` with `dtype == "float"`: a JSON number equal to the denormalized
  mean, clamped to `[min, max]`.
- Values are typed according to the declared field type. The model must
  never emit an out-of-range number or an option not present in the schema.

### 2.2 `score`

`score` keys exactly match the schema's field names, in schema order.

- `enum`: an object with one key per declared option, in the schema's option
  order. Values are calibrated probabilities in `[0, 1]` that sum to 1
  (within floating-point tolerance).
- `bool`: `{ "p_true": p }` with calibrated `p` in `[0, 1]`.
- `number`: `{ "value": mu, "std": sigma }` in original units.
  - `value` is the denormalized Gaussian mean, not the rounded result.
  - `std` is the denormalized standard deviation, `>= 0`.

Calibration is applied before exposing these numbers. Uncalibrated
softmax/sigmoid output does not satisfy this contract (Section 6 and 7 of
the engineering specification).

### 2.3 `verbose`

Debugging only. Application logic must never branch on these values.

| Key | Type | Meaning |
| --- | --- | --- |
| `ms_total` | number | Wall-clock inference time. |
| `ms_encode` | number | Text encoding time. |
| `ms_fields` | number | Schema readout + head time. |
| `tokens` | integer | Actual BPE token count after truncation. |
| `schema_hash` | string | 8 lowercase hex characters, see `schema_format.md`. |
| `model_version` | string | Exported model version string. |
| `backend` | string | `"wasm"` or `"webgl"`. |

## 3. Validation and failure behavior

Schemas are validated when the runtime loads or when a schema is first
compiled, not lazily during value assembly. An invalid schema throws before
inference. The Python reference implementation raises `SchemaError` with:

```json
{
  "code": "ENUM_TOO_FEW_OPTIONS",
  "path": "schema.fields[0].options",
  "message": "enum field 'move' must declare at least 2 options"
}
```

Codes are stable and covered by `tests/test_io_contract.py`. The JS runtime
throws an `Error` whose message begins with `Propel schema error [CODE]`
followed by ` at <path>: <message>` and exposes `code`, `path`, and
`message` properties.

Inference errors do not produce partial `result` objects. If the model
cannot produce a complete result, the call rejects/throws.

## 4. Non-goals enforced by the contract

- No array-valued fields.
- No nested object fields.
- No free-form string fields.
- No image, audio, or video input.
- No conversation memory.
- No streaming or partial results.

The validator rejects every one of these at schema-compile time.

## 5. Determinism

Given the same model weights, backend, and input, `result` and `score` must
be deterministic. `verbose.ms_*` are timing measurements and are explicitly
not deterministic.
