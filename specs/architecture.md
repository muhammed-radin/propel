# Propel Architecture (v1)

Status: design frozen for M1. No model code is implemented yet. This
document exists so the M3 implementation has one unambiguous reference.

## 1. Overview

Propel maps `(prompt, flat schema)` to a typed flat result in one forward
pass. It never generates text. The schema tells the model which slots exist;
the prompt supplies the evidence; a per-field cross-attention readout turns
prompt memory into one vector per field; small typed heads emit values and
scores.

```text
prompt ──► byte-level BPE ──► embeddings + positions
                                  │
                                  ▼
                       4 × pre-LN Transformer
                       d=128, 4 heads, FFN=512, GELU
                                  │
                            memory [T,128]
                                  ▲
                                  │ cross-attention
schema ──► descriptors ──► pooled embeddings + type + index
                                  │
                             q_i [128] per field
                                  │
                    ┌─────────────┼─────────────┐
                    ▼             ▼             ▼
                  enum          bool         number
                    │             │             │
                    ▼             ▼             ▼
                result/score  result/score  result/score
```

## 2. Tokenizer

- Byte-level BPE.
- Vocabulary size 8192.
- Maximum sequence length 128 tokens.
- Trained on the combined domain corpora plus schema descriptor text.
- The same tokenizer is used for prompts and schema descriptors.
- Truncation is from the right; `verbose.tokens` is the post-truncation
  count.
- The Python tokenizer is the reference implementation. The JS runtime ships
  a faithful port and a 10k-string parity test (Section 8.2 of the
  engineering specification).

## 3. Text encoder

| Item | Value |
| --- | --- |
| Blocks | 4 |
| Hidden width `d` | 128 |
| Attention heads | 4 (head width 32) |
| FFN width | 512 |
| Activation | GELU |
| Normalization | Pre-LayerNorm |
| Dropout | 0.1 train / 0 inference |
| Position embeddings | Learnable, max 128 |
| Output | `memory [T, 128]` + attention mask |

Attention uses a causal mask? **No.** The full prompt is available before
any prediction is made. The encoder is bidirectional; only padding is
masked. This is important because a field may refer to text that appears
after the field's mention. The task is structured prediction, not language
modeling.

## 4. Schema encoder

For each field `i`:

1. Build the descriptor string defined in `schema_format.md` Section 5.
2. Tokenize with the shared BPE tokenizer.
3. Look up token embeddings, apply the field-descriptor attention mask, and
   masked-mean-pool to a 128-vector.
4. Add a learnable type embedding (`enum`, `bool`, `number`).
5. Add a learnable field-index embedding, clipped to index 63.
6. Result: `q_i ∈ R^128`.

The schema query cache key is the canonical schema hash plus a canonical
schema equality check. Compilation happens once per distinct schema per page
load/inference process.

## 5. Cross-attention readout

One multi-head cross-attention layer:

- Query: `q_i` (one query per field).
- Keys/values: text `memory [T, 128]`.
- 4 heads, head width 32, pre-LN residual, FFN? The single cross-attention
  layer is attention + residual + LayerNorm only; no extra FFN, to stay
  inside the parameter budget.
- Output: `q'_i ∈ R^128`.

Fields share the text memory but have independent queries. This is the
mechanism that lets the model serve schemas it has not seen: the query asks
for the information that field needs.

## 6. Typed heads

All heads consume `q'_i`. Enum heads are content-based and order-invariant;
they must not use a positional linear classifier.

### 6.1 Enum

For option `j`:

```text
e_j     = masked mean of the BPE token embeddings of option text
logit_j = (W_q q'_i) · (W_o e_j) / sqrt(128)
```

- `W_q`, `W_o`: 128×128.
- Softmax over the field's valid options only.
- Option order may not change the probability assigned to each option text.
- `score[field]` is an object keyed by option text in schema order.
- The option encoder is shared across fields and schemas.

### 6.2 Bool

```text
p_true = sigmoid(w · q'_i + b)
```

- `w ∈ R^128`, `b ∈ R`.
- `score[field] = { "p_true": p_true }`.

### 6.3 Number

```text
mu, log_sigma = W_mu q'_i + b_mu, W_sigma q'_i + b_sigma
```

- Targets are normalized: `z = (x - min) / (max - min)`.
- Training uses Gaussian NLL on `z`.
- Inference denormalizes:
  - `value = mu * (max - min) + min`
  - `std = exp(log_sigma) * (max - min)`
- `dtype == "int"` result: `round(value)`, clamped to `[min, max]`.
- `dtype == "float"` result: `value`, clamped to `[min, max]`.
- `score[field] = { "value": value, "std": std }` in original units.
- `std` is always non-negative.

## 7. Parameter budget

| Component | Parameters |
| --- | ---: |
| Token embeddings 8192×128 | 1,048,576 |
| Position embeddings 128×128 | 16,384 |
| 4 Transformer blocks | 4 × (attention ≈ 65,920 + FFN ≈ 131,584) ≈ 790,016 |
| Schema encoder projection/pool norm | ≈ 16,512 |
| Type embeddings 3×128 | 384 |
| Field-index embeddings 64×128 | 8,192 |
| Cross-attention | ≈ 66,048 |
| Enum W_q/W_o | 32,768 |
| Bool head | 129 |
| Number head | 258 |
| **Total** | **≈ 2.0M** |

Hard ceiling: 3.5M parameters. If an implementation exceeds 3.5M, stop and
report before training. Target is ≤ 3.0M.

## 8. Training objective

For each sample, only fields present in the (possibly augmented) schema
contribute loss. The total is the mean over present fields.

| Field type | Loss |
| --- | --- |
| enum | Cross-entropy over valid options only |
| bool | Binary cross-entropy |
| number | Gaussian NLL on normalized target using `(mu, log_sigma)` |

Fallback for number instability: Huber on `mu` plus MSE on `log_sigma`.
Optional type-prediction auxiliary at weight 0.1. Dropped fields contribute
zero.

Hyperparameters (frozen for M3/M4 unless a metric miss is diagnosed):
AdamW, weight decay 0.01, LR 3e-4, 2000-step warmup, cosine decay to 1e-5,
batch 128, 100k steps, bf16 autocast with fp32 fallback, grad clip 1.0,
dropout 0.1, truncated-normal init 0.02.

## 9. Calibration

- Collect logits on a held-out calibration set.
- Fit one temperature `T` per field type (enum, bool, number) by minimizing
  NLL.
- Apply `T` before softmax/sigmoid at inference.
- Temperatures live in `model_manifest.json`.
- Per-type, never per-schema; otherwise unseen schemas cannot be served
  correctly.

## 10. Export and runtime

Primary path:

```text
PyTorch checkpoint
  → ONNX (opset 17, dynamic batch/sequence)
  → onnx2tf → TF SavedModel
  → tensorflowjs_converter --quantize_uint8
  → model.json + *.bin
```

Fallback: PyTorch → LiteRT → `.tflite` → `@tensorflow/tfjs-tflite`.

The runtime bundles `tokenizer.json`, `model_manifest.json`, calibration
temperatures, model SHA-256, and parameter count. JS↔Python tokenizer parity
must be 100% on 10k strings. JS↔Python model parity must be ≤1e-3 max
absolute difference on 500 samples.

Runtime behavior:

- Validate the schema at load/compile time.
- Compile and cache schema queries by canonical schema hash.
- Warm up with 5 dummy inferences at load.
- Single-shot inference; no batching in v1.
- Assemble `result` in schema field order from typed head outputs.
- Never return partial results.

## 11. Why this direction is fast

Complexity is dominated by the text encoder: `O(T^2 d)` with `T ≤ 128`,
which is tiny at `d=128`. Field count affects only the cross-attention
queries and small heads: `O(F T d)`. There is no autoregressive loop, no
KV-cache growth, no JSON parser, and no token-by-token sampling. Output
length is known from the schema before the forward pass.

## 12. Open implementation decisions (tracked for M2 approval)

These do not change the frozen I/O contract, enum-head design, or split
policy, but they should be acknowledged:

1. Number field descriptors include `min`, `max`, and `dtype`; bool
   descriptors retain a trailing `::`. The engineering specification only
   shows the enum descriptor.
2. The schema hash is the first 8 hex characters of SHA-256 over canonical
   JSON, per Section 1.2's example.
3. The text encoder is bidirectional (padding-masked, not causal), because
   inference is single-shot structured prediction rather than generation.
4. Snake `target_x`/`target_y` are defined as the apple coordinates, not
   the next head cell. The oracle's `move` is the greedy next action. This
   is documented in `specs/snake_domain.md` for approval.
