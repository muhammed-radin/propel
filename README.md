# Propel

**LLMs write JSON as text and hope it parses. Propel predicts typed values
directly — 1–3 ms, zero syntax errors, any flat schema.**

Propel accepts a natural-language prompt plus a flat JSON schema and returns a
typed value for every field in one forward pass. It does not generate text,
does not parse JSON, and has no autoregressive loop. Output length is known
from the schema before inference begins.

> Status: **M1 complete, M2 approved, M3 complete.** The repository contains
> frozen specs, the deterministic `snake.v1` dataset, the byte-level BPE
> tokenizer, the ≈2.0M-parameter PyTorch model, and a 500-sample overfit proof.
> No production training or export has started.

## What is implemented

| Area | Status |
| --- | --- |
| Frozen I/O contract | `specs/io_contract.md` |
| Frozen schema format, hashing, descriptors | `specs/schema_format.md`, `data/schema.py` |
| Architecture and parameter budget | `specs/architecture.md` |
| Snake oracle semantics | `specs/snake_domain.md` |
| Prompt perturbation | `data/perturb.py` |
| Schema augmentation | `data/augment.py` |
| Deterministic dataset builder | `data/build_dataset.py` |
| 20k snake samples + held-out eval sets | `data/out/snake/` (generated) |
| 50-sample human inspection | `data/samples/snake_inspection.jsonl`, `manifests/m2_inspection.md` |
| Tests | `tests/` (active M1–M3 tests, 2 milestone skips) |
| Tokenizer / model / training | M3 complete; `manifests/m3_overfit.json` |

## Quick start

```bash
# M1/M2 data pipeline (standard library only)
python -m data.build_dataset
python -m unittest discover -s tests -v

# M3 tokenizer and model
pip install -r requirements.txt
python -m tokenizer.train_bpe
python -m train.train --overfit 500 --steps 1500 --batch-size 32 --lr 3e-4 \
  --dropout 0.0 --weight-decay 0.0 --warmup 50 --eval-every 250 \
  --number-loss huber --number-weight 5
```

M1/M2 use only the standard library. M3 adds PyTorch and Hugging Face
`tokenizers`; the current CPU environment uses Python 3.14 and runs the
overfit test in minutes.

## M2 dataset at a glance

- 2,500 unique snake states × 8 distinct paraphrases = **20,000** main samples.
- Splits by **template family**, not by sample: 24 train / 3 val / 3 test
  families (80/10/10), giving 15,968 / 2,016 / 2,016 records.
- `unseen_option.jsonl`: 500 samples with `port` / `starboard` / `ahead`
  option labels that never appear in training.
- `unseen_schema.jsonl`: 500 samples with the held-out `snake.alt.v1` schema
  (`motion`, `boost_flag`, `aim_x`, `aim_y`), whose field names are absent
  from the training alias table.
- Every prompt is passed through synonym substitution, clause reordering,
  numeric surface variation, and optional filler insertion.
- Training schemas are augmented per sample: field-order shuffle, field drop,
  rename, option-order shuffle, and option-count reduction.
- Validation, test, and benchmark schemas stay canonical.

The run manifest with SHA-256 hashes, seeds, label distributions, and
automated checks is at `manifests/snake_dataset_manifest.json`. The 50-record
inspection sample and review notes are at `data/samples/snake_inspection.jsonl`
and `manifests/m2_inspection.md`.

## M3 model at a glance

- Byte-level BPE, 8,192-token vocabulary, 128-token maximum. Decimal digits
  are split into single tokens after BPE so coordinates remain readable.
  All 21,050 prompts fit: 35–89 tokens, zero truncations.
- 1,991,363 parameters (hard ceiling 3.5M): 4 pre-LN Transformer blocks,
  `d=128`, 4 heads, FFN=512, bidirectional padding-masked attention.
- Schema fields become cross-attention queries from pooled descriptors plus
  type and field-index embeddings.
- Enum and bool heads are as specified. The number head keeps Gaussian
  `mu`/`log_sigma` for float/out-of-range fields and adds a 64-bin integer
  classifier for exact `0..63` coordinates. Pure regression produced
  off-by-one rounding errors on a diagnosed 100-sample run; this integer path
  is a documented deviation that leaves the typed head contract unchanged.
- The 500-sample overfit run reaches 100% field, all-fields, enum, bool, and
  number accuracy at step 1000 (1,720 fields, number MAE 0.0, final loss
  0.005). The command, checkpoint SHA-256, and pass flag are recorded in
  `manifests/m3_overfit.json`.

## Repository layout

```text
specs/       io_contract.md, schema_format.md, architecture.md, snake_domain.md
data/        schema.py, perturb.py, augment.py, build_dataset.py,
             generators/{snake,form,config}.py, distill.py
tokenizer/   train_bpe.py, bpe.py, tokenizer.json, js_port/bpe.js (M3/M5)
model/       encoder.py, schema_encoder.py, heads.py, propel.py (M3)
train/       train.py, data.py, losses.py, config.yaml, calibrate.py (M3/M5)
eval/        metrics.py, eval_unseen.py, fuzz_structure.py,
             bench_latency.js                        (M4/M6/M7)
export/      export_onnx.py, convert_tfjs.sh, verify_parity.py  (M5)
runtime/     propel.js, schema_compiler.js, demo/index.html      (M6)
tests/       contract, oracle, dataset, tokenizer-parity, calibration
manifests/   run manifests + model_manifest.json (M5)
```

## Frozen decisions

The I/O contract, schema format, enum-head design, and split policy are
frozen. Deviating from them requires explicit approval. The two M2 decisions
were approved before M3:

1. `target_x` / `target_y` are the **apple coordinates**, not the next head
   cell.
2. The sprint rule is `Manhattan distance >= 32 AND >= 2 legal moves`; it is
   restated in every prompt.

The M2 inspection report also flags the 20%-of-schema_ids holdout policy and
the 128-token prompt-fit check that must happen in M3.

## Non-goals (v1)

No arrays, nested objects, free-form strings, image/audio/video input,
multi-turn memory, or streaming/partial results. The validator rejects all of
them at schema-compile time.

## Next milestone

M4: run the full training schedule on the 20k snake dataset, then evaluate on
the held-out val/test splits and the unseen-option/unseen-schema sets. M3 is
complete; full training has not started.
