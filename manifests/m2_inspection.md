# M2 Inspection Report — snake.v1

Status: **PASS, awaiting approval.** No model or training code has been run.

## Run

```text
python -m data.build_dataset
seed=20261204  split_seed=20261205  families=30  paraphrases=8
```

| Split | Records |
| --- | ---: |
| train | 15,968 |
| val | 2,016 |
| test | 2,016 |
| unseen_option | 500 |
| unseen_schema | 500 |
| inspection sample | 50 |

Main dataset = 2,500 unique states × 8 distinct paraphrases = 20,000.
Family split = 24 train / 3 val / 3 test families.

Manifest: `manifests/snake_dataset_manifest.json`.
Inspection sample: `data/samples/snake_inspection.jsonl`.

## Automated checks (all pass)

The builder aborts on any failure. For this run:

- Every schema passes the frozen validator.
- `targets` keys exactly equal schema field names, in schema order.
- Every target is type-correct, in range, and agrees with the canonical
  `oracle` after rename/alias mapping.
- Every enum target is present in the augmented option list.
- Every `meta.schema_hash` matches the emitted schema.
- No state or template family crosses a main split.
- Every main state has exactly 8 distinct prompts.
- Every prompt is ≤4096 characters.
- `unseen_option` and `unseen_schema` are non-empty and use schemas/options
  absent from training.
- 31 active unit tests pass; 2 milestone-placeholder tests are skipped
  (tokenizer parity M3/M5, calibration M5).

## Manual inspection (50 / 50)

I inspected the 50 records in `data/samples/snake_inspection.jsonl` across
train/val/test, across template families, and across augmented/canonical
schemas. For each record I recomputed the greedy move, the sprint flag, and
the apple coordinates from the prompt and compared them with `targets` and
`oracle`.

Result: **50 / 50 correct.**

Checks applied to each prompt:

- Head, heading, apple, body, coordinate legend, sprint policy, and greedy
  instruction are all present.
- Body is a contiguous chain whose first segment is directly behind the head.
- Coordinate pairs are unambiguous; body pairs use `12/34` or `(12, 34)`.
- All numeric surfaces are recoverable: decimal, zero-padded, English words,
  hex, `x=12, y=34`, `col 12, row 34`, `12 by 34`, `12/34`, `[12, 34]`.
- The sprint rule is stated with the same threshold used by the oracle.
- Option subsets always retain the correct move.
- Dropped fields are absent from `schema`/`targets` but present in `oracle`.
- Renamed fields remain valid, unique, and correctly mapped.
- Unseen-option prompts include the label legend; unseen-schema field names
  (`motion`, `boost_flag`, `aim_x`, `aim_y`) never occur in training aliases.

## Distribution snapshot

Main 20,000 samples:

| Metric | Value |
| --- | --- |
| Prompt characters | 298..455, mean 362.7 |
| Whitespace words | 52..79, mean 62.8 |
| Distinct prompts | 20,000 |
| Distinct prompts per state | 8 (min = max) |
| Move: forward / left / right | 50.2% / 26.6% / 23.1% |
| Sprint: false / true | 33.8% / 66.2% |
| `target_x` | min 0, max 63, mean 31.8 |
| `target_y` | min 0, max 63, mean 31.2 |
| Unique schema hashes in main | 7,459 |

## Issues found

No blocking data or schema defects were found.

Non-blocking notes:

1. **Token fit is not yet measurable.** The BPE tokenizer is an M3 artifact.
   Prompts are 298–455 characters / 52–79 words, which should fit 128 BPE
   tokens, but M3 must verify. A conservative whitespace-plus-punctuation
   proxy reaches 135 on a few main prompts and 147 on unseen-option prompts
   (which add the label legend). If the real tokenizer exceeds 128, shorten
   the label legend, filler clause, or body list before training.
2. **Move class skew.** Forward is 50.2%, left 26.6%, right 23.1%. This is a
   property of the greedy policy and random states, not a tuning target. The
   headline all-fields-correct metric will show whether it matters.
3. **Unseen-schema holdout is one variant.** The spec's 20%-of-schema_ids rule
   cannot be applied literally with one seed domain. M2 provides one held-out
   `snake.alt.v1` schema as infrastructure. The exact grouping policy needs
   approval before M4 adds form/config domains.
4. **Snake option count is 2..3.** The generic validator/augmenter supports
   2..16, but the snake domain has only three semantic directions. Fabricated
   direction labels were rejected on purpose.
5. **Sprint is 66% true.** The threshold (32) was chosen to leave a non-trivial
   minority; it is stated in every prompt and is not a hidden target.

## Decisions requiring approval

1. `target_x` / `target_y` = **apple coordinates**, not the next head cell.
2. Sprint = `Manhattan distance >= 32 AND >= 2 legal moves`, stated in every
   prompt.
3. The tail is treated as occupied for legality (conservative).
4. Snake enum option count varies 2..3, not up to 16.
5. `unseen_option` uses `port` / `starboard` / `ahead`; `unseen_schema` uses
   `motion` / `boost_flag` / `aim_x` / `aim_y`.
6. The 20%-of-schema_ids policy is deferred/approximated until there are
   enough schema families.

If these are approved, M3 can start: train BPE, implement the ≈2.0M-parameter
model, and run the 500-sample overfit test. No training has begun.
