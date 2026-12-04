"""Build the deterministic snake.v1 oracle dataset.

Usage:
    python -m data.build_dataset --samples 20000 --paraphrases 8

Outputs JSONL splits, an inspection file, an unseen-option set, an
unseen-schema set, and a run manifest. No model code is involved.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .augment import AugmentConfig, augment_schema
from .generators import snake
from .schema import (
    SchemaError,
    canonical_schema,
    schema_hash,
    validate_prompt,
    validate_schema,
)

ROOT = Path(__file__).resolve().parents[1]
# These names are deliberately absent from FIELD_ALIASES so the held-out
# schema tests unseen field text, not just a new schema_id.
UNSEEN_FIELD_NAMES = {
    "move": "motion",
    "sprint": "boost_flag",
    "target_x": "aim_x",
    "target_y": "aim_y",
}
UNSEEN_FIELD_ORDER = ("target_y", "move", "sprint", "target_x")
CANONICAL_ORDER = ("move", "sprint", "target_x", "target_y")


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_line(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(_json_line(record))
            handle.write("\n")
            count += 1
    return count


def _reverse_renames(renames: dict[str, str]) -> dict[str, str]:
    return {new: old for old, new in renames.items()}


def _canonical_for_field(
    field_name: str,
    renames: dict[str, str],
    canonical_names: set[str],
) -> str:
    if field_name in canonical_names:
        return field_name
    return _reverse_renames(renames).get(field_name, field_name)


def _targets_from_oracle(
    schema: dict[str, Any],
    oracle: dict[str, Any],
    renames: dict[str, str],
    *,
    option_labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    reverse = _reverse_renames(renames)
    targets: dict[str, Any] = {}
    for field in schema["fields"]:
        name = field["name"]
        canonical = name if name in oracle else reverse.get(name, name)
        value = oracle[canonical]
        if field["type"] == "enum" and option_labels:
            value = option_labels.get(value, value)
        targets[name] = value
    return targets


def _check_targets(
    schema: dict[str, Any],
    targets: dict[str, Any],
    oracle: dict[str, Any],
    renames: dict[str, str],
    option_labels: dict[str, str] | None,
    errors: list[str],
    record_id: str,
) -> None:
    schema_names = [field["name"] for field in schema["fields"]]
    if list(targets.keys()) != schema_names:
        errors.append(
            f"{record_id}: targets keys {list(targets.keys())} != schema names {schema_names}"
        )
        return
    if list(oracle.keys()) != list(CANONICAL_ORDER):
        errors.append(f"{record_id}: oracle keys are {list(oracle.keys())}")

    for field in schema["fields"]:
        name = field["name"]
        value = targets[name]
        if field["type"] == "enum":
            if value not in field["options"]:
                errors.append(f"{record_id}: {name}={value!r} not in options")
            canonical = _canonical_for_field(name, renames, set(oracle))
            expected = oracle.get(canonical)
            if option_labels:
                expected = option_labels.get(expected, expected)
            if value != expected:
                errors.append(
                    f"{record_id}: {name}={value!r} disagrees with oracle {expected!r}"
                )
        elif field["type"] == "bool":
            if not isinstance(value, bool):
                errors.append(f"{record_id}: {name}={value!r} is not bool")
            canonical = _canonical_for_field(name, renames, set(oracle))
            if value != oracle.get(canonical):
                errors.append(f"{record_id}: {name} disagrees with oracle")
        else:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                errors.append(f"{record_id}: {name}={value!r} is not numeric")
                continue
            if field["dtype"] == "int" and not isinstance(value, int):
                errors.append(f"{record_id}: {name}={value!r} is not an int")
            if not (field["min"] <= value <= field["max"]):
                errors.append(
                    f"{record_id}: {name}={value!r} outside [{field['min']}, {field['max']}]"
                )
            canonical = _canonical_for_field(name, renames, set(oracle))
            if value != oracle.get(canonical):
                errors.append(f"{record_id}: {name} disagrees with oracle")


def _make_record(
    *,
    record_id: str,
    split: str,
    prompt: str,
    schema: dict[str, Any],
    targets: dict[str, Any],
    oracle: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": record_id,
        "split": split,
        "prompt": prompt,
        "schema": schema,
        "targets": targets,
        "oracle": oracle,
        "meta": meta,
    }


def _main_schema() -> dict[str, Any]:
    return canonical_schema(snake.snake_schema())


def _generate_main(
    *,
    samples: int,
    paraphrases: int,
    seed: int,
    split_seed: int,
    family_count: int,
    augment_config: AugmentConfig,
    augment_training: bool,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    states_count = samples // paraphrases
    if samples % paraphrases != 0:
        raise ValueError("--samples must be divisible by --paraphrases")

    families = snake.prompt_families(family_count)
    family_splits = snake.assign_family_splits(families, split_seed)
    family_sequence = snake.interleave_families(families, family_splits)
    canonical = _main_schema()

    splits: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    counters = collections.Counter()

    for state_index in range(states_count):
        state_rng = random.Random(f"{seed}:state:{state_index}")
        state = snake.make_state(state_rng)
        oracle = snake.oracle_values(state)
        family = family_sequence[state_index % len(family_sequence)]
        split = family_splits[family.family_id]

        prompts: list[str] = []
        for attempt in range(8):
            prompt_rng = random.Random(
                f"{seed}:prompt:{state_index}:{attempt}"
            )
            candidate_prompts = [
                snake.render_prompt(
                    state,
                    prompt_rng,
                    family,
                    variant_index=variant,
                )
                for variant in range(paraphrases)
            ]
            if len(set(candidate_prompts)) == paraphrases:
                prompts = candidate_prompts
                break
        if len(prompts) != paraphrases:
            raise RuntimeError(
                f"could not produce {paraphrases} distinct paraphrases "
                f"for state {state_index}"
            )

        for variant, prompt in enumerate(prompts):
            validate_prompt(prompt)
            if len(prompt) > 4096:
                raise RuntimeError(f"prompt too long: {len(prompt)} chars")

            choice_rng = random.Random(
                f"{seed}:augment:{state_index}:{variant}"
            )
            if split == "train" and augment_training:
                augmented = augment_schema(
                    canonical,
                    oracle,
                    choice_rng,
                    config=augment_config,
                )
                schema = augmented.schema
                targets = augmented.targets
                renames = augmented.renames
                dropped = augmented.dropped_fields
                option_counts = augmented.option_counts
                augmented_flag = True
            else:
                schema = canonical
                targets = {name: oracle[name] for name in CANONICAL_ORDER}
                renames = {}
                dropped = []
                option_counts = {
                    field["name"]: (len(field["options"]), len(field["options"]))
                    for field in canonical["fields"]
                    if field["type"] == "enum"
                }
                augmented_flag = False

            counters[split] += 1
            record_id = f"snake-{split}-{counters[split] - 1:06d}"
            record = _make_record(
                record_id=record_id,
                split=split,
                prompt=prompt,
                schema=schema,
                targets=targets,
                oracle=oracle,
                meta={
                    "domain": "snake",
                    "variant": "main",
                    "schema_id": schema["schema_id"],
                    "schema_hash": schema_hash(schema),
                    "template_family": family.family_id,
                    "state_id": f"state-{state_index:06d}",
                    "state_index": state_index,
                    "paraphrase_index": variant,
                    "augmented": augmented_flag,
                    "dropped_fields": dropped,
                    "renames": renames,
                    "option_counts": option_counts,
                    "option_labels": {},
                },
            )
            splits[split].append(record)

    return splits, family_splits


def _generate_unseen_option(
    *,
    count: int,
    paraphrases: int,
    seed: int,
    split_seed: int,
    family_count: int,
) -> list[dict[str, Any]]:
    families = snake.prompt_families(family_count)
    family_splits = snake.assign_family_splits(families, split_seed)
    test_families = [
        family for family in families if family_splits[family.family_id] == "test"
    ]
    if not test_families:
        test_families = families

    aliases = dict(snake.OPTION_ALIASES)
    alias_options = [aliases[opt] for opt in snake.MOVE_OPTIONS]
    schema = canonical_schema(
        snake.snake_schema(move_options=alias_options)
    )
    records: list[dict[str, Any]] = []
    state_index = 0
    while len(records) < count:
        state_rng = random.Random(f"{seed}:unseen-option:state:{state_index}")
        state = snake.make_state(state_rng)
        oracle = snake.oracle_values(state)
        family = test_families[state_index % len(test_families)]
        base_prompts: list[str] = []
        for attempt in range(8):
            prompt_rng = random.Random(
                f"{seed}:unseen-option:prompt:{state_index}:{attempt}"
            )
            candidate_prompts = [
                snake.render_prompt(
                    state,
                    prompt_rng,
                    family,
                    variant_index=variant,
                    option_labels=aliases,
                )
                for variant in range(paraphrases)
            ]
            if len(set(candidate_prompts)) == paraphrases:
                base_prompts = candidate_prompts
                break
        if len(base_prompts) != paraphrases:
            raise RuntimeError(
                f"could not produce unseen-option paraphrases for state {state_index}"
            )

        targets = _targets_from_oracle(
            schema, oracle, {}, option_labels=aliases
        )
        for prompt in base_prompts:
            if len(records) >= count:
                break
            record_id = f"snake-unseen-option-{len(records):06d}"
            records.append(
                _make_record(
                    record_id=record_id,
                    split="unseen_option",
                    prompt=prompt,
                    schema=schema,
                    targets=targets,
                    oracle=oracle,
                    meta={
                        "domain": "snake",
                        "variant": "unseen_option",
                        "schema_id": schema["schema_id"],
                        "schema_hash": schema_hash(schema),
                        "template_family": family.family_id,
                        "state_id": f"state-uo-{state_index:06d}",
                        "state_index": state_index,
                        "paraphrase_index": len(records) % paraphrases,
                        "augmented": False,
                        "dropped_fields": [],
                        "renames": {},
                        "option_counts": {"move": (3, 3)},
                        "option_labels": aliases,
                    },
                )
            )
        state_index += 1
    return records


def _generate_unseen_schema(
    *,
    count: int,
    paraphrases: int,
    seed: int,
    split_seed: int,
    family_count: int,
) -> list[dict[str, Any]]:
    families = snake.prompt_families(family_count)
    family_splits = snake.assign_family_splits(families, split_seed)
    test_families = [
        family for family in families if family_splits[family.family_id] == "test"
    ]
    if not test_families:
        test_families = families

    base_schema = snake.snake_schema(
        schema_id="snake.alt.v1", field_names=UNSEEN_FIELD_NAMES
    )
    field_by_alias = {field["name"]: field for field in base_schema["fields"]}
    reordered_fields = [
        field_by_alias[UNSEEN_FIELD_NAMES[canonical]]
        for canonical in UNSEEN_FIELD_ORDER
    ]
    schema = canonical_schema(
        {
            "schema_id": "snake.alt.v1",
            "fields": reordered_fields,
        }
    )
    renames = {canonical: UNSEEN_FIELD_NAMES[canonical] for canonical in CANONICAL_ORDER}

    records: list[dict[str, Any]] = []
    state_index = 0
    while len(records) < count:
        state_rng = random.Random(f"{seed}:unseen-schema:state:{state_index}")
        state = snake.make_state(state_rng)
        oracle = snake.oracle_values(state)
        family = test_families[state_index % len(test_families)]
        base_prompts: list[str] = []
        for attempt in range(8):
            prompt_rng = random.Random(
                f"{seed}:unseen-schema:prompt:{state_index}:{attempt}"
            )
            candidate_prompts = [
                snake.render_prompt(
                    state,
                    prompt_rng,
                    family,
                    variant_index=variant,
                )
                for variant in range(paraphrases)
            ]
            if len(set(candidate_prompts)) == paraphrases:
                base_prompts = candidate_prompts
                break
        if len(base_prompts) != paraphrases:
            raise RuntimeError(
                f"could not produce unseen-schema paraphrases for state {state_index}"
            )

        targets = _targets_from_oracle(schema, oracle, renames)
        for prompt in base_prompts:
            if len(records) >= count:
                break
            record_id = f"snake-unseen-schema-{len(records):06d}"
            records.append(
                _make_record(
                    record_id=record_id,
                    split="unseen_schema",
                    prompt=prompt,
                    schema=schema,
                    targets=targets,
                    oracle=oracle,
                    meta={
                        "domain": "snake",
                        "variant": "unseen_schema",
                        "schema_id": schema["schema_id"],
                        "schema_hash": schema_hash(schema),
                        "template_family": family.family_id,
                        "state_id": f"state-us-{state_index:06d}",
                        "state_index": state_index,
                        "paraphrase_index": len(records) % paraphrases,
                        "augmented": False,
                        "dropped_fields": [],
                        "renames": renames,
                        "option_counts": {"move": (3, 3)},
                        "option_labels": {},
                    },
                )
            )
        state_index += 1
    return records


def _validate_all(
    records: Iterable[dict[str, Any]],
    family_splits: dict[str, str],
    errors: list[str],
) -> None:
    seen_ids: set[str] = set()
    for record in records:
        record_id = record.get("id", "<missing-id>")
        if record_id in seen_ids:
            errors.append(f"{record_id}: duplicate id")
        seen_ids.add(record_id)
        try:
            validate_schema(record["schema"])
        except SchemaError as exc:
            errors.append(f"{record_id}: invalid schema: {exc}")
            continue
        try:
            validate_prompt(record["prompt"])
        except SchemaError as exc:
            errors.append(f"{record_id}: invalid prompt: {exc}")
        if record["meta"]["schema_hash"] != schema_hash(record["schema"]):
            errors.append(f"{record_id}: schema_hash mismatch")
        if record["split"] in {"train", "val", "test"}:
            family = record["meta"]["template_family"]
            if family_splits.get(family) != record["split"]:
                errors.append(
                    f"{record_id}: family {family} in {record['split']} but map says "
                    f"{family_splits.get(family)}"
                )
        _check_targets(
            record["schema"],
            record["targets"],
            record["oracle"],
            record["meta"].get("renames", {}),
            record["meta"].get("option_labels") or None,
            errors,
            record_id,
        )


def _prompt_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = [len(record["prompt"]) for record in records]
    by_state: dict[str, set[str]] = collections.defaultdict(set)
    for record in records:
        by_state[record["meta"]["state_id"]].add(record["prompt"])
    unique_per_state = [len(prompts) for prompts in by_state.values()]
    return {
        "count": len(records),
        "chars_min": min(lengths) if lengths else 0,
        "chars_max": max(lengths) if lengths else 0,
        "chars_mean": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        "unique_prompts": len({record["prompt"] for record in records}),
        "states": len(by_state),
        "unique_per_state_min": min(unique_per_state) if unique_per_state else 0,
        "unique_per_state_max": max(unique_per_state) if unique_per_state else 0,
    }


def _label_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    moves = collections.Counter()
    sprints = collections.Counter()
    xs: list[int] = []
    ys: list[int] = []
    for record in records:
        oracle = record["oracle"]
        moves[oracle["move"]] += 1
        sprints[bool(oracle["sprint"])] += 1
        xs.append(oracle["target_x"])
        ys.append(oracle["target_y"])

    def summary(values: list[int]) -> dict[str, float]:
        if not values:
            return {"min": 0, "max": 0, "mean": 0.0}
        return {
            "min": min(values),
            "max": max(values),
            "mean": round(sum(values) / len(values), 2),
        }

    return {
        "move": dict(sorted(moves.items())),
        "sprint": {"false": sprints[False], "true": sprints[True]},
        "target_x": summary(xs),
        "target_y": summary(ys),
    }


def _inspection_sample(
    records: list[dict[str, Any]], count: int, seed: int
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for record in records:
        key = (record["split"], record["meta"]["template_family"])
        groups[key].append(record)
    rng = random.Random(seed)
    keys = list(groups)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(groups[key])

    selected: list[dict[str, Any]] = []
    cursor = 0
    while len(selected) < count:
        progressed = False
        for key in keys:
            bucket = groups[key]
            if cursor < len(bucket) and len(selected) < count:
                selected.append(bucket[cursor])
                progressed = True
        if not progressed:
            break
        cursor += 1
    if len(selected) < count:
        remaining = [r for r in records if r not in selected]
        rng.shuffle(remaining)
        selected.extend(remaining[: count - len(selected)])
    return sorted(selected, key=lambda r: r["id"])


def _inspection_markdown(
    selected: list[dict[str, Any]], manifest: dict[str, Any]
) -> str:
    lines = [
        "# Snake M2 Inspection Sample",
        "",
        f"Run: `{manifest['command']}`",
        f"Seed: `{manifest['config']['seed']}`",
        f"Records: {len(selected)}",
        "",
        "Automated checks are in `manifests/m2_inspection.md`.",
        "",
    ]
    for index, record in enumerate(selected, 1):
        lines.extend(
            [
                f"## {index:02d}. `{record['id']}`",
                "",
                f"- split: `{record['split']}`",
                f"- family: `{record['meta']['template_family']}`",
                f"- state: `{record['meta']['state_id']}` paraphrase "
                f"{record['meta']['paraphrase_index']}",
                f"- augmented: `{record['meta']['augmented']}`",
                f"- schema_hash: `{record['meta']['schema_hash']}`",
                "",
                "**Prompt**",
                "",
                "```text",
                record["prompt"],
                "```",
                "",
                "**Schema**",
                "",
                "```json",
                json.dumps(record["schema"], ensure_ascii=False, indent=2),
                "```",
                "",
                "**Targets**",
                "",
                "```json",
                json.dumps(record["targets"], ensure_ascii=False, indent=2),
                "```",
                "",
                "**Oracle (canonical)**",
                "",
                "```json",
                json.dumps(record["oracle"], ensure_ascii=False, indent=2),
                "```",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/out/snake")
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--paraphrases", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--split-seed", type=int, default=20261205)
    parser.add_argument("--families", type=int, default=30)
    parser.add_argument("--inspect", type=int, default=50)
    parser.add_argument("--unseen-option-samples", type=int, default=500)
    parser.add_argument("--unseen-schema-samples", type=int, default=500)
    parser.add_argument("--drop-field-prob", type=float, default=0.15)
    parser.add_argument("--rename-field-prob", type=float, default=0.25)
    parser.add_argument("--subset-options-prob", type=float, default=0.20)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument(
        "--manifest-copy", default="manifests/snake_dataset_manifest.json"
    )
    parser.add_argument(
        "--inspection-copy", default="data/samples/snake_inspection.jsonl"
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    augment_config = AugmentConfig(
        drop_field_prob=args.drop_field_prob,
        rename_field_prob=args.rename_field_prob,
        subset_options_prob=args.subset_options_prob,
    )

    splits, family_splits = _generate_main(
        samples=args.samples,
        paraphrases=args.paraphrases,
        seed=args.seed,
        split_seed=args.split_seed,
        family_count=args.families,
        augment_config=augment_config,
        augment_training=not args.no_augment,
    )
    main_records = splits["train"] + splits["val"] + splits["test"]
    unseen_option = _generate_unseen_option(
        count=args.unseen_option_samples,
        paraphrases=args.paraphrases,
        seed=args.seed + 1000,
        split_seed=args.split_seed,
        family_count=args.families,
    )
    unseen_schema = _generate_unseen_schema(
        count=args.unseen_schema_samples,
        paraphrases=args.paraphrases,
        seed=args.seed + 2000,
        split_seed=args.split_seed,
        family_count=args.families,
    )

    errors: list[str] = []
    _validate_all(main_records, family_splits, errors)
    _validate_all(unseen_option, family_splits, errors)
    _validate_all(unseen_schema, family_splits, errors)

    # Split isolation: no state or family may cross a main split.
    state_splits: dict[str, set[str]] = collections.defaultdict(set)
    for record in main_records:
        state_splits[record["meta"]["state_id"]].add(record["split"])
    for state_id, state_split_set in state_splits.items():
        if len(state_split_set) != 1:
            errors.append(f"{state_id}: appears in multiple splits {state_split_set}")
    if len(set(family_splits.values())) < 2 and args.samples >= 100:
        errors.append("family split produced fewer than two non-empty splits")

    if errors:
        print(f"validation failed with {len(errors)} error(s):", file=sys.stderr)
        for error in errors[:20]:
            print(f"  - {error}", file=sys.stderr)
        return 1

    files: dict[str, Path] = {}
    for split_name, records in splits.items():
        path = out_dir / f"{split_name}.jsonl"
        count = _write_jsonl(path, records)
        if count != len(records):
            raise RuntimeError(f"short write for {path}")
        files[split_name] = path
    for name, records in (
        ("unseen_option", unseen_option),
        ("unseen_schema", unseen_schema),
    ):
        path = out_dir / f"{name}.jsonl"
        _write_jsonl(path, records)
        files[name] = path

    inspection = _inspection_sample(main_records, args.inspect, args.seed + 7)
    inspection_path = out_dir / "inspection.jsonl"
    _write_jsonl(inspection_path, inspection)

    inspection_copy = ROOT / args.inspection_copy
    inspection_copy.parent.mkdir(parents=True, exist_ok=True)
    inspection_copy.write_text(
        "".join(_json_line(record) + "\n" for record in inspection),
        encoding="utf-8",
    )

    record_counts = {
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
        "unseen_option": len(unseen_option),
        "unseen_schema": len(unseen_schema),
    }
    def display_path(path: Path) -> str:
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)

    file_info = {
        name: {
            "path": display_path(path),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
            "records": record_counts[name],
        }
        for name, path in files.items()
    }

    manifest: dict[str, Any] = {
        "manifest_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "command": "python -m data.build_dataset "
        + " ".join(argv if argv is not None else sys.argv[1:]),
        "config": {
            "samples": args.samples,
            "paraphrases": args.paraphrases,
            "seed": args.seed,
            "split_seed": args.split_seed,
            "families": args.families,
            "inspect": args.inspect,
            "unseen_option_samples": args.unseen_option_samples,
            "unseen_schema_samples": args.unseen_schema_samples,
            "drop_field_prob": args.drop_field_prob,
            "rename_field_prob": args.rename_field_prob,
            "subset_options_prob": args.subset_options_prob,
            "augment": not args.no_augment,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
        },
        "counts": {
            "main": len(main_records),
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
            "unseen_option": len(unseen_option),
            "unseen_schema": len(unseen_schema),
            "inspection": len(inspection),
        },
        "family_splits": dict(sorted(family_splits.items())),
        "split_counts_by_family": {
            split: sorted(
                family for family, assigned in family_splits.items() if assigned == split
            )
            for split in ("train", "val", "test")
        },
        "prompt_stats": _prompt_stats(main_records),
        "label_stats": _label_stats(main_records),
        "schema_stats": {
            "unique_schema_hashes_main": len(
                {record["meta"]["schema_hash"] for record in main_records}
            ),
            "unique_schema_hashes_train": len(
                {record["meta"]["schema_hash"] for record in splits["train"]}
            ),
            "unseen_option_schema_hash": schema_hash(unseen_option[0]["schema"])
            if unseen_option
            else None,
            "unseen_schema_schema_hash": schema_hash(unseen_schema[0]["schema"])
            if unseen_schema
            else None,
        },
        "checks": {
            "schema_valid": True,
            "targets_match_oracle": True,
            "target_keys_match_schema_order": True,
            "split_isolation": True,
            "paraphrase_uniqueness_min": _prompt_stats(main_records)[
                "unique_per_state_min"
            ],
            "errors": [],
        },
        "files": file_info,
        "open_questions": [
            "target_x/target_y are the apple coordinates; move is the greedy next action.",
            "Sprint policy: distance >= 32 and at least two legal candidate moves. "
            "The policy is stated in every prompt.",
            "Snake move option count varies only 2..3 (subsets containing the target); "
            "fabricated direction labels are not used.",
            "Unseen-schema is represented by one held-out snake.alt.v1 field-rename "
            "variant; the 20%-of-schema_ids rule needs more domains/schema variants.",
            "Unseen-option uses port/starboard/ahead aliases held out of training and a "
            "label legend in the prompt.",
            "The tail is treated as occupied for legality, even on the step where it "
            "would vacate; this conservative rule is stated in every prompt.",
            "The 128-token cap is not measurable until the M3 BPE tokenizer exists; "
            "a whitespace-plus-punctuation proxy peaks at 135 main / 147 unseen-option.",
        ],
        "input_files": {
            "schema_py_sha256": _sha256_file(ROOT / "data/schema.py"),
            "snake_py_sha256": _sha256_file(ROOT / "data/generators/snake.py"),
            "perturb_py_sha256": _sha256_file(ROOT / "data/perturb.py"),
            "augment_py_sha256": _sha256_file(ROOT / "data/augment.py"),
        },
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest_copy = ROOT / args.manifest_copy
    manifest_copy.parent.mkdir(parents=True, exist_ok=True)
    manifest_copy.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    inspection_md = out_dir / "inspection.md"
    inspection_md.write_text(
        _inspection_markdown(inspection, manifest), encoding="utf-8"
    )

    print(json.dumps(manifest["counts"], indent=2))
    print(f"wrote {out_dir}")
    print(f"wrote {manifest_copy}")
    print(f"wrote {inspection_copy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
