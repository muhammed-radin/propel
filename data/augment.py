"""Schema augmentation for Propel training data.

Only *training* samples should be augmented. Validation, test, and benchmark
schemas stay canonical so metrics are comparable.

The module never invents enum options for the snake domain. It can reduce an
enum to a subset of at least two options, but the correct target must remain
present. The public API accepts the full 2..16 option range required by the
schema format.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any, Mapping

from .schema import validate_schema

# Aliases are keyed by canonical field name. They are deliberately valid
# schema names and avoid colliding with other snake fields.
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "move": ("action", "choice", "command", "step"),
    "sprint": ("dash", "rush", "boost", "hurry"),
    "target_x": ("goal_x", "fruit_x", "dest_x", "apple_x"),
    "target_y": ("goal_y", "fruit_y", "dest_y", "apple_y"),
}


@dataclass(frozen=True)
class AugmentConfig:
    shuffle_fields: bool = True
    drop_field_prob: float = 0.15
    min_fields: int = 1
    rename_field_prob: float = 0.25
    shuffle_options: bool = True
    subset_options_prob: float = 0.20
    min_options: int = 2


@dataclass
class AugmentedSchema:
    schema: dict[str, Any]
    targets: dict[str, Any]
    dropped_fields: list[str] = field(default_factory=list)
    renames: dict[str, str] = field(default_factory=dict)
    option_counts: dict[str, tuple[int, int]] = field(default_factory=dict)
    field_order: list[str] = field(default_factory=list)


def _pick_unique_alias(
    canonical: str,
    used: set[str],
    rng: random.Random,
) -> str | None:
    candidates = [
        alias
        for alias in FIELD_ALIASES.get(canonical, ())
        if alias not in used
    ]
    if not candidates:
        return None
    rng.shuffle(candidates)
    return candidates[0]


def _augment_options(
    field: Mapping[str, Any],
    truth: Any,
    rng: random.Random,
    config: AugmentConfig,
) -> tuple[list[str], tuple[int, int]]:
    options = list(field["options"])
    original_count = len(options)
    if truth not in options:
        raise ValueError(
            f"target {truth!r} is not among options for enum field {field['name']!r}"
        )

    if config.shuffle_options:
        rng.shuffle(options)

    if (
        config.subset_options_prob > 0
        and len(options) > config.min_options
        and rng.random() < config.subset_options_prob
    ):
        # Remove at most enough options to reach min_options, never the target,
        # and never below min_options.
        removable = [opt for opt in options if opt != truth]
        rng.shuffle(removable)
        remove_count = rng.randint(1, len(options) - config.min_options)
        remove = set(removable[:remove_count])
        options = [opt for opt in options if opt not in remove]

    return options, (original_count, len(options))


def augment_schema(
    schema: Mapping[str, Any],
    truth: Mapping[str, Any],
    rng: random.Random,
    *,
    config: AugmentConfig | None = None,
) -> AugmentedSchema:
    """Augment a validated schema and remap its targets.

    ``truth`` is keyed by the schema's canonical field names. The returned
    ``targets`` are keyed by the augmented field names, in augmented schema
    order. Dropped fields are listed in ``dropped_fields``.
    """
    cfg = config or AugmentConfig()
    validate_schema(schema)

    canonical_names = [field["name"] for field in schema["fields"]]
    missing = [name for name in canonical_names if name not in truth]
    if missing:
        raise ValueError(f"truth is missing fields: {missing}")

    used_names: set[str] = set(canonical_names)
    rename_map: dict[str, str] = {}
    working_fields: list[dict[str, Any]] = []
    dropped: list[str] = []
    option_counts: dict[str, tuple[int, int]] = {}

    # Drop and rename in canonical order. Then shuffle field order.
    for field in schema["fields"]:
        name = field["name"]
        if rng.random() < cfg.drop_field_prob:
            dropped.append(name)
            continue

        new_field = copy.deepcopy(dict(field))
        if cfg.rename_field_prob > 0 and rng.random() < cfg.rename_field_prob:
            alias = _pick_unique_alias(name, used_names, rng)
            if alias is not None:
                used_names.add(alias)
                rename_map[name] = alias
                new_field["name"] = alias

        if new_field["type"] == "enum":
            options, counts = _augment_options(
                new_field, truth[name], rng, cfg
            )
            new_field["options"] = options
            option_counts[name] = counts

        working_fields.append(new_field)

    # Dropping is probabilistic; never emit an empty schema.
    while len(working_fields) < cfg.min_fields:
        # Restore the first dropped field with a fresh name, if any.
        if not dropped:
            raise ValueError("cannot augment schema to at least one field")
        name = dropped.pop(0)
        original = next(f for f in schema["fields"] if f["name"] == name)
        working_fields.append(copy.deepcopy(dict(original)))
        if original["type"] == "enum":
            option_counts[name] = (
                len(original["options"]),
                len(original["options"]),
            )

    if cfg.shuffle_fields:
        rng.shuffle(working_fields)

    out_schema = {"schema_id": schema["schema_id"], "fields": working_fields}
    validate_schema(out_schema)

    targets: dict[str, Any] = {}
    for field in working_fields:
        canonical = field["name"]
        # Reverse lookup if this field was renamed.
        for old, new in rename_map.items():
            if new == canonical:
                canonical = old
                break
        value = truth[canonical]
        if field["type"] == "enum":
            if value not in field["options"]:
                raise AssertionError(
                    f"augmentation dropped the target for {field['name']!r}"
                )
        targets[field["name"]] = value

    return AugmentedSchema(
        schema=out_schema,
        targets=targets,
        dropped_fields=dropped,
        renames=rename_map,
        option_counts=option_counts,
        field_order=[f["name"] for f in working_fields],
    )


__all__ = [
    "FIELD_ALIASES",
    "AugmentConfig",
    "AugmentedSchema",
    "augment_schema",
]
