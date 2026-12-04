"""Deterministic oracle and prompt generator for the snake.v1 domain.

Coordinate convention: origin top-left, x grows east, y grows south, grid is
64x64. ``move`` is relative to the current heading: forward continues it,
left/right turn 90 degrees. ``target_x``/``target_y`` are the apple's
coordinates. See specs/snake_domain.md for the frozen M2 semantics.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..perturb import (
    COORD_STYLES,
    apply_synonyms,
    format_coord,
    insert_fillers,
    join_sentences,
    number_words,
)

GRID_SIZE = 64
BODY_MIN = 3
BODY_MAX = 6
SPRINT_MIN_DISTANCE = 32
SPRINT_MIN_SAFE_MOVES = 2
MOVE_OPTIONS = ("left", "right", "forward")

DIRECTION_VECTORS: dict[str, tuple[int, int]] = {
    "north": (0, -1),
    "east": (1, 0),
    "south": (0, 1),
    "west": (-1, 0),
}
LEFT_TURN = {"north": "west", "west": "south", "south": "east", "east": "north"}
RIGHT_TURN = {"north": "east", "east": "south", "south": "west", "west": "north"}
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}
PERPENDICULARS = {
    "north": ("east", "west"),
    "east": ("north", "south"),
    "south": ("east", "west"),
    "west": ("north", "south"),
}

Cell = tuple[int, int]


class NoLegalMove(RuntimeError):
    """Raised when a generated state has no legal candidate move."""


@dataclass(frozen=True)
class SnakeState:
    head: Cell
    direction: str
    body: tuple[Cell, ...]
    apple: Cell


def in_bounds(cell: Cell) -> bool:
    x, y = cell
    return 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE


def step(cell: Cell, direction: str) -> Cell:
    dx, dy = DIRECTION_VECTORS[direction]
    return (cell[0] + dx, cell[1] + dy)


def turn_direction(direction: str, move: str) -> str:
    if move == "forward":
        return direction
    if move == "left":
        return LEFT_TURN[direction]
    if move == "right":
        return RIGHT_TURN[direction]
    raise ValueError(f"unknown move {move!r}")


def next_cell(state: SnakeState, move: str) -> Cell:
    return step(state.head, turn_direction(state.direction, move))


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def legal_candidates(state: SnakeState) -> list[tuple[str, Cell]]:
    body = set(state.body)
    out: list[tuple[str, Cell]] = []
    for move in ("forward", "left", "right"):
        cell = next_cell(state, move)
        if in_bounds(cell) and cell not in body:
            out.append((move, cell))
    return out


def greedy_move(state: SnakeState) -> tuple[str, Cell]:
    """Return the legal move minimizing Manhattan distance to the apple.

    Ties are broken in the fixed order forward, left, right. This exact rule is
    restated in the prompt so the oracle is recoverable from the input.
    """
    candidates = legal_candidates(state)
    if not candidates:
        raise NoLegalMove(f"no legal move from {state!r}")
    preference = {"forward": 0, "left": 1, "right": 2}
    return min(
        candidates,
        key=lambda item: (manhattan(item[1], state.apple), preference[item[0]]),
    )


def sprint_target(state: SnakeState) -> bool:
    """Deterministic sprint policy used by the oracle and stated in prompts."""
    return (
        manhattan(state.head, state.apple) >= SPRINT_MIN_DISTANCE
        and len(legal_candidates(state)) >= SPRINT_MIN_SAFE_MOVES
    )


def oracle_values(state: SnakeState) -> dict[str, Any]:
    move, _ = greedy_move(state)
    return {
        "move": move,
        "sprint": sprint_target(state),
        "target_x": state.apple[0],
        "target_y": state.apple[1],
    }


def _make_body(
    head: Cell,
    direction: str,
    rng: random.Random,
    length: int,
) -> tuple[Cell, ...] | None:
    """Grow a contiguous body backward from the head.

    The first segment steps opposite the heading (the neck is behind the
    head); later segments mostly continue that path with occasional turns.
    Returns None if the walk leaves the board or self-intersects.
    """
    body: list[Cell] = []
    cursor = head
    current = OPPOSITE[direction]
    for index in range(length):
        # The neck is always directly behind the head; later segments may
        # curve. This keeps the body visually plausible and keeps the two
        # side candidates from being blocked by a first-segment turn.
        if index == 0:
            choice = current
        elif rng.random() < 0.72:
            choice = current
        else:
            choice = rng.choice(PERPENDICULARS[current])
        nxt = step(cursor, choice)
        if not in_bounds(nxt) or nxt in body or nxt == head:
            return None
        body.append(nxt)
        cursor = nxt
        current = choice
    return tuple(body)


def make_state(rng: random.Random, *, max_attempts: int = 2000) -> SnakeState:
    """Sample a solvable, non-degenerate snake state."""
    for _ in range(max_attempts):
        head = (rng.randrange(1, GRID_SIZE - 1), rng.randrange(1, GRID_SIZE - 1))
        direction = rng.choice(tuple(DIRECTION_VECTORS))
        length = rng.randint(BODY_MIN, BODY_MAX)
        body = _make_body(head, direction, rng, length)
        if body is None:
            continue

        occupied = {head, *body}
        apple = (rng.randrange(GRID_SIZE), rng.randrange(GRID_SIZE))
        if apple in occupied:
            continue

        state = SnakeState(head=head, direction=direction, body=body, apple=apple)
        if len(legal_candidates(state)) < 1:
            continue
        # Avoid states where the apple is so close that the policy is trivial
        # for most prompts. Adjacent apples are legal, just rare.
        if manhattan(head, apple) < 3:
            continue
        return state
    raise RuntimeError("failed to generate a solvable snake state")


def snake_schema(
    *,
    schema_id: str = "snake.v1",
    move_options: Sequence[str] = MOVE_OPTIONS,
    field_names: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return the canonical snake.v1 schema.

    ``move_options`` and ``field_names`` exist for the unseen-option eval
    variant; normal training data uses the defaults.
    """
    names = {
        "move": "move",
        "sprint": "sprint",
        "target_x": "target_x",
        "target_y": "target_y",
    }
    if field_names:
        names.update(field_names)
    return {
        "schema_id": schema_id,
        "fields": [
            {"name": names["move"], "type": "enum", "options": list(move_options)},
            {"name": names["sprint"], "type": "bool"},
            {
                "name": names["target_x"],
                "type": "number",
                "min": 0,
                "max": GRID_SIZE - 1,
                "dtype": "int",
            },
            {
                "name": names["target_y"],
                "type": "number",
                "min": 0,
                "max": GRID_SIZE - 1,
                "dtype": "int",
            },
        ],
    }


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

HEAD_VARIANTS = (
    "Head at {pos}.",
    "Head: {pos}.",
    "Serpent head: {pos}.",
    "At {pos} is the head.",
    "Head coords {pos}.",
)
APPLE_VARIANTS = (
    "Apple at {pos}.",
    "Apple: {pos}.",
    "Fruit at {pos}.",
    "At {pos} is the apple.",
    "Apple coords {pos}.",
)
DIRECTION_VARIANTS = (
    "Heading {direction}.",
    "Direction: {direction}.",
    "Facing {direction}.",
    "It heads {direction}.",
)
BODY_VARIANTS = (
    "Body: {cells}.",
    "Tail: {cells}.",
    "Body cells: {cells}.",
    "Occupied by body: {cells}.",
)
LEGEND_VARIANTS = (
    "x east, y south; board 64x64.",
    "Origin top-left; x east, y south.",
    "Coordinates: x east, y south.",
    "Grid 64x64: x east, y south.",
)
TURN_VARIANTS = (
    "Forward continues the heading; left/right turn 90 degrees; legal moves stay in bounds and off the body.",
    "Left/right turn 90 degrees; forward is straight; a legal move stays in bounds and off the body.",
    "Turns are relative to the heading; legal moves stay in bounds and avoid body cells.",
)
POLICY_VARIANTS = (
    "Sprint iff Manhattan distance >= {threshold} and >= 2 legal moves.",
    "Use sprint when Manhattan distance >= {threshold} and two or more legal moves remain.",
    "Sprint if the apple's Manhattan distance is >= {threshold} and >= 2 legal moves.",
    "Sprint when Manhattan distance >= {threshold} and legal moves >= 2.",
)
INSTRUCTION_VARIANTS = (
    "Pick the legal move closest to the apple; ties forward, left, right.",
    "Choose the legal move minimizing Manhattan distance; ties forward, left, right.",
    "Move greedily toward the apple; ties forward, then left, then right.",
)


@dataclass(frozen=True)
class PromptFamily:
    family_id: str
    head: int
    apple: int
    direction: int
    body: int
    legend: int
    turn: int
    policy: int
    instruction: int


def prompt_families(count: int = 30) -> tuple[PromptFamily, ...]:
    """Return the fixed template-family set used by the dataset builder."""
    return tuple(
        PromptFamily(
            family_id=f"snake_t{index:02d}",
            head=index % len(HEAD_VARIANTS),
            apple=(index * 2) % len(APPLE_VARIANTS),
            direction=(index * 3) % len(DIRECTION_VARIANTS),
            body=(index * 5) % len(BODY_VARIANTS),
            legend=(index * 7) % len(LEGEND_VARIANTS),
            turn=(index * 9) % len(TURN_VARIANTS),
            policy=(index * 11) % len(POLICY_VARIANTS),
            instruction=(index * 13) % len(INSTRUCTION_VARIANTS),
        )
        for index in range(count)
    )


def interleave_families(
    families: Sequence[PromptFamily],
    family_splits: Mapping[str, str],
) -> tuple[PromptFamily, ...]:
    """Order families so every split appears early in a round-robin cycle.

    With fewer states than families, a naive ``index % len(families)`` can
    miss an entire split. Interleaving train/val/test keeps small smoke runs
    and unit tests meaningful while preserving the family partition.
    """
    buckets: dict[str, list[PromptFamily]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    for family in families:
        buckets[family_splits[family.family_id]].append(family)
    ordered: list[PromptFamily] = []
    while any(buckets.values()):
        for split in ("train", "val", "test"):
            if buckets[split]:
                ordered.append(buckets[split].pop(0))
    return tuple(ordered)


def assign_family_splits(
    families: Sequence[PromptFamily],
    seed: int,
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> dict[str, str]:
    """Partition template families into train/val/test.

    Splitting on family IDs (not samples) guarantees that every paraphrase of
    a template stays in one split.
    """
    ids = [family.family_id for family in families]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate template family ids")
    rng = random.Random(seed)
    shuffled = list(ids)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    if n >= 3:
        n_train = max(1, n_train)
        n_val = max(1, n_val)
        n_train = min(n_train, n - 2)
    n_test = n - n_train - n_val
    if n >= 3 and n_test < 1:
        n_test = 1
        n_train -= 1

    assignment: dict[str, str] = {}
    cursor = 0
    for split, count in (("train", n_train), ("val", n_val), ("test", n_test)):
        for family_id in shuffled[cursor : cursor + count]:
            assignment[family_id] = split
        cursor += count
    return assignment


# Option aliases used only by the unseen-option evaluation set.
OPTION_ALIASES: dict[str, str] = {
    "left": "port",
    "right": "starboard",
    "forward": "ahead",
}


def _format_threshold(value: int, style: str) -> str:
    if style == "decimal":
        return str(value)
    if style == "words":
        return number_words(value)
    if style == "hex":
        return f"0x{value:02x}"
    raise ValueError(f"unknown threshold style {style!r}")


def _label_legend(option_labels: Mapping[str, str]) -> str:
    terms = [
        f"{label} means {canonical}"
        for canonical, label in option_labels.items()
        if label != canonical
    ]
    return "Schema labels: " + ", ".join(terms) + "."


def render_prompt(
    state: SnakeState,
    rng: random.Random,
    family: PromptFamily,
    *,
    variant_index: int = 0,
    option_labels: Mapping[str, str] | None = None,
) -> str:
    """Render one paraphrased prompt for a state and template family."""
    head_style = COORD_STYLES[
        (variant_index * 3 + family.head) % len(COORD_STYLES)
    ]
    apple_style = COORD_STYLES[
        (variant_index * 5 + family.apple) % len(COORD_STYLES)
    ]
    body_styles = ("slash", "paren")
    body_style = body_styles[(variant_index + family.body) % len(body_styles)]
    threshold_style = ("decimal", "words", "hex")[
        (variant_index + family.policy) % 3
    ]

    head_pos = format_coord(*state.head, rng, style=head_style)
    apple_pos = format_coord(*state.apple, rng, style=apple_style)
    body_cells = ", ".join(
        format_coord(x, y, rng, style=body_style, compact=True)
        for x, y in state.body
    )
    threshold = _format_threshold(SPRINT_MIN_DISTANCE, threshold_style)

    clauses = [
        LEGEND_VARIANTS[family.legend],
        HEAD_VARIANTS[family.head].format(pos=head_pos),
        APPLE_VARIANTS[family.apple].format(pos=apple_pos),
        DIRECTION_VARIANTS[family.direction].format(direction=state.direction),
        TURN_VARIANTS[family.turn],
        BODY_VARIANTS[family.body].format(cells=body_cells),
        POLICY_VARIANTS[family.policy].format(threshold=threshold),
    ]
    if option_labels:
        legend = _label_legend(option_labels)
        if legend != "Schema labels: .":
            clauses.append(legend)

    # Clause reordering is independent of schema field order. The instruction
    # stays last so the request cannot be split by a filler.
    rng.shuffle(clauses)
    clauses = insert_fillers(clauses, rng, max_fillers=1, probability=0.5)
    clauses.append(INSTRUCTION_VARIANTS[family.instruction])

    prompt = join_sentences(clauses)
    return apply_synonyms(prompt, rng, rate=0.7)


__all__ = [
    "GRID_SIZE",
    "BODY_MIN",
    "BODY_MAX",
    "SPRINT_MIN_DISTANCE",
    "SPRINT_MIN_SAFE_MOVES",
    "MOVE_OPTIONS",
    "OPTION_ALIASES",
    "SnakeState",
    "NoLegalMove",
    "in_bounds",
    "step",
    "turn_direction",
    "next_cell",
    "manhattan",
    "legal_candidates",
    "greedy_move",
    "sprint_target",
    "oracle_values",
    "make_state",
    "snake_schema",
    "PromptFamily",
    "prompt_families",
    "assign_family_splits",
    "interleave_families",
    "render_prompt",
]
