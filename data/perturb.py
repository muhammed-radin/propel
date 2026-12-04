"""Prompt perturbation utilities for Propel oracle data.

The perturbation pipeline is deliberately deterministic under a caller-supplied
``random.Random`` so a dataset can be reproduced exactly from its manifest.

It provides:
  * synonym substitution on domain vocabulary
  * numeric surface-form variation
  * neutral filler sentences
  * helpers for clause reordering (used by the domain generators)
"""

from __future__ import annotations

import random
import re
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# Number words (0..63 covers every v1 snake coordinate and more)
# ---------------------------------------------------------------------------

_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty"]


def number_words(n: int) -> str:
    """Return an English cardinal for 0 <= n <= 99."""
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError("number_words expects an int")
    if n < 0 or n > 99:
        raise ValueError("number_words supports 0..99")
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    if ones == 0:
        return _TENS[tens]
    return f"{_TENS[tens]}-{_ONES[ones]}"


def _hex(n: int) -> str:
    return f"0x{n:02x}"


def format_number(
    n: int,
    rng: random.Random,
    *,
    style: str | None = None,
    axis: str | None = None,
) -> str:
    """Render one integer with a randomly selected surface form.

    ``axis`` may be "x" or "y" and enables an ``x=12`` style. The function is
    only used for non-negative integer coordinates in the seed domains.
    """
    styles = ["decimal", "padded", "words", "hex", "bracket"]
    if axis in {"x", "y"}:
        styles.extend(["eq", "labeled"])
    chosen = style or rng.choice(styles)
    if chosen == "decimal":
        return str(n)
    if chosen == "padded":
        return f"{n:02d}"
    if chosen == "words":
        return number_words(n)
    if chosen == "hex":
        return _hex(n)
    if chosen == "bracket":
        return f"[{n}]"
    if chosen == "eq":
        return f"{axis}={n}"
    if chosen == "labeled":
        return f"{axis} {n}"
    raise ValueError(f"unknown number style {chosen!r}")


COORD_STYLES = (
    "paren",
    "keyed",
    "bare",
    "by",
    "hex",
    "words",
    "colrow",
    "slash",
    "bracket",
    "labeled",
)


def format_coord(
    x: int,
    y: int,
    rng: random.Random,
    *,
    style: str | None = None,
    compact: bool = False,
) -> str:
    """Render an (x, y) pair with a randomly selected surface form.

    ``compact`` restricts the choice to short forms suitable for body lists.
    All forms make the x/y ordering explicit enough for the generator's
    coordinate convention (x=column/east, y=row/south); ``bare`` and ``slash``
    rely on the prompt's coordinate legend.
    """
    styles = ("bare", "slash") if compact else COORD_STYLES
    chosen = style or rng.choice(styles)
    if chosen == "paren":
        return f"({x}, {y})"
    if chosen == "keyed":
        return f"x={x}, y={y}"
    if chosen == "bare":
        return f"{x}, {y}"
    if chosen == "by":
        return f"{x} by {y}"
    if chosen == "hex":
        return f"({_hex(x)}, {_hex(y)})"
    if chosen == "words":
        return f"({number_words(x)}, {number_words(y)})"
    if chosen == "colrow":
        return f"col {x}, row {y}"
    if chosen == "slash":
        return f"{x}/{y}"
    if chosen == "bracket":
        return f"[{x}, {y}]"
    if chosen == "labeled":
        return f"x {x}, y {y}"
    raise ValueError(f"unknown coordinate style {chosen!r}")


# ---------------------------------------------------------------------------
# Synonym substitution
# ---------------------------------------------------------------------------

DOMAIN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "snake": ("serpent", "viper"),
    "apple": ("fruit", "prize", "morsel"),
    "body": ("tail", "torso"),
    "grid": ("board", "arena", "field"),
    "cell": ("square", "tile"),
    "move": ("step", "action"),
    "moves": ("steps", "actions"),
    "sprint": ("dash", "rush"),
    "direction": ("heading", "bearing"),
    "head": ("head",),  # kept stable: "front" would collide with direction
    "segment": ("link", "section"),
    "segments": ("links", "sections"),
}

_SYNONYM_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(DOMAIN_SYNONYMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _match_case(source: str, replacement: str) -> str:
    if source.isupper() and len(source) > 1:
        return replacement.upper()
    if source[0].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def apply_synonyms(
    text: str,
    rng: random.Random,
    *,
    rate: float = 0.7,
    synonyms: dict[str, Sequence[str]] | None = None,
) -> str:
    """Substitute domain vocabulary once per occurrence.

    Replacements are made in a single regex pass, so a replacement is never
    itself substituted. Option labels (left/right/forward) and compass words
    are not in the table and therefore never change.
    """
    table = synonyms or DOMAIN_SYNONYMS
    if not table:
        return text
    pattern = _SYNONYM_PATTERN if synonyms is None else re.compile(
        r"\b(" + "|".join(sorted(table, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )

    def repl(match: re.Match[str]) -> str:
        source = match.group(0)
        choices = [c for c in table.get(source.lower(), ()) if c.lower() != source.lower()]
        if not choices or rng.random() >= rate:
            return source
        return _match_case(source, rng.choice(choices))

    return pattern.sub(repl, text)


# ---------------------------------------------------------------------------
# Filler / noise
# ---------------------------------------------------------------------------

FILLER_SENTENCES: tuple[str, ...] = (
    "The arena lights are dim.",
    "A crowd watches from the stands.",
    "The floor tiles are worn smooth.",
    "Nothing else is moving.",
    "This is a standard match.",
    "The clock is ticking.",
    "The air is warm and still.",
    "A bell rings somewhere behind the wall.",
    "The scoreboard is blank.",
    "Dust hangs in the air.",
)


def insert_fillers(
    clauses: Sequence[str],
    rng: random.Random,
    *,
    max_fillers: int = 2,
    probability: float = 0.6,
) -> list[str]:
    """Return clauses with 0..max_fillers neutral sentences inserted.

    Fillers never state a fact about the snake, apple, board, or policy.
    """
    out = list(clauses)
    if max_fillers <= 0 or not out:
        return out
    count = 0
    available = list(FILLER_SENTENCES)
    rng.shuffle(available)
    while count < max_fillers and available and rng.random() < probability:
        filler = available.pop()
        position = rng.randrange(len(out) + 1)
        out.insert(position, filler)
        count += 1
    return out


# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------


def ensure_sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    if text[-1] not in ".!?":
        text += "."
    return text


def join_sentences(parts: Iterable[str]) -> str:
    cleaned = [ensure_sentence(p) for p in parts if p and p.strip()]
    return " ".join(cleaned)


def lowercase_first(text: str) -> str:
    if not text:
        return text
    return text[0].lower() + text[1:]


__all__ = [
    "number_words",
    "format_number",
    "format_coord",
    "COORD_STYLES",
    "DOMAIN_SYNONYMS",
    "apply_synonyms",
    "FILLER_SENTENCES",
    "insert_fillers",
    "ensure_sentence",
    "join_sentences",
    "lowercase_first",
]
