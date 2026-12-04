"""Reference tokenizer helpers shared by training and evaluation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "tokenizer" / "tokenizer.json"
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
_DIGIT_SPLIT = re.compile(r"(\d+)")
_SPLIT_CACHE: dict[tuple[int, int], list[int]] = {}


def load_tokenizer(path: str | Path = DEFAULT_PATH) -> Tokenizer:
    _SPLIT_CACHE.clear()
    return Tokenizer.from_file(str(path))


def _split_token(tokenizer: Tokenizer, token_id: int) -> list[int]:
    """Split a BPE token so decimal digits are always individual tokens.

    The raw 8k byte-level BPE vocabulary compresses phrases like
    ``", y=30"`` into one token.  That makes exact coordinate reads hard.
    Splitting only the digit runs keeps non-numeric compression while giving
    every decimal digit its own token.  The resulting sequence is still a
    byte-level BPE tokenization and round-trips exactly.
    """
    key = (id(tokenizer), token_id)
    cached = _SPLIT_CACHE.get(key)
    if cached is not None:
        return cached

    text = tokenizer.decode([token_id])
    pieces: list[int] = []
    for segment in _DIGIT_SPLIT.split(text):
        if not segment:
            continue
        if segment.isdigit():
            for char in segment:
                pieces.append(tokenizer.token_to_id(char))
        else:
            pieces.extend(
                tokenizer.encode(segment, add_special_tokens=False).ids
            )
    _SPLIT_CACHE[key] = pieces
    return pieces


def encode(
    tokenizer: Tokenizer,
    text: str,
    *,
    max_length: int = 128,
) -> list[int]:
    """Encode text, splitting digits, and truncate from the right."""
    ids: list[int] = []
    for token_id in tokenizer.encode(text, add_special_tokens=False).ids:
        ids.extend(_split_token(tokenizer, token_id))
    return ids[:max_length]


def encode_batch(
    tokenizer: Tokenizer,
    texts: Sequence[str],
    *,
    max_length: int = 128,
) -> list[list[int]]:
    return [encode(tokenizer, text, max_length=max_length) for text in texts]


__all__ = [
    "DEFAULT_PATH",
    "PAD_TOKEN",
    "UNK_TOKEN",
    "load_tokenizer",
    "encode",
    "encode_batch",
]
