"""Train the shared byte-level BPE tokenizer for Propel (M3).

Usage:
    python -m tokenizer.train_bpe

Reads the generated snake corpus from ``data/out/snake`` and writes
``tokenizer/tokenizer.json`` plus ``tokenizer/tokenizer_manifest.json``.
The tokenizer is shared by prompts and schema descriptors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Iterator

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizers.pre_tokenizers import ByteLevel

from data.schema import schema_descriptors
from tokenizer.bpe import encode as encode_text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "out" / "snake"
DEFAULT_OUT = ROOT / "tokenizer" / "tokenizer.json"
DEFAULT_MANIFEST = ROOT / "tokenizer" / "tokenizer_manifest.json"
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def _iter_corpus(data_dir: Path) -> Iterator[str]:
    seen: set[str] = set()
    for path in sorted(data_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                prompt = record["prompt"]
                if prompt not in seen:
                    seen.add(prompt)
                    yield prompt
                for descriptor in schema_descriptors(record["schema"]):
                    if descriptor not in seen:
                        seen.add(descriptor)
                        yield descriptor


def train_tokenizer(
    data_dir: Path,
    output: Path,
    *,
    vocab_size: int = 8192,
    min_frequency: int = 2,
) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    # The snake corpus has only ~364 distinct whitespace words, so a
    # whitespace/regex pre-tokenizer cannot fill an 8192-token vocabulary.
    # Raw byte-level BPE (no regex split) is still byte-level and lets the
    # vocabulary reach the frozen 8192 size.
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=[PAD_TOKEN, UNK_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(_iter_corpus(data_dir), trainer=trainer)
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output))
    return tokenizer


def _token_lengths(
    tokenizer: Tokenizer, data_dir: Path, *, split_digits: bool
) -> dict[str, object]:
    lengths: list[int] = []
    truncated = 0
    for path in sorted(data_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                prompt = json.loads(line)["prompt"]
                if split_digits:
                    count = len(encode_text(tokenizer, prompt))
                else:
                    count = len(
                        tokenizer.encode(
                            prompt, add_special_tokens=False
                        ).ids
                    )
                lengths.append(count)
                truncated += count > 128
    lengths.sort()
    return {
        "count": len(lengths),
        "min": lengths[0],
        "max": lengths[-1],
        "mean": round(statistics.mean(lengths), 2),
        "p99": lengths[int(0.99 * (len(lengths) - 1))],
        "over_128": truncated,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--vocab-size", type=int, default=8192)
    args = parser.parse_args(argv)

    tokenizer = train_tokenizer(
        args.data, args.out, vocab_size=args.vocab_size
    )
    if tokenizer.get_vocab_size() != args.vocab_size:
        raise RuntimeError(
            f"tokenizer vocab is {tokenizer.get_vocab_size()}, expected {args.vocab_size}"
        )
    pad_id = tokenizer.token_to_id(PAD_TOKEN)
    unk_id = tokenizer.token_to_id(UNK_TOKEN)
    if pad_id != 0 or unk_id != 1:
        raise RuntimeError(f"unexpected special ids: pad={pad_id}, unk={unk_id}")

    stats = _token_lengths(tokenizer, args.data, split_digits=True)
    raw_stats = _token_lengths(tokenizer, args.data, split_digits=False)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    manifest = {
        "version": 1,
        "kind": "byte_level_bpe",
        "vocab_size": tokenizer.get_vocab_size(),
        "pad_id": pad_id,
        "unk_id": unk_id,
        "max_seq_len": 128,
        "postprocess": "split_decimal_digits",
        "tokenizer_sha256": digest,
        "tokenizer_bytes": args.out.stat().st_size,
        "prompt_token_lengths": stats,
        "raw_prompt_token_lengths": raw_stats,
    }
    args.manifest.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
