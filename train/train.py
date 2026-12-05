"""Train Propel (M3) and run the 500-sample overfit test.

Usage:
    python -m train.train --overfit 500 --steps 400

This is CPU-friendly by design. The M3 goal is to prove the architecture can
learn, not to produce the final model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model.propel import ModelConfig, PropelModel
from tokenizer.bpe import DEFAULT_PATH as DEFAULT_TOKENIZER
from tokenizer.bpe import load_tokenizer
from train.data import collate, load_records, make_sample
from train.losses import typed_loss, typed_metrics

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "out" / "snake" / "train.jsonl"
DEFAULT_MANIFEST = ROOT / "manifests" / "m3_overfit.json"
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "m3_overfit.pt"


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except Exception:
        return "unknown"


def _lr_lambda(step: int, warmup: int, total: int, final_ratio: float):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return final_ratio + (1.0 - final_ratio) * cosine


def _evaluate(
    model: PropelModel,
    loader: DataLoader,
    number_loss: str,
    number_weight: float,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    aggregate: dict[str, float] = {}
    with torch.no_grad():
        for batch in loader:
            outputs = model(**batch)
            loss, _ = typed_loss(outputs, batch, number_loss=number_loss, number_weight=number_weight)
            metrics = typed_metrics(outputs, batch)
            total_loss += float(loss.item())
            total_batches += 1
            for key, value in metrics.items():
                if key == "fields":
                    aggregate[key] = aggregate.get(key, 0) + value
                else:
                    aggregate[key] = aggregate.get(key, 0.0) + value
    result = {
        key: value / max(1, total_batches)
        for key, value in aggregate.items()
        if key != "fields"
    }
    result["loss"] = total_loss / max(1, total_batches)
    result["fields"] = aggregate.get("fields", 0)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--overfit", type=int, default=500)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument(
        "--number-loss", choices=("gaussian", "huber", "mse"), default="gaussian"
    )
    parser.add_argument("--number-weight", type=float, default=1.0)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.threads))
    started = time.time()

    tokenizer = load_tokenizer(args.tokenizer)
    records = load_records(args.data, args.overfit)
    samples = [make_sample(record, tokenizer) for record in records]
    loader = DataLoader(
        samples,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        drop_last=False,
    )
    eval_loader = DataLoader(
        samples,
        batch_size=len(samples),
        shuffle=False,
        collate_fn=collate,
    )

    model = PropelModel(ModelConfig(dropout=args.dropout))
    parameter_count = model.num_parameters
    if parameter_count > 3_500_000:
        raise RuntimeError(
            f"parameter count {parameter_count} exceeds the 3.5M hard ceiling"
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: _lr_lambda(step, args.warmup, args.steps, 1e-5 / args.lr),
    )

    model.train()
    step = 0
    running_loss = 0.0
    running_count = 0
    best_field_accuracy = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    while step < args.steps:
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(**batch)
            loss, _ = typed_loss(
                outputs,
                batch,
                number_loss=args.number_loss,
                number_weight=args.number_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            running_loss += float(loss.item())
            running_count += 1
            if step % 25 == 0 or step == 1:
                print(
                    f"step {step}/{args.steps} loss {running_loss / running_count:.4f}",
                    flush=True,
                )
                running_loss = 0.0
                running_count = 0
            if args.eval_every and step % args.eval_every == 0:
                eval_metrics = _evaluate(
                    model, eval_loader, args.number_loss, args.number_weight
                )
                print(
                    f"eval step {step}/{args.steps} "
                    f"field {eval_metrics['field_accuracy']:.4f} "
                    f"all {eval_metrics['all_fields_accuracy']:.4f} "
                    f"enum {eval_metrics['enum_accuracy']:.4f} "
                    f"bool {eval_metrics['bool_accuracy']:.4f} "
                    f"number {eval_metrics['number_accuracy']:.4f}",
                    flush=True,
                )
                if eval_metrics["field_accuracy"] > best_field_accuracy:
                    best_field_accuracy = eval_metrics["field_accuracy"]
                    best_state = {
                        name: value.detach().clone()
                        for name, value in model.state_dict().items()
                    }
                model.train()
            if step >= args.steps:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    metrics = _evaluate(model, eval_loader, args.number_loss, args.number_weight)
    elapsed = time.time() - started
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": model.config.__dict__,
            "parameter_count": parameter_count,
            "tokenizer_sha256": hashlib.sha256(
                args.tokenizer.read_bytes()
            ).hexdigest(),
        },
        args.checkpoint,
    )

    checkpoint_bytes = args.checkpoint.read_bytes()
    manifest = {
        "milestone": "M3",
        "kind": "overfit_test",
        "git_sha": _git_sha(),
        "command": "python -m train.train " + " ".join(sys.argv[1:]),
        "seed": args.seed,
        "dropout": args.dropout,
        "data": str(args.data),
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "overfit_samples": len(samples),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "eval_every": args.eval_every,
        "number_head": "gaussian+64bin",
        "number_loss": args.number_loss,
        "number_weight": args.number_weight,
        "parameter_count": parameter_count,
        "parameter_ceiling": 3_500_000,
        "tokenizer_sha256": hashlib.sha256(
            args.tokenizer.read_bytes()
        ).hexdigest(),
        "elapsed_seconds": round(elapsed, 2),
        "metrics": metrics,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "checkpoint_bytes": len(checkpoint_bytes),
        "passed": metrics["all_fields_accuracy"] >= 0.99,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    if not manifest["passed"]:
        raise SystemExit("overfit test did not reach 99% all-fields accuracy")


if __name__ == "__main__":
    main()
