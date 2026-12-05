"""Dataset collation for Propel training (M3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import torch
from tokenizers import Tokenizer

from data.schema import field_descriptor
from tokenizer.bpe import UNK_TOKEN, encode

MAX_PROMPT_LEN = 128
MAX_DESCRIPTOR_LEN = 64
MAX_OPTION_LEN = 16
TYPE_IDS = {"enum": 0, "bool": 1, "number": 2}


def load_records(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def _ids(tokenizer: Tokenizer, text: str, limit: int) -> list[int]:
    ids = encode(tokenizer, text, max_length=limit)
    if ids:
        return ids
    return [tokenizer.token_to_id(UNK_TOKEN)]


def make_sample(
    record: dict[str, Any], tokenizer: Tokenizer
) -> dict[str, Any]:
    fields: list[dict[str, Any]] = []
    for index, field in enumerate(record["schema"]["fields"]):
        name = field["name"]
        field_type = field["type"]
        item: dict[str, Any] = {
            "descriptor_ids": _ids(
                tokenizer, field_descriptor(field), MAX_DESCRIPTOR_LEN
            ),
            "type": TYPE_IDS[field_type],
            "field_index": min(index, 63),
            "enum_target": -100,
            "bool_target": 0.0,
            "num_target": 0.0,
            "num_min": 0.0,
            "num_max": 1.0,
            "num_is_int": False,
            "int_target": -100,
            "int_classifiable": False,
            "option_ids": [],
        }
        target = record["targets"][name]
        if field_type == "enum":
            item["option_ids"] = [
                _ids(tokenizer, option, MAX_OPTION_LEN)
                for option in field["options"]
            ]
            item["enum_target"] = field["options"].index(target)
        elif field_type == "bool":
            item["bool_target"] = float(bool(target))
        else:
            low, high = float(field["min"]), float(field["max"])
            item["num_target"] = (float(target) - low) / (high - low)
            item["num_min"] = low
            item["num_max"] = high
            is_int = field["dtype"] == "int"
            item["num_is_int"] = is_int
            if is_int and 0 <= low <= high <= 63:
                item["int_target"] = int(target) - int(low)
                item["int_classifiable"] = True
        fields.append(item)
    prompt_ids = _ids(tokenizer, record["prompt"], MAX_PROMPT_LEN)
    return {"prompt_ids": prompt_ids, "fields": fields}


def collate(samples: Iterable[dict[str, Any]]) -> dict[str, torch.Tensor]:
    samples = list(samples)
    batch = len(samples)
    prompt_len = max(len(s["prompt_ids"]) for s in samples)
    max_fields = max(len(s["fields"]) for s in samples)
    desc_len = max(
        (len(f["descriptor_ids"]) for s in samples for f in s["fields"]),
        default=1,
    )
    max_options = max(
        (len(f["option_ids"]) for s in samples for f in s["fields"]),
        default=1,
    )
    option_len = max(
        (
            len(option)
            for s in samples
            for f in s["fields"]
            for option in f["option_ids"]
        ),
        default=1,
    )

    prompt_ids = torch.zeros((batch, prompt_len), dtype=torch.long)
    prompt_mask = torch.zeros((batch, prompt_len), dtype=torch.bool)
    descriptor_ids = torch.zeros(
        (batch, max_fields, desc_len), dtype=torch.long
    )
    descriptor_mask = torch.zeros(
        (batch, max_fields, desc_len), dtype=torch.bool
    )
    option_ids = torch.zeros(
        (batch, max_fields, max_options, option_len), dtype=torch.long
    )
    option_mask = torch.zeros(
        (batch, max_fields, max_options, option_len), dtype=torch.bool
    )
    field_types = torch.zeros((batch, max_fields), dtype=torch.long)
    field_indices = torch.zeros((batch, max_fields), dtype=torch.long)
    field_mask = torch.zeros((batch, max_fields), dtype=torch.bool)
    enum_targets = torch.full((batch, max_fields), -100, dtype=torch.long)
    bool_targets = torch.zeros((batch, max_fields), dtype=torch.float)
    num_targets = torch.zeros((batch, max_fields), dtype=torch.float)
    num_min = torch.zeros((batch, max_fields), dtype=torch.float)
    num_max = torch.ones((batch, max_fields), dtype=torch.float)
    num_is_int = torch.zeros((batch, max_fields), dtype=torch.bool)
    int_targets = torch.full((batch, max_fields), -100, dtype=torch.long)
    int_classifiable = torch.zeros((batch, max_fields), dtype=torch.bool)

    for b, sample in enumerate(samples):
        ids = sample["prompt_ids"]
        prompt_ids[b, : len(ids)] = torch.tensor(ids)
        prompt_mask[b, : len(ids)] = True
        for f, field in enumerate(sample["fields"]):
            field_mask[b, f] = True
            field_types[b, f] = field["type"]
            field_indices[b, f] = field["field_index"]
            desc = field["descriptor_ids"]
            descriptor_ids[b, f, : len(desc)] = torch.tensor(desc)
            descriptor_mask[b, f, : len(desc)] = True
            enum_targets[b, f] = field["enum_target"]
            bool_targets[b, f] = field["bool_target"]
            num_targets[b, f] = field["num_target"]
            num_min[b, f] = field["num_min"]
            num_max[b, f] = field["num_max"]
            num_is_int[b, f] = field["num_is_int"]
            int_targets[b, f] = field["int_target"]
            int_classifiable[b, f] = field["int_classifiable"]
            for o, option in enumerate(field["option_ids"]):
                option_ids[b, f, o, : len(option)] = torch.tensor(option)
                option_mask[b, f, o, : len(option)] = True

    return {
        "prompt_ids": prompt_ids,
        "prompt_mask": prompt_mask,
        "descriptor_ids": descriptor_ids,
        "descriptor_mask": descriptor_mask,
        "option_ids": option_ids,
        "option_mask": option_mask,
        "field_types": field_types,
        "field_indices": field_indices,
        "field_mask": field_mask,
        "enum_targets": enum_targets,
        "bool_targets": bool_targets,
        "num_targets": num_targets,
        "num_min": num_min,
        "num_max": num_max,
        "num_is_int": num_is_int,
        "int_targets": int_targets,
        "int_classifiable": int_classifiable,
    }
