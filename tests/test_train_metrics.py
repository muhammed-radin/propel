"""Metric tests for masked typed outputs (M3)."""

from __future__ import annotations

import unittest

import torch

from tokenizer.bpe import load_tokenizer
from train.data import collate, make_sample
from train.losses import typed_metrics

RECORD = {
    "prompt": "Head at (10, 10). Prize at (20, 30). Heading east.",
    "schema": {
        "schema_id": "test.v1",
        "fields": [
            {
                "name": "move",
                "type": "enum",
                "options": ["left", "right", "forward"],
            },
            {"name": "sprint", "type": "bool"},
            {
                "name": "target_x",
                "type": "number",
                "min": 0,
                "max": 63,
                "dtype": "int",
            },
        ],
    },
    "targets": {"move": "right", "sprint": True, "target_x": 20},
}


class MetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer = load_tokenizer()
        cls.batch = collate([make_sample(RECORD, cls.tokenizer)])

    def test_all_fields_accuracy_ignores_padding(self) -> None:
        batch = self.batch
        enum_logits = torch.full((1, 3, 3), -10.0)
        enum_logits[0, 0, batch["enum_targets"][0, 0]] = 10.0
        outputs = {
            "enum_logits": enum_logits,
            "bool_logits": torch.where(
                batch["bool_targets"] > 0.5,
                torch.full((1, 3), 10.0),
                torch.full((1, 3), -10.0),
            ),
            "num_mu": batch["num_targets"].clone(),
            "num_log_sigma": torch.zeros((1, 3)),
        }
        metrics = typed_metrics(outputs, batch)
        self.assertEqual(metrics["field_accuracy"], 1.0)
        self.assertEqual(metrics["all_fields_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
