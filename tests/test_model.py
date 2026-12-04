"""Tokenizer, model-shape, and typed-head tests for M3."""

from __future__ import annotations

import unittest

import torch

from model.propel import ModelConfig, PropelModel
from tokenizer.bpe import PAD_TOKEN, UNK_TOKEN, encode as encode_text
from tokenizer.bpe import load_tokenizer
from train.data import collate, make_sample
from train.losses import typed_loss, typed_metrics


class TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer = load_tokenizer()

    def test_vocab_and_specials(self) -> None:
        self.assertEqual(self.tokenizer.get_vocab_size(), 8192)
        self.assertEqual(self.tokenizer.token_to_id(PAD_TOKEN), 0)
        self.assertEqual(self.tokenizer.token_to_id(UNK_TOKEN), 1)

    def test_roundtrip(self) -> None:
        text = "Heading south. Head at (58, 30). Prize at (15, 58)."
        ids = encode_text(self.tokenizer, text)
        self.assertTrue(ids)
        self.assertEqual(self.tokenizer.decode(ids), text)

    def test_digits_are_split(self) -> None:
        ids = encode_text(self.tokenizer, "Head at (58, 30). Prize at (15, 58).")
        for token_id in ids:
            decoded = self.tokenizer.decode([token_id])
            self.assertLessEqual(sum(char.isdigit() for char in decoded), 1)

    def test_prompt_fits_limit(self) -> None:
        text = ("Head at (58, 30). Prize at (15, 58). " * 20) + "x " * 500
        ids = encode_text(self.tokenizer, text)
        self.assertLessEqual(len(ids), 128)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer = load_tokenizer()
        cls.model = PropelModel(ModelConfig())
        cls.model.eval()
        record = {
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
        cls.batch = collate([make_sample(record, cls.tokenizer)])

    def test_parameter_budget(self) -> None:
        self.assertGreater(self.model.num_parameters, 1_500_000)
        self.assertLessEqual(self.model.num_parameters, 3_500_000)

    def test_forward_shapes_and_loss(self) -> None:
        outputs = self.model(**self.batch)
        self.assertEqual(outputs["enum_logits"].shape, (1, 3, 3))
        self.assertEqual(outputs["bool_logits"].shape, (1, 3))
        self.assertEqual(outputs["num_mu"].shape, (1, 3))
        loss, _ = typed_loss(outputs, self.batch)
        self.assertTrue(torch.isfinite(loss))
        metrics = typed_metrics(outputs, self.batch)
        self.assertIn("all_fields_accuracy", metrics)

    def test_enum_head_is_order_invariant(self) -> None:
        with torch.no_grad():
            outputs = self.model(**self.batch)
        logits = outputs["enum_logits"][0, 0]
        self.assertTrue(torch.isfinite(logits).all())
        # The option dimension is produced from option text embeddings, not a
        # positional classifier, so a permutation must permute the logits.
        perm = torch.tensor([2, 0, 1])
        reordered = self.batch.copy()
        reordered["option_ids"] = self.batch["option_ids"][:, :, perm]
        reordered["option_mask"] = self.batch["option_mask"][:, :, perm]
        with torch.no_grad():
            out2 = self.model(**reordered)
        self.assertTrue(
            torch.allclose(
                out2["enum_logits"][0, 0],
                logits[perm],
                atol=1e-5,
            )
        )


if __name__ == "__main__":
    unittest.main()
