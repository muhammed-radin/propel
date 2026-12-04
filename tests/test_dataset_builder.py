"""End-to-end smoke test for the snake dataset builder."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from data import build_dataset
from data.schema import schema_hash, validate_schema


class DatasetBuilderTests(unittest.TestCase):
    def test_small_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "snake"
            manifest = root / "manifest.json"
            inspection = root / "inspection.jsonl"
            argv = [
                "--samples",
                "160",
                "--paraphrases",
                "8",
                "--inspect",
                "12",
                "--unseen-option-samples",
                "16",
                "--unseen-schema-samples",
                "16",
                "--families",
                "24",
                "--out",
                str(out),
                "--manifest-copy",
                str(manifest),
                "--inspection-copy",
                str(inspection),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                code = build_dataset.main(argv)
            self.assertEqual(code, 0)

            records_by_split = {}
            for split in ("train", "val", "test", "unseen_option", "unseen_schema"):
                path = out / f"{split}.jsonl"
                self.assertTrue(path.exists(), split)
                records = [
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                ]
                records_by_split[split] = records
                self.assertTrue(records, split)

            self.assertEqual(len(records_by_split["train"]), 120)
            self.assertEqual(len(records_by_split["val"]), 16)
            self.assertEqual(len(records_by_split["test"]), 24)
            self.assertEqual(len(records_by_split["unseen_option"]), 16)
            self.assertEqual(len(records_by_split["unseen_schema"]), 16)

            for split, records in records_by_split.items():
                for record in records:
                    validate_schema(record["schema"])
                    self.assertEqual(
                        list(record["targets"]),
                        [field["name"] for field in record["schema"]["fields"]],
                    )
                    self.assertEqual(
                        record["meta"]["schema_hash"], schema_hash(record["schema"])
                    )
                    self.assertEqual(
                        list(record["oracle"]),
                        ["move", "sprint", "target_x", "target_y"],
                    )
                    if split == "unseen_schema":
                        self.assertEqual(record["schema"]["schema_id"], "snake.alt.v1")
                    else:
                        self.assertEqual(record["schema"]["schema_id"], "snake.v1")

            # Paraphrases of one state never cross a main split.
            state_splits = {}
            for split in ("train", "val", "test"):
                for record in records_by_split[split]:
                    state_id = record["meta"]["state_id"]
                    state_splits.setdefault(state_id, set()).add(split)
            self.assertTrue(all(len(v) == 1 for v in state_splits.values()))

            # Each main state has eight distinct surface forms.
            prompts_by_state = {}
            for split in ("train", "val", "test"):
                for record in records_by_split[split]:
                    prompts_by_state.setdefault(record["meta"]["state_id"], set()).add(
                        record["prompt"]
                    )
            self.assertTrue(
                all(len(prompts) == 8 for prompts in prompts_by_state.values())
            )

            # Training schemas are augmented sometimes; val/test are canonical.
            self.assertTrue(
                any(r["meta"]["augmented"] for r in records_by_split["train"])
            )
            self.assertFalse(
                any(r["meta"]["augmented"] for r in records_by_split["val"])
            )
            self.assertFalse(
                any(r["meta"]["augmented"] for r in records_by_split["test"])
            )

            manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(manifest_data["counts"]["main"], 160)
            self.assertTrue(manifest_data["checks"]["schema_valid"])
            self.assertEqual(
                len(manifest_data["files"]["train"]["sha256"]), 64
            )
            self.assertTrue(inspection.exists())
            self.assertEqual(
                len(inspection.read_text(encoding="utf-8").splitlines()), 12
            )


if __name__ == "__main__":
    unittest.main()
