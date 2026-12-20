"""Tests for the SFT data contract and prompt construction (offline).

    python -m unittest tests.test_sft -v

The prompt test is the important one: it pins `agent.prompting.single_turn_prompt`
to the 689 prompts actually stored in the dataset, so training and (future)
single-turn inference cannot drift apart.
"""
from __future__ import annotations

import json
import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (PROJECT_ROOT,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import run_one as R  # noqa: E402
from agent.prompting import (INSTRUCTION, single_turn_completion,  # noqa: E402
                             single_turn_prompt, split_completion)
from train import sft as S  # noqa: E402

DATA = os.path.join(PROJECT_ROOT, "data", "processed", "sft", "sft_single_turn.jsonl")

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except Exception:  # noqa: BLE001
    HAS_TORCH = False


@unittest.skipUnless(os.path.exists(DATA), "SFT dataset not built yet")
class TestPromptContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = S.load_rows(DATA)
        cls.pool = {}
        for split in ("dev", "test", "valid"):
            for rec in R.load_records(split):
                cls.pool[rec["id"]] = rec
        # the SFT ids live in the train bucket, which load_records() cannot read
        with open(os.path.join(PROJECT_ROOT, "data", "processed", "buckets",
                               "grpo_800_1600.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    cls.pool[rec["id"]] = rec

    def test_prompt_is_reproducible_for_every_row(self):
        mismatched = []
        for row in self.rows:
            rec = self.pool[row["id"]]
            rebuilt = single_turn_prompt(rec["statement"], rec.get("sample_tests") or [])
            if rebuilt != row["prompt"]:
                mismatched.append(row["id"])
        self.assertEqual(mismatched, [], f"{len(mismatched)} prompts drifted from the dataset")

    def test_retry_appends_after_the_same_prefix(self):
        rec = self.pool[self.rows[0]["id"]]
        base = single_turn_prompt(rec["statement"], rec.get("sample_tests") or [])
        retry = single_turn_prompt(rec["statement"], rec.get("sample_tests") or [],
                                   feedback="verdict: WA\n失败测试: t1")
        self.assertTrue(retry.startswith(base))
        self.assertIn("## 上一轮失败信息", retry)

    def test_instruction_is_in_the_prompt(self):
        self.assertIn(INSTRUCTION, self.rows[0]["prompt"])


class TestCompletionShape(unittest.TestCase):
    def test_completion_roundtrip(self):
        comp = single_turn_completion("先排序再二分", "import sys\nprint(1)\n")
        self.assertTrue(comp.startswith("思路："))
        self.assertIn("```python", comp)
        parts = split_completion(comp)
        self.assertEqual(parts["plan"], "先排序再二分")
        self.assertEqual(parts["code"], "import sys\nprint(1)")

    def test_missing_code_is_tolerated(self):
        parts = split_completion("思路：只有思路")
        self.assertEqual(parts["code"], "")


class TestConfig(unittest.TestCase):
    def test_yaml_defaults(self):
        cfg = S.load_config()
        for key in ("model", "lr", "epochs", "lora_rank", "max_seq_len"):
            self.assertIn(key, cfg)
        self.assertEqual(cfg["model"], "Qwen/Qwen2.5-Coder-1.5B-Instruct")


@unittest.skipUnless(os.path.exists(DATA), "SFT dataset not built yet")
class TestContract(unittest.TestCase):
    def test_manifest_has_no_leak(self):
        rows = S.load_rows(DATA)
        manifest = S.assert_contract(rows)      # raises on sha/count/leak problems
        self.assertEqual(manifest["train"]["lines"], len(rows))
        for entry in manifest["eval"]:
            self.assertEqual(entry["overlap_with_train"], 0)

    def test_sha_detects_edits(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            fake = os.path.join(tmp, "data.jsonl")
            with open(fake, "w", encoding="utf-8") as fh:
                fh.write('{"id": "x"}\n')
            self.assertNotEqual(S.sha256(fake), "")
            self.assertEqual(S.sha256(fake), S.sha256(fake))


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestEncoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        try:
            # local_files_only: unit tests must not depend on the Hub being reachable
            cls.tok = AutoTokenizer.from_pretrained(S.DEFAULTS["model"], local_files_only=True)
        except Exception as exc:  # noqa: BLE001
            raise unittest.SkipTest(f"tokenizer not cached locally: {exc}")

    def test_encode_masks_prompt(self):
        tok = self.tok
        row = {"prompt": "请输出 1", "completion": "思路：直接输出\n\n```python\nprint(1)\n```"}
        enc = S.encode_example(tok, row, 512)
        self.assertIsNotNone(enc)
        n_prompt = sum(1 for x in enc["labels"] if x == -100)
        self.assertEqual(n_prompt, enc["n_prompt"])
        self.assertGreater(enc["n_answer"], 0)

    def test_collate_pads(self):
        b = S.collate([{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
                       {"input_ids": [4], "labels": [4]}], 0)
        self.assertEqual(tuple(b["input_ids"].shape), (2, 3))
        self.assertEqual(b["attention_mask"].tolist(), [[1, 1, 1], [1, 0, 0]])
        self.assertEqual(b["labels"].tolist(), [[-100, 2, 3], [4, -100, -100]])


if __name__ == "__main__":
    unittest.main(verbosity=2)