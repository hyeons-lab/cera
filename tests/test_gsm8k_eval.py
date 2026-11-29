#!/usr/bin/env python3
"""Unit tests for scripts/gsm8k_eval.py answer extraction and scoring."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import scripts.gsm8k_eval as gsm8k


class TestGsm8kEval(unittest.TestCase):
    def test_extract_answer(self) -> None:
        cases = [
            ("She earns 9 * 2 = 18 dollars.\n\\boxed{18}", "18"),
            ("The total is \\boxed{1,250} and 3 boxes remain.", "1250"),
            ("5 + 7 = 12 apples.\n#### 12", "12"),
            ("It drops 4 degrees and ends at -3 degrees.", "-3"),
            ("Each costs $2.50, so 4 cost $10.00.", "10.00"),
            ("No numbers here.", None),
            ("#### Step 1: Add\n5 + 7 = 12 apples.\n#### Step 2: Answer\nShe has 12 apples.", "12"),
            ("#### 1. Add the apples\n5 + 7 = 12 apples.", "12"),
            ("The profit is \\boxed{70{,}000}.", "70000"),
            ("The profit is \\boxed{70\\,000}.", "70000"),
            ("We put it in \\boxed{} later. 3 + 4 = 7, so she pays 7 dollars.", "7"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(gsm8k.extract_answer(text), expected)

    def test_gold_answer_and_scoring(self) -> None:
        self.assertEqual(gsm8k.gold_answer("48 / 2 = 24 clips\n#### 1,024"), "1024")
        self.assertTrue(gsm8k.is_correct("10.00", "10"))
        self.assertFalse(gsm8k.is_correct("11", "10"))
        self.assertFalse(gsm8k.is_correct(None, "10"))
        self.assertFalse(gsm8k.is_correct("not-a-number", "10"))
        self.assertFalse(gsm8k.is_correct("10", "not-a-number"))

    def test_prompt_turns_thinking_off(self) -> None:
        prompt = gsm8k.build_prompt("What is 2 + 3?")
        self.assertTrue(prompt.startswith("<|startoftext|><|im_start|>user\nWhat is 2 + 3?\n"))
        self.assertTrue(prompt.endswith("<|im_end|>\n<|im_start|>assistant\n<think></think>"))

    def test_load_questions_downloads_with_timeout_and_cleans_part_on_error(self) -> None:
        payload = (
            json.dumps({"question": "Q1", "answer": "#### 1"})
            + "\n"
            + json.dumps({"question": "Q2", "answer": "#### 2"})
            + "\n"
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "test.jsonl"
            resp = io.BytesIO(payload)
            with mock.patch("scripts.gsm8k_eval.urllib.request.urlopen", return_value=resp) as open_mock:
                rows = gsm8k.load_questions(path, 1)
            open_mock.assert_called_once_with(gsm8k.TEST_URL, timeout=gsm8k.DOWNLOAD_TIMEOUT_S)
            self.assertEqual([r["question"] for r in rows], ["Q1"])
            self.assertTrue(path.exists())
            self.assertFalse(path.with_name("test.jsonl.part").exists())

            with self.assertRaises(SystemExit):
                gsm8k.load_questions(path, 5)

            fail_path = Path(tmp) / "fail" / "test.jsonl"
            with mock.patch(
                "scripts.gsm8k_eval.urllib.request.urlopen",
                side_effect=OSError("network down"),
            ):
                with self.assertRaises(OSError):
                    gsm8k.load_questions(fail_path, 1)
            self.assertFalse(fail_path.exists())
            self.assertFalse(fail_path.with_name("test.jsonl.part").exists())

    def test_generate_checks_rust_log_and_generated_tokens(self) -> None:
        ok_short = subprocess.CompletedProcess([], 0, stdout="42", stderr="Generated tokens: 3\n")
        ok_cap = subprocess.CompletedProcess([], 0, stdout="42", stderr="Generated tokens: 5\n")
        bad_rc = subprocess.CompletedProcess([], 2, stdout="", stderr="boom")
        no_count = subprocess.CompletedProcess([], 0, stdout="42", stderr="no trailer")

        with mock.patch("scripts.gsm8k_eval.subprocess.run", side_effect=[ok_short, ok_cap, bad_rc, no_count]) as run_mock:
            out, trunc = gsm8k.generate(Path("cera"), Path("m.gguf"), "npu", 5, "hi")
            self.assertEqual((out, trunc), ("42", False))
            self.assertEqual(run_mock.call_args.kwargs["env"]["RUST_LOG"], "off")

            _, trunc2 = gsm8k.generate(Path("cera"), Path("m.gguf"), "npu", 5, "hi")
            self.assertTrue(trunc2)

            with self.assertRaises(SystemExit):
                gsm8k.generate(Path("cera"), Path("m.gguf"), "npu", 5, "hi")
            with self.assertRaises(SystemExit):
                gsm8k.generate(Path("cera"), Path("m.gguf"), "npu", 5, "hi")


if __name__ == "__main__":
    unittest.main()
