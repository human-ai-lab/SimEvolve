#!/usr/bin/env python3
"""Exercise the training reward without analysis code, GPUs, or model downloads."""
from __future__ import annotations

import importlib.abc
import math
from pathlib import Path
import shlex
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class BlockAnalysisImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "analysis":
            raise ImportError("Analysis modules are unavailable in the source release")
        return None


sys.meta_path.insert(0, BlockAnalysisImports())

from rl_post.monotonicity import _run_awesome_align, spearman_from_alignments
from rl_post.reward import MonotonicityRewardScorer


def rollout(source: str, hypothesis: str):
    return SimpleNamespace(
        sample={"source_text": source, "src_lang": "en", "tgt_lang": "de"},
        hypothesis=hypothesis,
    )


class MonotonicityRewardChecks(unittest.TestCase):
    def scorer(self):
        scorer = MonotonicityRewardScorer({"reward": {"monotonicity_invalid_value": 0.5}})
        scorer._load_spacy_tokenizer = lambda lang: None
        scorer._tokenize = lambda text, nlp: text.split()
        return scorer

    def test_spearman_order_ties_and_undefined_values(self):
        self.assertAlmostEqual(spearman_from_alignments([(0, 0), (1, 1), (2, 2)]), 1.0)
        self.assertAlmostEqual(spearman_from_alignments([(0, 2), (1, 1), (2, 0)]), -1.0)
        self.assertAlmostEqual(spearman_from_alignments([(0, 0), (0, 1), (1, 2)]), math.sqrt(3) / 2)
        for pairs in ([], [(0, 0)], [(0, 0), (0, 1)]):
            self.assertIsNone(spearman_from_alignments(pairs))

    def test_reward_normalization_and_short_text(self):
        scorer = self.scorer()
        scorer._run_awesome_align = lambda command, pairs: [
            [(0, 0), (1, 1)], [(0, 1), (1, 0)], [],
        ]
        scores = scorer.score_rollouts([
            rollout("a b", "a b"), rollout("a b", "b a"),
            rollout("a b", "x y"), rollout("a", "a"),
        ])
        for actual, expected in zip(scores, [1.0, 0.0, 0.5, 0.5], strict=True):
            self.assertAlmostEqual(actual, expected)

    def test_alignment_failure_retries_and_uses_invalid_score(self):
        scorer = self.scorer()
        with patch.object(scorer, "_run_awesome_align", side_effect=[
            RuntimeError("batch failed"), [[(0, 0), (1, 1)]], RuntimeError("pair failed"),
        ]) as align, self.assertLogs("rl_post.reward", level="WARNING"):
            scores = scorer.score_rollouts([rollout("a b", "a b"), rollout("x y", "x y")])
            self.assertAlmostEqual(scores[0], 1.0)
            self.assertEqual(scores[1], 0.5)
            self.assertEqual(align.call_count, 3)

    def test_alignment_subprocess_and_blank_output_line(self):
        with tempfile.TemporaryDirectory(prefix="monotonicity-check-") as temporary:
            script = Path(temporary) / "fake aligner.py"
            script.write_text(
                "from pathlib import Path\nimport sys\n"
                "lines = Path(sys.argv[1]).read_text().splitlines()\n"
                "assert lines == ['a b ||| c d', 'x y ||| z w']\n"
                "Path(sys.argv[2]).write_text('0-0 1-1\\n\\n')\n"
            )
            command = f'{shlex.quote(sys.executable)} {shlex.quote(str(script))} {{input}} {{output}}'
            pairs = [(["a", "b"], ["c", "d"]), (["x", "y"], ["z", "w"])]
            self.assertEqual(_run_awesome_align(command, pairs), [[(0, 0), (1, 1)], []])


if __name__ == "__main__":
    unittest.main()
