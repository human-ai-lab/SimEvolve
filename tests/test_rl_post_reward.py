from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rl_post.reward import CompositeRewardScorer, NGramRepetitionRewardScorer


def rollout(tgt_lang: str, chunk_texts: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        sample={
            "source_text": "source",
            "target_text": "target",
            "tgt_lang": tgt_lang,
        },
        hypothesis=" ".join(chunk_texts),
        chunk_texts=chunk_texts,
        reward_components={},
    )


class DummyCometScorer:
    name = "xcomet"

    def __init__(self, value: float) -> None:
        self.value = value

    def score_texts(self, sources: list[str], hypotheses: list[str], references: list[str]) -> list[float]:
        return [self.value] * len(hypotheses)

    def close(self) -> None:
        pass


class DummyComponentScorer:
    def __init__(self, name: str, value: float) -> None:
        self.name = name
        self.value = value

    def score_rollouts(self, rollouts: list[SimpleNamespace]) -> list[float]:
        return [self.value] * len(rollouts)

    def close(self) -> None:
        pass


def test_ngram_repetition_zh_char_4gram_excess_only() -> None:
    scorer = NGramRepetitionRewardScorer({"reward": {}})

    scores = scorer.score_rollouts([rollout("zh", ["一二三四五六", "一二三四五七"])])

    assert scores == pytest.approx([2 / 3 - 0.65])


def test_ngram_repetition_ja_char_4gram_normalizes_whitespace() -> None:
    scorer = NGramRepetitionRewardScorer({"reward": {}})

    scores = scorer.score_rollouts([rollout("ja", ["あ い う え お か", "あいうえおき"])])

    assert scores == pytest.approx([2 / 3 - 0.65])


def test_ngram_repetition_en_word_3gram() -> None:
    scorer = NGramRepetitionRewardScorer({"reward": {}})

    scores = scorer.score_rollouts([
        rollout("en", ["a b c d e", "a b c d x"]),
    ])

    assert scores == pytest.approx([2 / 3 - 0.65])


def test_ngram_repetition_de_word_3gram_averages_adjacent_penalties() -> None:
    scorer = NGramRepetitionRewardScorer({"reward": {}})

    scores = scorer.score_rollouts([
        rollout("de", ["a b c d e", "a b c d x", "q r s t u"]),
    ])

    assert scores == pytest.approx([(2 / 3 - 0.65 + 0.0) / 2])


def test_ngram_repetition_returns_zero_for_short_or_insufficient_chunks() -> None:
    scorer = NGramRepetitionRewardScorer({"reward": {}})

    scores = scorer.score_rollouts([
        rollout("en", ["a b c d"]),
        rollout("en", ["a b", "a b"]),
        rollout("zh", ["一二三", "一二三"]),
    ])

    assert scores == [0.0, 0.0, 0.0]


def test_ngram_repetition_rejects_unknown_target_language() -> None:
    scorer = NGramRepetitionRewardScorer({"reward": {}})

    with pytest.raises(ValueError, match="Unsupported target language"):
        scorer.score_rollouts([rollout("fr", ["a b c d", "a b c d"])])


def test_composite_reward_applies_repetition_weight_and_records_components() -> None:
    item = rollout("en", ["a b c d e", "a b c d x"])
    scorer = CompositeRewardScorer(
        {
            "reward": {
                "comet_weight": 1.0,
                "monotonicity_coef": 0.2,
                "monotonicity_threshold": 0.9,
                "repetition_coef": 0.05,
                "eos_bonus_coef": 0.05,
            }
        },
        comet_scorer=DummyCometScorer(1.0),
        monotonicity_scorer=DummyComponentScorer("monotonicity", 1.0),
        repetition_scorer=DummyComponentScorer("repetition", 0.25),
        eos_scorer=DummyComponentScorer("eos_bonus", 0.0),
    )

    scores = scorer.score_rollouts([item])

    assert scores == pytest.approx([1.0 - 0.05 * 0.25])
    assert item.reward_components["repetition"] == pytest.approx(0.25)
    assert item.reward_components["total"] == pytest.approx(scores[0])
