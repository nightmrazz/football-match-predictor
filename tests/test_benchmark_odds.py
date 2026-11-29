"""Tests for the odds-to-probability conversion in src/benchmark_odds.py."""

import numpy as np
import pytest

from src.benchmark_odds import implied_probabilities


def test_fair_odds_have_no_margin():
    probs, margin = implied_probabilities(np.array([[2.0, 4.0, 4.0]]))
    np.testing.assert_allclose(probs, [[0.5, 0.25, 0.25]])
    assert margin[0] == pytest.approx(0.0)


def test_margin_is_removed_proportionally():
    odds = np.array([[1.90, 3.40, 4.20], [1.25, 6.0, 11.0]])
    probs, margin = implied_probabilities(odds)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert (margin > 0).all()  # real bookmaker odds always carry a margin
    raw = 1 / odds
    np.testing.assert_allclose(probs / probs[:, [0]], raw / raw[:, [0]])  # ratios between outcomes kept
