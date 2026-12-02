"""Tests for the probability averaging in src/experiment_ensemble.py."""

import numpy as np

from src.experiment_ensemble import average


def test_average_is_equal_weight_and_normalised():
    probas = {"a": np.array([[0.6, 0.2, 0.2]]), "b": np.array([[0.2, 0.3, 0.5]]), "c": np.array([[1.0, 0.0, 0.0]])}
    out = average(probas, ["a", "b"])
    np.testing.assert_allclose(out, [[0.4, 0.25, 0.35]])
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
