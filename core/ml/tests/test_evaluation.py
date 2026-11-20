import pytest
import math
from syntheris_ml.models.evaluation import (
    negative_log_probability, average_negative_log_likelihood, collect_transition_probabilities,
    evaluate_text
)


def test_perfect_prediction():
    assert negative_log_probability(1.0) == 0.0


def test_half_probability():
    assert negative_log_probability(0.5) == pytest.approx(0.693147)


def test_low_probability():
    assert negative_log_probability(0.1) == pytest.approx(2.302585)


def test_high_probability():
    assert negative_log_probability(0.9) == pytest.approx(0.10536051565782628)

def test_average_negative_log_likelihood():
    probabilities = [0.9, 0.5, 0.3]

    result = average_negative_log_likelihood(probabilities)

    assert result == pytest.approx(0.6675, abs=1e-4)

def test_average_perfect_predictions():
    probabilities = [1.0, 1.0, 1.0]

    assert average_negative_log_likelihood(probabilities) == 0.0


def test_average_single_prediction():
    probabilities = [0.5]

    assert average_negative_log_likelihood(
        probabilities
    ) == pytest.approx(0.693147, abs=1e-6)

def test_collect_transition_probabilities():
    probabilities = {
        "a": {"b": 0.75, "c": 0.25},
        "b": {"a": 1.0}
    }

    result = collect_transition_probabilities(
        "aba",
        probabilities
    )

    assert result == [0.75, 1.0]

def test_evaluate_text():
    probabilities = {
        "a": {"b": 0.75},
        "b": {"a": 1.0}
    }

    result = evaluate_text("aba", probabilities)

    assert result == pytest.approx(0.1438410362)

def test_zero_probability():
    result = negative_log_probability(0.0)

    assert math.isinf(result)
    assert result > 0

def test_unknown_transition():
    probabilities = {
        "a": {"b": 0.75}
    }

    result = collect_transition_probabilities(
        "ac",
        probabilities
    )

    assert result == [0.0]


def test_unknown_starting_character():
    probabilities = {
        "a": {"b": 1.0}
    }

    result = collect_transition_probabilities(
        "xy",
        probabilities
    )

    assert result == [0.0]