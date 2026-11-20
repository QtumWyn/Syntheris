from syntheris_ml.models.bigram import build_bigram_counts, calculate_probabilities, generate_text

def test_calculate_probabilities():
    counts = {
        "a": {"b": 3, "c": 1},
        "b": {"a": 2}
    }

    result = calculate_probabilities(counts)

    assert result == {
        "a": {"b": 0.75, "c": 0.25},
        "b": {"a": 1.0}
    }


def test_empty_probabilities():
    assert calculate_probabilities({}) == {}
    assert calculate_probabilities({"a": {}}) == {"a": {}}


def test_probabilities_sum_to_one():
    counts = {
        "a": {"b": 7, "c": 2, "d": 1}
    }

    result = calculate_probabilities(counts)

    assert abs(sum(result["a"].values()) - 1.0) < 1e-9


def test_does_not_modify_counts():
    counts = {"a": {"b": 3, "c": 1}}

    calculate_probabilities(counts)

    assert counts == {"a": {"b": 3, "c": 1}}

def test_repeated_bigrams():
    result = build_bigram_counts("ababa")

    assert result == {
        "a": {"b": 2},
        "b": {"a": 2}
    }


def test_same_character():
    result = build_bigram_counts("aaaa")

    assert result == {
        "a": {"a": 3}
    }


def test_single_character():
    assert build_bigram_counts("a") == {}


def test_empty_string():
    assert build_bigram_counts("") == {}


def test_generate_text():
    probabilities = {
        "a": {"b": 1.0},
        "b": {"a": 1.0}
    }

    assert generate_text(probabilities, "a", 5) == "ababab"


def test_generate_zero_characters():
    probabilities = {"a": {"b": 1.0}}

    assert generate_text(probabilities, "a", 0) == "a"


def test_generate_stops_at_missing_transition():
    probabilities = {
        "a": {"b": 1.0},
        "b": {"c": 1.0}
    }

    assert generate_text(probabilities, "a", 10) == "abc"


def test_generate_stops_at_empty_transition():
    probabilities = {"a": {}}

    assert generate_text(probabilities, "a", 5) == "a"