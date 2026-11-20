from syntheris_ml.tokenizers.character import (
    build_vocabulary,
    encode,
    decode,
)

def test_build_vocabulary():
    result = build_vocabulary("banana")

    assert result == {
        "a": 0,
        "b": 1,
        "n": 2
    }

def test_encode():
    vocabulary = build_vocabulary("banana")

    result = encode("banana", vocabulary)

    assert result == [1, 0, 2, 0, 2, 0]


def test_encode_empty_string():
    vocabulary = build_vocabulary("hello")

    assert encode("", vocabulary) == []

def test_round_trip():
    text = "Syntheris is alive! 🦇"

    vocabulary = build_vocabulary(text)
    tokens = encode(text, vocabulary)

    assert decode(tokens, vocabulary) == text