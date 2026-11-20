from syntheris_ml.data.splitting import split_text


def test_eighty_twenty_split():
    result = split_text("abcdefghij", 0.8)

    assert result == ("abcdefgh", "ij")


def test_fifty_fifty_split():
    result = split_text("abcdefgh", 0.5)

    assert result == ("abcd", "efgh")


def test_empty_text():
    assert split_text("", 0.8) == ("", "")


def test_preserves_original_text():
    original = "Syntheris is learning!"

    training, validation = split_text(original, 0.7)

    assert training + validation == original


def test_returns_tuple():
    result = split_text("abcdef", 0.5)

    assert isinstance(result, tuple)