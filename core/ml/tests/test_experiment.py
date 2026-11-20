import pytest
import math

from syntheris_ml.training.experiment import (
    compare_train_validation,
)


def test_perfectly_predictable_text():
    train_loss, val_loss = compare_train_validation(
        "ababababab",
        0.8
    )

    assert train_loss == pytest.approx(0.0)
    assert val_loss == pytest.approx(0.0)

def test_unseen_validation_transitions():
    train_loss, val_loss = compare_train_validation(
        "abababcd",
        0.75
    )

    assert train_loss == pytest.approx(0.0)
    assert math.isinf(val_loss)
    assert val_loss > 0

def test_finite_train_validation_losses():
    train_loss, val_loss = compare_train_validation(
        "abacabac",
        0.5
    )

    assert train_loss == pytest.approx(0.4620981204)
    assert val_loss == pytest.approx(0.4620981204)