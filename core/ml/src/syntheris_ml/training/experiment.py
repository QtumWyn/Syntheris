from syntheris_ml.models.bigram import build_bigram_counts, calculate_probabilities
from syntheris_ml.models.evaluation import evaluate_text
from syntheris_ml.data.splitting import split_text

def compare_train_validation(
        text: str,
        train_fraction: float
) -> tuple[float, float]:
    training, validation = split_text(text, train_fraction)
    bigrams = build_bigram_counts(training)
    probabilities = calculate_probabilities(bigrams)

    training_loss = evaluate_text(training, probabilities)
    validation_loss = evaluate_text(validation, probabilities)

    return training_loss, validation_loss