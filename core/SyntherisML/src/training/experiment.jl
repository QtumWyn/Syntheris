function compare_train_validation(text, train_fraction)
    training, validation = split_text(text, train_fraction)
    bigrams = build_bigram_counts(training)
    probabilities = calculate_probabilities(bigrams)

    training_loss = evaluate_text(training, probabilities)
    validation_loss = evaluate_text(validation, probabilities)
    return (training_loss, validation_loss)
end