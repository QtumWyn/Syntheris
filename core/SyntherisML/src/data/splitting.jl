function split_text(text, train_fraction)
    characters = collect(text)
    training_length = floor(Int, length(characters) * train_fraction)

    training = characters[1:training_length]
    validation = characters[training_length + 1: end]

    train_set = join(training)
    validate_set = join(validation)

    return (train_set, validate_set)
end