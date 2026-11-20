def split_text(
        text: str,
        train_fraction: float
) -> tuple[str, str]:
    training_length = int(len(text) * train_fraction)

    training = text[:training_length]
    validation = text[training_length:]

    return training, validation