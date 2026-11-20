def build_vocabulary(text: str) -> dict[str, int]:
    vocabulary = {}
    letters = sorted(set(text))

    for index, letter in enumerate(letters):
        vocabulary[letter] = index

    return vocabulary

def encode(text: str, vocabulary: dict[str, int]) -> list[int]:
    tokens = []

    for char in text:
        value = vocabulary[char]

        tokens.append(value)

    return tokens

def decode(tokens: list[int], vocabulary: dict[str, int]) -> str:
    reversed_vocabulary =  {}

    for char, index in vocabulary.items():
        reversed_vocabulary[index] = char

    text = []
    for token in tokens:
        text.append(reversed_vocabulary[token])

    return "".join(text)