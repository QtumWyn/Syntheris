import random

def build_bigram_counts(text: str) -> dict[str, dict[str, int]]:
    counts = {}

    for first, second in zip(text, text[1:]):
        if first not in counts:
            counts[first] = {}

        if second not in counts[first]:
            counts[first][second] = 0

        counts[first][second] += 1

    return counts

def calculate_probabilities(counts: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    probabilities = {}

    for letter, items in counts.items():
        total = sum(items.values())

        chances = {}

        for char, value in items.items():
            probability = value / total
            chances[char] = probability

        probabilities[letter] = chances

    return probabilities

def generate_text(
        probabilities: dict[str, dict[str, float]],
        start: str,
        length: int
) -> str:
    generated = start
    current = start

    for _ in range(length):
        if current not in probabilities or not probabilities[current]:
            break
        transitions = probabilities[current]
        characters = list(transitions.keys())
        weights = list(transitions.values())

        next_char = random.choices(
            characters,
            weights,
            k=1
        )[0]

        generated += next_char
        current = next_char

    return generated