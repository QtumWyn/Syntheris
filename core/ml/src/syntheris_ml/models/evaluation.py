import math

def negative_log_probability(probability: float) -> float:
    if probability == 0:
        return math.inf
    return -math.log(probability)

def average_negative_log_likelihood(probabilities: list[float]) -> float:
    total = 0
    for probability in probabilities:
        result = negative_log_probability(probability)
        total += result

    return total / len(probabilities)

def collect_transition_probabilities(
        text: str,
        probabilities: dict[str, dict[str, float]]
) -> list[float]:
    collected = []

    for first, second in zip(text, text[1:]):
        probability = probabilities.get(first, {}).get(second, 0)

        collected.append(probability)

    return collected

def evaluate_text(
        text: str,
        probabilities: dict[str, dict[str, float]]
) -> float:
    chances = collect_transition_probabilities(text, probabilities)
    return average_negative_log_likelihood(chances)