function negative_log_probability(probability)
    return -log(probability)
end

function average_negative_log_likelihood(probabilities)
    total = 0.0

    for probability in probabilities
        result = negative_log_probability(probability)
        total += result
    end
    return total / length(probabilities)
end

function collect_transition_probabilities(text, probabilities)
    collected = Float64[]

    for (first, second) in zip(text, Iterators.drop(text, 1))
        transition = get(probabilities, first, Dict{Char, Float64}())
        probability = get(transition, second, 0)
        push!(collected, probability)
    end
    return collected
end

function evaluate_text(text, probabilities)
    chances = collect_transition_probabilities(text, probabilities)
    return average_negative_log_likelihood(chances)
end