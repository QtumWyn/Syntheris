function build_bigram_counts(text)
    counts = Dict{Char, Dict{Char, Int}}()

    for (first, second) in zip(text, Iterators.drop(text, 1))
        transitions = get!(() -> Dict{Char, Int}(), counts, first)

        existing = get(transitions, second, 0)
        transitions[second] = existing + 1
    end

    return counts
end

function calculate_probabilities(counts)
    probabilities = Dict{Char, Dict{Char, Float64}}()

    for (letter, items) in counts
        total = sum(values(items))
        chances = Dict{Char, Float64}()

        for (char, value) in items
            probability = value / total
            chances[char] = probability
        end

        probabilities[letter] = chances
    end
    return probabilities
end

function sample_next_char(transitions)
    cumulative = 0.0
    draw = rand()

    for (char, probability) in transitions
        cumulative += probability
        if draw < cumulative
            return char
        end
    end
end

function generate_text(probabilities, start, length)
    generated = string(start)
    current = start

    for _ in 1:length
        if !haskey(probabilities, current) || isempty(probabilities[current])
            break
        end
        transition = probabilities[current]
        next = sample_next_char(transition)

        generated *= next
        current = next
    end
    return generated
end

function calculate_smoothed_probabilities(counts, vocabulary)
    probabilities = Dict{Char, Dict{Char, Float64}}()
    len = length(vocabulary)

    for letter in keys(vocabulary)
        items = get(counts, letter, Dict{Char, Int}())

        total = sum(values(items))
        denominator = total + len

        chances = Dict{Char, Float64}()
        for char in keys(vocabulary)
            observed = get(items, char, 0)
            probability = (observed + 1) / denominator
            chances[char] = probability
        end
        probabilities[letter] = chances
    end
    return probabilities
end