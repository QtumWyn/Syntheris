using Random

function sample_next_token(
    probabilities::AbstractVector{<:AbstractFloat},
    rng::AbstractRNG
)::Int
    rand_num = rand(rng)
    prob_total = 0.0

    for (index, probability) in enumerate(probabilities)
        prob_total += probability
        if rand_num < prob_total
            return index - 1
        end
    end
    return length(probabilities) - 1
end