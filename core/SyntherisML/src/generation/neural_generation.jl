function generate_neural_tokens(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    start_token_id::Integer,
    num_new_tokens::Integer,
    rng::AbstractRNG
)::Vector{Int}
    num_new_tokens >= 0 || throw(ArgumentError("Number of new tokens must be positive"))

    generated = Int[start_token_id]
    current_token = start_token_id

    for _ in 1:num_new_tokens
        probabilities = predict_next_probabilities(embeddings, weights, bias, current_token)
        next = sample_next_token(probabilities, rng)

        push!(generated, next)
        current_token = next
    end
    return generated
end