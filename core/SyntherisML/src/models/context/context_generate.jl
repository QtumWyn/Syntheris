using Random

function context_generate(
    embeddings::AbstractMatrix{T},
    hidden_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T},
    prompt::AbstractVector{I};
    new_tokens::Integer=100,
    temperature::Real=1.0,
    rng::AbstractRNG=Random.default_rng()
)::Vector{I} where {
    T<:AbstractFloat,
    I<:Integer
}
    V, D = size(embeddings)
    F, U = size(hidden_weights)
    τ = T(temperature)
    V > 0 && D > 0 && F > 0 && U > 0 || throw(ArgumentError("Model dimensions must be positive"))
    U % D == 0 || throw(DimensionMismatch("Hidden input width must be divisible by embedding dimension"))
    C = U ÷ D
    length(prompt) >= C || throw(ArgumentError("Prompt must contain at least $C tokens"))
    new_tokens >= 0 || throw(ArgumentError("New token count must be nonnegative"))
    isfinite(τ) && τ > zero(T) || throw(ArgumentError("Temperature must be positive and finite"))
    length(hidden_bias) == F || throw(DimensionMismatch("Incorrect hidden bias dimensions"))
    size(output_weights) == (V, F) || throw(DimensionMismatch("Incorrect output weight dimensions"))
    length(output_bias) == V || throw(DimensionMismatch("Incorrect output bias dimensions"))
    all(t -> 0 <= t < V, prompt) || throw(ArgumentError("Prompt contains invalid token IDs"))
    V - 1 <= typemax(I) || throw(ArgumentError("Token type cannot represent the vocabulary"))

    generated = Vector{I}(undef, length(prompt) + new_tokens)
    generated[1:length(prompt)] .= prompt

    for position in (length(prompt) + 1):length(generated)
        recent_tokens = @view generated[(position - C):(position - 1)]
        X = reshape(recent_tokens, C, 1)
        H = gather_context_embeddings(embeddings, X)
        Q = context_hidden_activations(H, hidden_weights, hidden_bias)
        Z = context_output_logits(Q, output_weights, output_bias)
        logits = vec(Z)

        all(isfinite, logits) || throw(ArgumentError("Model produced nonfinite logits"))

        scaled_logits = (logits .- maximum(logits)) ./ τ
        probabilities = softmax(scaled_logits)

        generated[position] = sample_next_token(probabilities, rng)
    end
    return generated
end
