function _validate_rnn_embedding_backward(
    input_grads::AbstractMatrix{T},
    tokens::AbstractVector{I},
    vocab_size::Int
)::NTuple{3, Int} where {
    T<:AbstractFloat,
    I<:Integer
}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported gradient precision"))
    Base.require_one_based_indexing(input_grads, tokens)
    D, L = size(input_grads)
    V = vocab_size
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    V > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    length(tokens) == L || throw(DimensionMismatch("Invalid token sequence length"))
    kernel_all_finite(input_grads) || throw(ArgumentError("Input gradients must be finite"))
    for token in tokens
        0 <= token < V || throw(ArgumentError("Token ID outside vocabulary"))
    end
    return D, V, L
end

function rnn_embedding_backward(
    input_grads::AbstractMatrix{T},
    tokens::AbstractVector{I},
    vocab_size::Int
)::Matrix{T} where {
    T<:AbstractFloat,
    I<:Integer
}
    D, V, L = _validate_rnn_embedding_backward(input_grads, tokens, vocab_size)
    embedding_grads = zeros(T, D, V)
    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # ∇E[:, qₜ + 1] ← ∇E[:, qₜ + 1] + ∇X[:, t]
    #
    # =============================================

    for timestep in 1:L
        # Calculate the destination embedding column from the current token ID.
        target = Int(tokens[timestep]) + 1
        # Accumulate the entire input gradient column into the corresponding embedding column.
        @views embedding_grads[:, target] .+= input_grads[:, timestep]

    end
    return embedding_grads
end

function rnn_embedding_backward!(
    embedding_grads::StridedMatrix{T},
    input_grads::AbstractMatrix{T},
    tokens::AbstractVector{I}
)::Nothing where {
    T<:AbstractFloat,
    I<:Integer
}
    V = size(embedding_grads, 2)
    D, V, L = _validate_rnn_embedding_backward(input_grads, tokens, V)
    Base.require_one_based_indexing(embedding_grads)
    size(embedding_grads) == (D, V) || throw(DimensionMismatch("Invalid embedding gradient dimensions"))
    kernel_require_no_alias(embedding_grads, input_grads)
    kernel_require_no_alias(embedding_grads, tokens)

    # Reset all gradients before accumulating.
    fill!(embedding_grads, zero(T))

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # ∀ t ∈ [1, L]
    #     ∀ d ∈ [1, D]
    #         ∇E[d, qₜ + 1] += ∇X[d, t]
    #
    # =============================================

    @inbounds for timestep in 1:L
        # Calculate the destination embedding column.
        target = Int(tokens[timestep]) + 1

        for dimension in 1:D
            # Accumulate the input gradient into the correct embedding gradient element.
            embedding_grads[dimension, target] += input_grads[dimension, timestep]
        end
    end
    return nothing
end