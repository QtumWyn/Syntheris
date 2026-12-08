function _validate_rnn_embedding_inputs(
    embeddings::AbstractMatrix{T},
    tokens::AbstractVector{I}
)::Nothing where {T<:AbstractFloat, I<:Integer}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported embedding precision"))
    Base.require_one_based_indexing(embeddings, tokens)
    D, V = size(embeddings)
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    V > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    kernel_all_finite(embeddings) || throw(ArgumentError("Embeddings must be finite"))

    for token in tokens
        0 <= token < V || throw(ArgumentError("Token ID outside vocabulary"))
    end
    return nothing
end

function rnn_sequence_embeddings(
    embeddings::AbstractMatrix{T},
    tokens::AbstractVector{I}
)::Matrix{T} where {T<:AbstractFloat, I<:Integer}
    _validate_rnn_embedding_inputs(embeddings, tokens)

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # X[:, i] = E[:, tᵢ + 1]
    # =============================================

    # Convert the zero-based token IDs into one-based Julia column indices.
    # Convert to Int before adding one.
    indices = Int.(tokens) .+ 1

    # Gather the corresponding embedding columns and return the resulting matrix.
    return embeddings[:, indices]
end

function rnn_sequence_embeddings!(
    destination::StridedMatrix{T},
    embeddings::AbstractMatrix{T},
    tokens::AbstractVector{I}
)::Nothing where {T<:AbstractFloat, I<:Integer}
    Base.require_one_based_indexing(destination)
    D, V = size(embeddings)
    L = length(tokens)
    size(destination) == (D, L) || throw(DimensionMismatch("Invalid embedding destination dimensions"))
    _validate_rnn_embedding_inputs(embeddings, tokens)
    kernel_require_no_alias(destination, embeddings)
    kernel_require_no_alias(destination, tokens)

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # ∀ i ∈ [1, L]
    #     ∀ d ∈ [1, D]
    #         X[d, i] ← E[d, tᵢ + 1]
    # =============================================

    @inbounds for timestep in 1:L
        # Calculate the source embedding column for the current token.
        source = Int(tokens[timestep]) + 1

        for dimension in 1:D
            # Copy the corresponding embedding element into destination.
            destination[dimension, timestep] = embeddings[dimension, source]
        end
    end
    return nothing
end