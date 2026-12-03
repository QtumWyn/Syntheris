function forward_context_logits(
    embeddings::AbstractMatrix{T},
    weights::AbstractMatrix{T},
    bias::AbstractVector{T},
    contexts::AbstractMatrix{I}
)::Matrix{T} where {T<:AbstractFloat,I<:Integer}
    # Extract dimensions.
    V, D = size(embeddings)
    C, B = size(contexts)

    V > 0 || throw(ArgumentError("Vocabulary cannot be empty"))
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    C > 0 || throw(ArgumentError(
        "Context length must be positive"
    ))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    expected_size = (V, C * D)
    size(weights) == expected_size || throw(DimensionMismatch(
        "Expected weights of size $expected_size, received $(size(weights))"
    ))
    length(bias) == V || throw(DimensionMismatch("Expected $V bias values"))
    all((0 .<= contexts) .& (contexts .< V)) || throw(ArgumentError(
        "Context token IDs must be in [0, $(V-1)]"
    ))

    H = gather_context_embeddings(embeddings, contexts)
    Z = (weights * H) .+ bias
    return Z
end
