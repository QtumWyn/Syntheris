function context_embedding_gradients(
    context_grads::AbstractMatrix{T},
    contexts::AbstractMatrix{I},
    vocab_size::Integer
)::Matrix{T} where {T<:AbstractFloat,I<:Integer}
    U, B = size(context_grads)
    C, context_batch = size(contexts)
    vocab_size > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    U > 0 || throw(ArgumentError("Input feature count must be positive"))
    C > 0 || throw(ArgumentError("Context length must be positive"))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    context_batch == B || throw(DimensionMismatch("Expected $B context columns, received $context_batch"))
    U % C == 0 || throw(DimensionMismatch("Feature count $U must be divisible by context length $C"))
    all(t -> 0 <= t < vocab_size, contexts) || throw(ArgumentError("Token IDs must be within 0:$(vocab_size - 1)"))
    D = U ÷ C

    embedding_grads = zeros(T, vocab_size, D)

    for b in 1:B
        for p in 1:C
            token_id = contexts[p, b]
            feature_offset = (p - 1) * D
            for d in 1:D
                embedding_grads[token_id + 1, d] += context_grads[feature_offset + d, b]
            end
        end
    end
    return embedding_grads
end

function context_embedding_gradients!(
    destination::AbstractMatrix{T},
    context_grads::AbstractMatrix{T},
    contexts::AbstractMatrix{I}
)::Nothing where {
    T<:AbstractFloat,
    I<:Integer
}
    V, D = size(destination)
    C, B = size(contexts)
    V > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    C > 0 || throw(ArgumentError("Context length must be positive"))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    U = Base.Checked.checked_mul(C, D)
    size(context_grads) == (U, B) || throw(DimensionMismatch("Invalid context gradient dimensions"))
    Base.require_one_based_indexing(destination, context_grads, contexts)
    all(t -> 0 <= t < V, contexts) || throw(ArgumentError("Invalid context token ID"))
    Base.mightalias(destination, context_grads) && throw(ArgumentError("Destination must not alias context gradients"))
    Base.mightalias(destination, contexts) && throw(ArgumentError("Destination must not alias contexts"))


    # Reset the embedding gradient destination to zero.
    fill!(destination, zero(T))

    # Iterate over batch examples, context positions, and embedding features.
    for b in 1:B
        for c in 1:C
            token_row = Int(contexts[c, b]) + 1
            offset = (c - 1) * D

            for d in 1:D
                # Read the corresponding context gradient.
                # Accumulate it into the embedding gradient.
                destination[token_row, d] += context_grads[offset + d, b]
            end
        end
    end
    return nothing
end