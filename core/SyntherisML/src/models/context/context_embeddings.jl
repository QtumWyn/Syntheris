function gather_context_embeddings(
    embeddings::AbstractMatrix{T},
    contexts::AbstractMatrix{I}
)::Matrix{T} where {T<:AbstractFloat,I<:Integer}
    V, D = size(embeddings)
    C, B = size(contexts)
    H = Matrix{T}(undef, C * D, B)

    for j in 1:B
        for k in 1:C
            token_id = contexts[k, j]
            rows = ((k - 1) * D + 1):(k * D)
            @views H[rows, j] .= embeddings[token_id + 1, :]
        end
    end
    return H
end

function gather_context_embeddings!(
    destination::AbstractMatrix{T},
    embeddings::AbstractMatrix{T},
    contexts::AbstractMatrix{I}
)::Nothing where {
    T<:AbstractFloat,
    I<:Integer
}
    V, D = size(embeddings)
    C, B = size(contexts)
    V > 0 || throw(ArgumentError("Vocabulary must be positive"))
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    C > 0 || throw(ArgumentError("Context length must be positive"))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    U = Base.Checked.checked_mul(C, D)
    size(destination) == (U, B) || throw(DimensionMismatch("Invalid destination dimensions"))
    Base.require_one_based_indexing(destination, embeddings, contexts)
    all(t -> 0 <= t < V, contexts) || throw(ArgumentError("Invalid context token ID"))
    Base.mightalias(destination, embeddings) && throw(ArgumentError("Destination must not alias embeddings"))
    Base.mightalias(destination, contexts) && throw(ArgumentError("Destination must not alias contexts"))

    for b in 1:B
        for c in 1:C
            token = contexts[c, b]
            token_row = token + 1
            offset = (c - 1) * D

            for d in 1:D
                destination[offset + d, b] = embeddings[token_row, d]
            end
        end
    end
    return nothing
end