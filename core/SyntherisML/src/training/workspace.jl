struct TrainingWorkspace{T<:AbstractFloat}
    batch_embeddings::Matrix{T}
    logits::Matrix{T}
    logit_grads::Matrix{T}

    weight_grads::Matrix{T}
    bias_grads::Vector{T}

    embedding_columns::Matrix{T}
    embedding_grads::Matrix{T}
end


function TrainingWorkspace(
    embeddings::AbstractMatrix{T},
    weights::AbstractMatrix{T},
    bias::AbstractVector{T},
    batch_capacity::Integer
)::TrainingWorkspace{T} where {T<:AbstractFloat}
    batch_capacity > 0 || throw(ArgumentError("Batch capacity must be positive"))
    size(weights) == size(embeddings) || throw(DimensionMismatch("Weights and embeddings must have matching shapes"))
    length(bias) == size(weights, 1) || throw(DimensionMismatch("Bias length must match vocabulary size"))

    vocab_size, embedding_dim = size(embeddings)

    # Allocate batch_embeddings (D × B)
    batch_embeddings = zeros(T, embedding_dim, batch_capacity)

    # Allocate logits (V × B)
    logits = zeros(T, vocab_size, batch_capacity)

    # Allocate logit_grads (V × B)
    logit_grads = zeros(T, vocab_size, batch_capacity)

    # Allocate weight_grads (V × D)
    weight_grads = zeros(T, vocab_size, embedding_dim)

    # Allocate bias_grads (V)
    bias_grads = zeros(T, vocab_size)

    # Allocate embedding_columns (D × B)
    embedding_columns = zeros(T, embedding_dim, batch_capacity)

    # Allocate embedding_grads (V × D)
    embedding_grads = zeros(T, vocab_size, embedding_dim)
    return TrainingWorkspace{T}(
        batch_embeddings,
        logits,
        logit_grads,
        weight_grads,
        bias_grads,
        embedding_columns,
        embedding_grads
    )
end
