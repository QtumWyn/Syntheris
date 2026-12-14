struct GRULanguageBackwardWorkspace{
    T<:AbstractFloat,
    B<:GRUSequenceBackwardWorkspace{T}
}
    vocabulary_size::Int
    embedding_dim::Int
    hidden_dim::Int
    sequence_length::Int

    logit_grads::Matrix{T}
    hidden_gradients::Matrix{T}

    embedding_grads::Matrix{T}
    output_weight_grads::Matrix{T}
    output_bias_grads::Vector{T}

    sequence_workspace::B
end

function GRULanguageBackwardWorkspace(
    ::Type{T},
    V::Int,
    D::Int,
    H::Int,
    L::Int
) where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported model precision"))
    V > 0 || throw(ArgumentError("Vocabulary must be positive"))
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    L > 0 || throw(ArgumentError("Sequence length must be positive"))

    # =========================================
    # Allocate the logit gradients.
    # Dimensions: V × L
    # =========================================
    logit_grads = Matrix{T}(undef, V, L)

    # =========================================
    # Allocate the direct hidden gradients, including the initial column.
    # Dimensions: H × (L + 1)
    # =========================================
    hidden_gradients = Matrix{T}(undef, H, (L + 1))

    # =========================================
    # Allocate embedding gradients.
    # Dimensions: D × V
    # =========================================
    embedding_grads = Matrix{T}(undef, D, V)

    # =========================================
    # Allocate output parameter gradients.
    # Weights: V × H
    # Bias:    V
    # =========================================
    output_weight_grads = Matrix{T}(undef, V, H)
    output_bias_grads = Vector{T}(undef, V)

    # =========================================
    # Construct the nested GRU sequence backward workspace.
    # =========================================
    sequence_workspace = GRUSequenceBackwardWorkspace(T, D, H, L)

    return GRULanguageBackwardWorkspace{
        T, typeof(sequence_workspace)
    }(
        V,
        D,
        H,
        L,
        logit_grads,
        hidden_gradients,
        embedding_grads,
        output_weight_grads,
        output_bias_grads,
        sequence_workspace
    )
end

@inline function workspace_buffer_bytes(
    workspace::GRULanguageBackwardWorkspace{T}
)::Int where {T<:AbstractFloat}

    V = workspace.vocabulary_size
    D = workspace.embedding_dim
    H = workspace.hidden_dim
    L = workspace.sequence_length

    buffer_bytes = (
    (V * L) +
    (H * (L + 1)) +
    (D * V) +
    (V * H) +
    V
    ) * sizeof(T)

    sequence_bytes = workspace_buffer_bytes(workspace.sequence_workspace)
    return buffer_bytes + sequence_bytes
end