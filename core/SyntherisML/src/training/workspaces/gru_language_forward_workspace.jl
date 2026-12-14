struct GRULanguageForwardWorkspace{T<:AbstractFloat}
    vocabulary_size::Int
    embedding_dim::Int
    hidden_dim::Int
    sequence_length::Int

    inputs::Matrix{T}
    sequence_workspace::GRUSequenceWorkspace{T}
    logits::Matrix{T}
end

function GRULanguageForwardWorkspace(
    ::Type{T},
    V::Int,
    D::Int,
    H::Int,
    L::Int
)::GRULanguageForwardWorkspace{T} where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported model precision"))
    V > 0 || throw(ArgumentError("Vocabulary must be positive"))
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    L > 0 || throw(ArgumentError("Sequence length must be positive"))

    # =========================================
    # Allocate the embedding destination.
    # Dimensions: D × L
    # =========================================
    inputs = Matrix{T}(undef, D, L)

    # =========================================
    # Construct the nested sequence
    # workspace using our existing constructor.
    # =========================================
    sequence_workspace = GRUSequenceWorkspace(T, D, H, L)

    # =========================================
    # Allocate the logit destination.
    # Dimensions: V × L
    # =========================================
    logits = Matrix{T}(undef, V, L)

    return GRULanguageForwardWorkspace{T}(
        V,
        D,
        H,
        L,
        inputs,
        sequence_workspace,
        logits
    )
end

@inline function workspace_buffer_bytes(
    workspace::GRULanguageForwardWorkspace{T}
)::Int where {T<:AbstractFloat}
    V = workspace.vocabulary_size
    D = workspace.embedding_dim
    L = workspace.sequence_length
    buffer_bytes = (D * L + V * L) * sizeof(T)
    sequence_bytes = workspace_buffer_bytes(workspace.sequence_workspace)
    return buffer_bytes + sequence_bytes
end