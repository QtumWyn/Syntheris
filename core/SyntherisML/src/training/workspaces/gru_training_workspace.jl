struct GRUTrainingWorkspace{
    T<:AbstractFloat,
    B<:GRULanguageBackwardWorkspace{T}
}
    vocabulary_size::Int
    embedding_dim::Int
    hidden_dim::Int
    sequence_length::Int

    forward_workspace::GRULanguageForwardWorkspace{T}
    backward_workspace::B
end

function GRUTrainingWorkspace(
    ::Type{T},
    V::Int,
    D::Int,
    H::Int,
    L::Int
) where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported training precision"))
    V > 0 || throw(ArgumentError("Vocabulary must be positive"))
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    L > 0 || throw(ArgumentError("Sequence length must be positive"))

    # =============================================
    # Construct the language forward workspace.
    # =============================================
    forward_workspace = GRULanguageForwardWorkspace(T, V, D, H, L)

    # =============================================
    # Construct the language backward workspace.
    # =============================================
    backward_workspace = GRULanguageBackwardWorkspace(T, V, D, H, L)

    return GRUTrainingWorkspace{
        T, typeof(backward_workspace)
    }(
        V,
        D,
        H,
        L,
        forward_workspace,
        backward_workspace
    )
end

@inline function workspace_buffer_bytes(workspace::GRUTrainingWorkspace)::Int
    return workspace_buffer_bytes(workspace.forward_workspace) +
        workspace_buffer_bytes(workspace.backward_workspace)
end