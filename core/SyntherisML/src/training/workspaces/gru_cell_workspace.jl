struct GRUCellWorkspace{T<:AbstractFloat}
    input_dim::Int
    hidden_dim::Int

    reset_gate::Vector{T}
    update_gate::Vector{T}
    reset_hidden::Vector{T}
    candidate_hidden::Vector{T}
    hidden::Vector{T}
end

function GRUCellWorkspace(::Type{T}, D::Int, H::Int)::GRUCellWorkspace{T} where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported GRU precision"))
    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))

    # Allocate five independent, uninitialized vectors of precision T and length H.
    reset_gate = Vector{T}(undef, H)
    update_gate = Vector{T}(undef, H)
    reset_hidden = Vector{T}(undef, H)
    candidate_hidden = Vector{T}(undef, H)
    hidden = Vector{T}(undef, H)

    return GRUCellWorkspace{T}(
        D,
        H,
        reset_gate,
        update_gate,
        reset_hidden,
        candidate_hidden,
        hidden
    )
end

@inline function workspace_buffer_bytes(workspace::GRUCellWorkspace{T})::Int where {T<:AbstractFloat}
    # Return the total raw numerical buffer size in bytes.
    buffers = (
        workspace.reset_gate,
        workspace.update_gate,
        workspace.reset_hidden,
        workspace.candidate_hidden,
        workspace.hidden
    )
    return sum(length, buffers) * sizeof(T)
end