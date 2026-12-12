struct GRUSequenceWorkspace{T<:AbstractFloat}
    input_dim::Int
    hidden_dim::Int
    sequence_length::Int

    reset_gate_history::Matrix{T}
    update_gate_history::Matrix{T}
    candidate_hidden_history::Matrix{T}
    hidden_state_history::Matrix{T}

    cell_workspace::GRUCellWorkspace{T}
end

function GRUSequenceWorkspace(
    ::Type{T},
    D::Int,
    H::Int,
    L::Int
)::GRUSequenceWorkspace{T} where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported GRU precision"))
    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    L > 0 || throw(ArgumentError("Sequence length must be positive"))

    # Allocate the four history matrices.
    reset_gate_history = Matrix{T}(undef, H, L)
    update_gate_history = Matrix{T}(undef, H, L)
    candidate_hidden_history = Matrix{T}(undef, H, L)
    hidden_state_history =Matrix{T}(undef, H, (L + 1))

    # Construct the reusable GRUCellWorkspace.
    cell_workspace = GRUCellWorkspace(T, D, H)
    return GRUSequenceWorkspace{T}(
        D,
        H,
        L,
        reset_gate_history,
        update_gate_history,
        candidate_hidden_history,
        hidden_state_history,
        cell_workspace
    )
end


@inline function workspace_buffer_bytes(workspace::GRUSequenceWorkspace{T})::Int where {T<:AbstractFloat}
    # Calculate the numerical storage occupied by all four history matrices.
    buffers = (
        workspace.reset_gate_history,
        workspace.update_gate_history,
        workspace.candidate_hidden_history,
        workspace.hidden_state_history
    )
    cell_workspace_bytes = workspace_buffer_bytes(workspace.cell_workspace)
    buffer_sum = sum(length, buffers) * sizeof(T)
    return buffer_sum + cell_workspace_bytes
end
