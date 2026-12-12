struct GRUPackedCellWorkspace{T<:AbstractFloat}
    input_dim::Int
    hidden_dim::Int

    input_projection::Vector{T}
    recurrent_projection::Vector{T}

    reset_hidden::Vector{T}
    hidden::Vector{T}
end


function GRUPackedCellWorkspace(::Type{T}, D::Int, H::Int)::GRUPackedCellWorkspace{T} where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported GRU precision"))
    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))

    # input_projection     → 3H
    # recurrent_projection → 2H
    # reset_hidden         → H
    # hidden               → H
    input_projection = Vector{T}(undef, (3 * H))
    recurrent_projection = Vector{T}(undef, (2 * H))
    reset_hidden = Vector{T}(undef, H)
    hidden = Vector{T}(undef, H)
    return GRUPackedCellWorkspace{T}(
        D,
        H,
        input_projection,
        recurrent_projection,
        reset_hidden,
        hidden
    )
end

@inline function workspace_buffer_bytes(workspace::GRUPackedCellWorkspace{T})::Int where {T<:AbstractFloat}
    # Calculate the total numerical buffer size.
    buffers = (
        workspace.input_projection,
        workspace.recurrent_projection,
        workspace.reset_hidden,
        workspace.hidden
    )
    return sum(length, buffers) * sizeof(T)
end
