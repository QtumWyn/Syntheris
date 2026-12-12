struct GRUCellBackwardWorkspace{T<:AbstractFloat,P<:NamedTuple}
    input_dim::Int
    hidden_dim::Int

    reset_delta::Vector{T}
    update_delta::Vector{T}
    candidate_delta::Vector{T}

    reset_hidden::Vector{T}
    reset_hidden_grads::Vector{T}

    input_grads::Vector{T}
    previous_hidden_grads::Vector{T}

    parameter_grads::P
end


function GRUCellBackwardWorkspace(::Type{T}, D::Int, H::Int) where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported GRU precision"))
    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))

    # Allocate all seven independent numerical vectors.
    # input_grads has length D. All remaining vectors have length H.
    input_grads = Vector{T}(undef, D)
    previous_hidden_grads = Vector{T}(undef, H)
    reset_delta = Vector{T}(undef, H)
    update_delta = Vector{T}(undef, H)
    candidate_delta = Vector{T}(undef, H)
    reset_hidden = Vector{T}(undef, H)
    reset_hidden_grads = Vector{T}(undef, H)

    # Construct parameter_grads, containing nine independently allocated, uninitialized arrays.
    parameter_grads = (;
        reset_input_weights = Matrix{T}(undef, H, D),
        reset_recurrent_weights = Matrix{T}(undef, H, H),
        reset_bias = Vector{T}(undef, H),

        update_input_weights = Matrix{T}(undef, H, D),
        update_recurrent_weights = Matrix{T}(undef, H, H),
        update_bias = Vector{T}(undef, H),

        candidate_input_weights = Matrix{T}(undef, H, D),
        candidate_recurrent_weights = Matrix{T}(undef, H, H),
        candidate_bias = Vector{T}(undef, H)
    )

    return GRUCellBackwardWorkspace{T,typeof(parameter_grads)}(
        D,
        H,
        reset_delta,
        update_delta,
        candidate_delta,
        reset_hidden,
        reset_hidden_grads,
        input_grads,
        previous_hidden_grads,
        parameter_grads
    )
end


@inline function workspace_buffer_bytes(
    workspace::GRUCellBackwardWorkspace{T}
)::Int where {T<:AbstractFloat}
    # Count every numerical vector and all nine parameter gradient arrays.
    D = workspace.input_dim
    H = workspace.hidden_dim
    bytes = (D + (6 * H) + (3 * H) * (D + H + 1)) * sizeof(T)
    return bytes
end
