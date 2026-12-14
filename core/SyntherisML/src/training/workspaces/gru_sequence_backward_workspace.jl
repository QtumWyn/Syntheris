struct GRUSequenceBackwardWorkspace{T<:AbstractFloat, P<:NamedTuple}
    input_dim::Int
    hidden_dim::Int
    sequence_length::Int

    reset_delta_history::Matrix{T}
    update_delta_history::Matrix{T}
    candidate_delta_history::Matrix{T}
    reset_hidden_history::Matrix{T}

    input_grads::Matrix{T}
    initial_hidden_grads::Vector{T}

    total_hidden_gradient::Vector{T}
    reset_hidden_grads::Vector{T}

    parameter_grads::P
end

function GRUSequenceBackwardWorkspace(
    ::Type{T},
    D::Int,
    H::Int,
    L::Int
) where {T<:AbstractFloat}
    T in (Float32, Float64) ||
    throw(ArgumentError("Unsupported GRU precision"))

    D > 0 || throw(ArgumentError("Invalid input dimension"))
    H > 0 || throw(ArgumentError("Invalid hidden dimension"))
    L > 0 || throw(ArgumentError("Invalid sequence length"))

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

    return GRUSequenceBackwardWorkspace{T,typeof(parameter_grads)}(
        D, H, L,
        Matrix{T}(undef, H, L),
        Matrix{T}(undef, H, L),
        Matrix{T}(undef, H, L),
        Matrix{T}(undef, H, L),
        Matrix{T}(undef, D, L),
        Vector{T}(undef, H),
        Vector{T}(undef, H),
        Vector{T}(undef, H),
        parameter_grads
    )
end


@inline function workspace_buffer_bytes(
    workspace::GRUSequenceBackwardWorkspace{T}
)::Int where {T<:AbstractFloat}
    D = workspace.input_dim
    H = workspace.hidden_dim
    L = workspace.sequence_length

    # Calculate the numerical buffer payload using:
    bytes = ((D * L) + (3 * H) + (4 * H * L) + (3 *H) * (D + H + 1)) * sizeof(T)
    return bytes
end