function _validate_gru_cell_backward(
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    reset_gate::AbstractVector{T},
    update_gate::AbstractVector{T},
    candidate_hidden::AbstractVector{T},
    hidden_gradient::AbstractVector{T},
    parameters::NamedTuple
)::Tuple{Int,Int} where {T<:AbstractFloat}
    D, H = _validate_gru_cell(input, previous_hidden, parameters)
    for buffer in (reset_gate, update_gate, candidate_hidden, hidden_gradient)
        Base.require_one_based_indexing(buffer)
        length(buffer) == H || throw(DimensionMismatch("Invalid GRU backward input"))
        kernel_all_finite(buffer) || throw(ArgumentError("Nonfinite GRU backward input"))
    end
    all(x -> zero(T) <= x <= one(T), reset_gate) || throw(ArgumentError("Invalid reset gate activation"))
    all(x -> zero(T) <= x <= one(T), update_gate) || throw(ArgumentError("Invalid update gate activation"))
    all(x -> -one(T) <= x <= one(T), candidate_hidden) || throw(ArgumentError("Invalid candidate activation"))
    return D, H
end


function gru_cell_backward(
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    reset_gate::AbstractVector{T},
    update_gate::AbstractVector{T},
    candidate_hidden::AbstractVector{T},
    hidden_gradient::AbstractVector{T},
    parameters::NamedTuple
)::NamedTuple where {T<:AbstractFloat}
    _validate_gru_cell_backward(
        input,
        previous_hidden,
        reset_gate,
        update_gate,
        candidate_hidden,
        hidden_gradient,
        parameters
    )

    # =============================================
    # STAGE 1: CANDIDATE PREACTIVATION GRADIENT
    # =============================================
    # δc = g ⊙ (1 - z) ⊙ (1 - c²)
    candidate_delta = hidden_gradient .* (one(T) .- update_gate) .* (one(T) .- candidate_hidden.^2)

    # =============================================
    # STAGE 2: UPDATE PREACTIVATION GRADIENT
    # =============================================
    # δz = g ⊙ (h_prev - c) ⊙ z ⊙ (1 - z)
    update_delta = hidden_gradient .* (previous_hidden .- candidate_hidden) .* update_gate .* (one(T) .- update_gate)

    # =============================================
    # STAGE 3: RESET STATE AND RESET GRADIENT
    # =============================================
    # q  = r ⊙ h_prev
    # gq = U_cᵀ δc
    # δr = gq ⊙ h_prev ⊙ r ⊙ (1 - r)
    reset_hidden = reset_gate .* previous_hidden
    reset_hidden_grads = parameters.candidate_recurrent_weights' * candidate_delta
    reset_delta = reset_hidden_grads .* previous_hidden .* reset_gate .* (one(T) .- reset_gate)

    # =============================================
    # STAGE 4: INPUT GRADIENT
    # =============================================
    # gx = W_rᵀ δr + W_zᵀ δz + W_cᵀ δc
    input_grads = (parameters.reset_input_weights' * reset_delta) .+
                  (parameters.update_input_weights' * update_delta) .+
                  (parameters.candidate_input_weights' * candidate_delta)

    # =============================================
    # STAGE 5: PREVIOUS HIDDEN GRADIENT
    # =============================================
    # gprev = g ⊙ z + gq ⊙ r + U_rᵀ δr + U_zᵀ δz
    previous_hidden_grads = (hidden_gradient .* update_gate) .+
                            (reset_hidden_grads .* reset_gate) .+
                            (parameters.reset_recurrent_weights' * reset_delta) .+
                            (parameters.update_recurrent_weights' * update_delta)

    # =============================================
    # STAGE 6: PARAMETER GRADIENTS
    # =============================================
    # Calculate all nine parameter gradients.
    # Construct a NamedTuple whose keys match the original parameter keys exactly.
    parameter_grads = (;
        reset_input_weights = reset_delta * input',
        reset_recurrent_weights = reset_delta * previous_hidden',
        reset_bias = reset_delta,

        update_input_weights = update_delta * input',
        update_recurrent_weights = update_delta * previous_hidden',
        update_bias = update_delta,

        candidate_input_weights = candidate_delta * input',
        candidate_recurrent_weights = candidate_delta * reset_hidden',
        candidate_bias = candidate_delta
    )

    # =============================================
    # OUTPUT VALIDATION
    # =============================================
    for buffer in (input_grads, previous_hidden_grads, values(parameter_grads)...)
        kernel_all_finite(buffer) || throw(ArgumentError("Nonfinite GRU gradient"))
    end
    return (;
        input_grads,
        previous_hidden_grads,
        parameter_grads
    )
end
