@inline function _gru_sequence_backward_buffers(workspace::GRUSequenceBackwardWorkspace)
    return (
        workspace.reset_delta_history,
        workspace.update_delta_history,
        workspace.candidate_delta_history,
        workspace.reset_hidden_history,
        workspace.input_grads,
        workspace.initial_hidden_grads,
        workspace.total_hidden_gradient,
        workspace.reset_hidden_grads,
        values(workspace.parameter_grads)...
    )
end

function _validate_gru_sequence_backward_workspace(
    workspace::GRUSequenceBackwardWorkspace{T},
    inputs::AbstractMatrix{T},
    forward::NamedTuple,
    hidden_gradients::AbstractMatrix{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    D, H, L = _validate_gru_sequence_backward(inputs, forward, hidden_gradients, parameters)
    (
        workspace.input_dim == D &&
        workspace.hidden_dim == H &&
        workspace.sequence_length == L
    ) || throw(DimensionMismatch("Invalid backward workspace"))

    for buffer in (
        workspace.reset_delta_history,
        workspace.update_delta_history,
        workspace.candidate_delta_history,
        workspace.reset_hidden_history
    )
        size(buffer) == (H, L) || throw(DimensionMismatch("Invalid backward history buffer"))
    end
    size(workspace.input_grads) == (D, L) || throw(DimensionMismatch("Invalid input gradient history"))
    for buffer in (
        workspace.initial_hidden_grads,
        workspace.total_hidden_gradient,
        workspace.reset_hidden_grads
    )
        length(buffer) == H || throw(DimensionMismatch("Invalid backward scratch buffer"))
    end

    keys(workspace.parameter_grads) == keys(parameters) ||
    throw(ArgumentError("Invalid gradient parameter keys"))
    _gru_validate_gradient_buffers(T, values(workspace.parameter_grads), values(parameters))
    buffers = _gru_sequence_backward_buffers(workspace)
    kernel_require_pairwise_no_alias(buffers)
    kernel_require_no_alias_between(
        buffers,
        (
            inputs,
            hidden_gradients,
            values(forward)...,
            values(parameters)...
        )
    )
    return nothing
end

@inline function _gru_sum_columns_prevalidated!(
    destination::Vector{T},
    source::AbstractMatrix{T}
)::Nothing where {T<:AbstractFloat}
    fill!(destination, zero(T))
    for j in axes(source, 2)
        for i in axes(source, 1)
            destination[i] += source[i, j]
        end
    end
    return nothing
end

function gru_sequence_backward!(
    workspace::GRUSequenceBackwardWorkspace{T},
    inputs::AbstractMatrix{T},
    forward::NamedTuple,
    hidden_gradients::AbstractMatrix{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    _validate_gru_sequence_backward_workspace(
        workspace,
        inputs,
        forward,
        hidden_gradients,
        parameters
    )
    _gru_sequence_backward_prevalidated!(
        workspace,
        inputs,
        forward,
        hidden_gradients,
        parameters
    )
    return nothing
end


function _gru_sequence_backward_prevalidated!(
    workspace::GRUSequenceBackwardWorkspace{T},
    inputs::AbstractMatrix{T},
    forward::NamedTuple,
    hidden_gradients::AbstractMatrix{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    L = workspace.sequence_length
    reset_deltas = workspace.reset_delta_history
    update_deltas = workspace.update_delta_history
    candidate_deltas = workspace.candidate_delta_history
    reset_states = workspace.reset_hidden_history
    carry = workspace.initial_hidden_grads
    total_gradient = workspace.total_hidden_gradient
    reset_hidden_grads = workspace.reset_hidden_grads
    grads = workspace.parameter_grads
    input_grads = workspace.input_grads
    fill!(carry, zero(T))

    # =============================================
    # PHASE 1: RECURRENT BACKWARD PROPAGATION
    # =============================================
    for t in L:-1:1
        previous_hidden = @view forward.hidden_state_history[:, t]
        reset_gate = @view forward.reset_gate_history[:, t]
        update_gate = @view forward.update_gate_history[:, t]
        candidate_hidden = @view forward.candidate_hidden_history[:, t]
        direct_gradient = @view hidden_gradients[:, t]

        reset_delta = @view reset_deltas[:, t]
        update_delta = @view update_deltas[:, t]
        candidate_delta = @view candidate_deltas[:, t]
        reset_hidden = @view reset_states[:, t]

        # -----------------------------------------
        # Combine direct and recurrent hidden-state gradients.
        # g = g_direct + carry
        # -----------------------------------------
        @. total_gradient = direct_gradient + carry

        # -----------------------------------------
        # Candidate delta.
        # δc = g ⊙ (1 - z) ⊙ (1 - c²)
        # -----------------------------------------
        @. candidate_delta = total_gradient * (one(T) - update_gate) * (one(T) - candidate_hidden^2)

        # -----------------------------------------
        # Update delta.
        # δz = g ⊙ (h_prev - c) ⊙ z ⊙ (1 - z)
        # -----------------------------------------
        @. update_delta = total_gradient * (previous_hidden - candidate_hidden) * update_gate * (one(T) - update_gate)

        # -----------------------------------------
        # Reconstruct the filtered state.
        # q = r ⊙ h_prev
        # -----------------------------------------
        @. reset_hidden = reset_gate * previous_hidden

        # -----------------------------------------
        # Filtered-state gradient.
        # gq = U_cᵀ δc
        # -----------------------------------------
        mul!(reset_hidden_grads, parameters.candidate_recurrent_weights', candidate_delta)

        # -----------------------------------------
        # Reset delta.
        # δr = gq ⊙ h_prev ⊙ r ⊙ (1 - r)
        # -----------------------------------------
        @. reset_delta = reset_hidden_grads * previous_hidden * reset_gate * (one(T) - reset_gate)

        # -----------------------------------------
        # Overwrite the recurrent carry.
        # carry = g ⊙ z + gq ⊙ r + U_rᵀ δr + U_zᵀ δz
        # Initialize the elementwise contributions, then accumulate the two matrix projections.
        # -----------------------------------------
        @. carry = total_gradient * update_gate + reset_hidden_grads * reset_gate
        mul!(carry, parameters.reset_recurrent_weights', reset_delta, one(T), one(T))
        mul!(carry, parameters.update_recurrent_weights', update_delta, one(T), one(T))
    end
    # =============================================
    # PHASE 2: SEQUENCE-WIDE INPUT GRADIENTS
    # =============================================
    # ∇X = W_rᵀ Δr + W_zᵀ Δz + W_cᵀ Δc
    # Use three matrix-matrix mul! operations. Initialize with the first projection,
    # then accumulate the remaining two.
    mul!(input_grads, parameters.reset_input_weights', reset_deltas)
    mul!(input_grads, parameters.update_input_weights', update_deltas, one(T), one(T))
    mul!(input_grads, parameters.candidate_input_weights', candidate_deltas, one(T), one(T))

    # =============================================
    # PHASE 3: SEQUENCE-WIDE PARAMETER GRADIENTS
    # =============================================
    previous_states = @view forward.hidden_state_history[:, 1:L]

    # Reset parameter gradients.
    # ∇Wr = Δr Xᵀ
    # ∇Ur = Δr H_prevᵀ
    # ∇br = column sum of Δr
    mul!(grads.reset_input_weights, reset_deltas, inputs')
    mul!(grads.reset_recurrent_weights, reset_deltas, previous_states')
    _gru_sum_columns_prevalidated!(grads.reset_bias, reset_deltas)

    # Update parameter gradients.
    # ∇Wz = Δz Xᵀ
    # ∇Uz = Δz H_prevᵀ
    # ∇bz = column sum of Δz
    mul!(grads.update_input_weights, update_deltas, inputs')
    mul!(grads.update_recurrent_weights, update_deltas, previous_states')
    _gru_sum_columns_prevalidated!(grads.update_bias, update_deltas)

    # Candidate parameter gradients.
    # ∇Wc = Δc Xᵀ
    # ∇Uc = Δc Qᵀ
    # ∇bc = column sum of Δc
    mul!(grads.candidate_input_weights, candidate_deltas, inputs')
    mul!(grads.candidate_recurrent_weights, candidate_deltas, reset_states')
    _gru_sum_columns_prevalidated!(grads.candidate_bias, candidate_deltas)

    # =============================================
    # OUTPUT VALIDATION
    # =============================================
    _gru_backward_require_finite(_gru_sequence_backward_buffers(workspace))
    return nothing
end
