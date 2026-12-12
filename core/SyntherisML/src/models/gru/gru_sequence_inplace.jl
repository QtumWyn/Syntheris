function _validate_gru_sequence_workspace(
    workspace::GRUSequenceWorkspace{T},
    inputs::AbstractMatrix{T},
    initial_hidden::AbstractVector{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    D, H, L = _validate_gru_sequence(inputs, initial_hidden, parameters)
    workspace.input_dim == D || throw(DimensionMismatch("Invalid workspace input dimension"))
    workspace.hidden_dim == H || throw(DimensionMismatch("Invalid workspace hidden dimension"))
    workspace.sequence_length == L || throw(DimensionMismatch("Invalid workspace sequence length"))
    histories = (
        workspace.reset_gate_history,
        workspace.update_gate_history,
        workspace.candidate_hidden_history
    )

    for history in histories
        size(history) == (H, L) || throw(DimensionMismatch("Invalid GRU activation history"))
    end

    size(workspace.hidden_state_history) == (H, L + 1) ||
    throw(DimensionMismatch("Invalid GRU hidden history"))

    # =============================================
    # NESTED CELL WORKSPACE
    # =============================================

    cell = workspace.cell_workspace
    cell.input_dim == D || throw(DimensionMismatch("Invalid nested cell input dimension"))
    cell.hidden_dim == H || throw(DimensionMismatch("Invalid nested cell hidden dimension"))

    cell_buffers = (
        cell.reset_gate,
        cell.update_gate,
        cell.reset_hidden,
        cell.candidate_hidden,
        cell.hidden
    )

    for buffer in cell_buffers
        length(buffer) == H || throw(DimensionMismatch("Invalid nested cell buffer"))
    end

    # =============================================
    # MEMORY ALIASING
    # =============================================

    buffers = (
        histories...,
        workspace.hidden_state_history,
        cell_buffers...
    )

    kernel_require_pairwise_no_alias(buffers)
    kernel_require_no_alias_between(buffers, (inputs, initial_hidden, values(parameters)...))
    return nothing
end

function gru_sequence_forward!(
    workspace::GRUSequenceWorkspace{T},
    inputs::AbstractMatrix{T},
    initial_hidden::AbstractVector{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    _validate_gru_sequence_workspace(workspace, inputs, initial_hidden, parameters)

    L = workspace.sequence_length
    reset_gate_history = workspace.reset_gate_history
    update_gate_history = workspace.update_gate_history
    candidate_hidden_history = workspace.candidate_hidden_history
    hidden_state_history = workspace.hidden_state_history
    cell = workspace.cell_workspace

    # =============================================
    # INITIAL HIDDEN STATE
    # =============================================
    # Copy initial_hidden into column 1 of hidden_state_history.
    hidden_state_history[:, 1] .= initial_hidden

    # =============================================
    # PREALLOCATED RECURRENT PROPAGATION
    # =============================================
    for t in 1:L
        # Create a noncopying view of input column t.
        input = @view inputs[:, t]

        # Create a noncopying view of hidden state column t.
        previous_hidden = @view hidden_state_history[:, t]

        # Invoke _gru_cell_forward_prevalidated!()
        # using the nested cell workspace.
        _gru_cell_forward_prevalidated!(cell, input, previous_hidden, parameters)

        # Copy the three gate/candidate activations from the nested cell workspace into
        # column t of their corresponding histories.
        reset_gate_history[:, t] .= cell.reset_gate
        update_gate_history[:, t] .= cell.update_gate
        candidate_hidden_history[:, t] .= cell.candidate_hidden

        # Copy cell.hidden into column t + 1 of hidden_state_history.
        hidden_state_history[:, t + 1] .= cell.hidden
    end
    return nothing
end


function gru_sequence_forward_projected!(
    workspace::GRUSequenceWorkspace{T},
    inputs::AbstractMatrix{T},
    initial_hidden::AbstractVector{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    _validate_gru_sequence_workspace(workspace, inputs, initial_hidden, parameters)

    L = workspace.sequence_length
    reset_gate_history = workspace.reset_gate_history
    update_gate_history = workspace.update_gate_history
    candidate_hidden_history = workspace.candidate_hidden_history
    hidden_state_history = workspace.hidden_state_history
    cell = workspace.cell_workspace
    reset_hidden = cell.reset_hidden
    hidden = cell.hidden

    # =============================================
    # STAGE 1: SEQUENCE-WIDE INPUT PROJECTIONS
    # =============================================
    # P_r ← W_r X
    # P_z ← W_z X
    # P_c ← W_c X
    # =============================================
    # Calculate the three sequence-wide input projections
    mul!(reset_gate_history, parameters.reset_input_weights, inputs)
    mul!(update_gate_history, parameters.update_input_weights, inputs)
    mul!(candidate_hidden_history, parameters.candidate_input_weights, inputs)

    # =============================================
    # STAGE 2: INITIAL HIDDEN STATE
    # =============================================
    hidden_state_history[:, 1] .= initial_hidden

    # =============================================
    # STAGE 3: RECURRENT PROPAGATION
    # =============================================
    for t in 1:L
        reset_gate = @view reset_gate_history[:, t]
        update_gate = @view update_gate_history[:, t]
        candidate_hidden = @view candidate_hidden_history[:, t]
        previous_hidden = @view hidden_state_history[:, t]

        # =============================================
        # RESET GATE
        # =============================================
        # r ← p_r + U_r h_prev
        # r ← σ(r + b_r)
        # =============================================
        # Accumulate the reset recurrent projection.
        mul!(
            reset_gate,
            parameters.reset_recurrent_weights,
            previous_hidden,
            one(T),
            one(T)
        )
        # Add the bias and apply sigmoid.
        reset_gate .= _gru_sigmoid.(reset_gate .+ parameters.reset_bias)
        # =============================================
        # UPDATE GATE
        # =============================================
        # z ← p_z + U_z h_prev
        # z ← σ(z + b_z)
        # =============================================
        # Accumulate the update recurrent projection.
        mul!(update_gate, parameters.update_recurrent_weights, previous_hidden, one(T), one(T))

        # Add the bias and apply sigmoid.
        update_gate .= _gru_sigmoid.(update_gate .+ parameters.update_bias)

        # =============================================
        # CANDIDATE STATE
        # =============================================
        # h_reset ← r ⊙ h_prev
        # h̃ ← p_c + U_c h_reset
        # h̃ ← tanh(h̃ + b_c)
        # =============================================
        # Calculate reset_hidden.
        reset_hidden .= reset_gate .* previous_hidden

        # Accumulate the candidate recurrent projection.
        mul!(candidate_hidden, parameters.candidate_recurrent_weights, reset_hidden, one(T), one(T))

        # Add the bias and apply tanh.
        candidate_hidden .= tanh.(candidate_hidden .+ parameters.candidate_bias)

        # =============================================
        # FINAL HIDDEN STATE
        # =============================================
        # Calculate the final hidden state inside the reusable hidden vector.
        hidden .= update_gate .* previous_hidden .+ (one(T) .- update_gate) .* candidate_hidden

        # =============================================
        # OUTPUT VALIDATION
        # =============================================
        kernel_all_finite(reset_gate) &&
        kernel_all_finite(update_gate) &&
        kernel_all_finite(candidate_hidden) &&
        kernel_all_finite(hidden) ||
            throw(ArgumentError("Nonfinite GRU activation"))
        # Copy hidden into column t + 1 of hidden_state_history.
        hidden_state_history[:, t + 1] .= hidden
    end
    return nothing
end

