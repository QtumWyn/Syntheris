function _validate_gru_cell_workspace(
    workspace::GRUCellWorkspace{T},
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    D, H = _validate_gru_cell(input, previous_hidden, parameters)
    workspace.input_dim == D || throw(DimensionMismatch("Incompatible workspace input dimension"))
    workspace.hidden_dim == H || throw(DimensionMismatch("Incompatible workspace hidden dimension"))
    buffers = (
        workspace.reset_gate,
        workspace.update_gate,
        workspace.reset_hidden,
        workspace.candidate_hidden,
        workspace.hidden
    )

    for buffer in buffers
        Base.require_one_based_indexing(buffer)
        length(buffer) == H || throw(DimensionMismatch("Invalid GRU workspace buffer"))
    end

    kernel_require_pairwise_no_alias(buffers)
    kernel_require_no_alias_between(buffers, (input, previous_hidden, values(parameters)...))
    return nothing
end

function gru_cell_forward!(
    workspace::GRUCellWorkspace{T},
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    _validate_gru_cell_workspace(workspace, input, previous_hidden, parameters)
    _gru_cell_forward_prevalidated!(workspace, input, previous_hidden, parameters)
    return nothing
end

function _gru_cell_forward_prevalidated!(
    workspace::GRUCellWorkspace{T},
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    reset_gate = workspace.reset_gate
    update_gate = workspace.update_gate
    reset_hidden = workspace.reset_hidden
    candidate_hidden = workspace.candidate_hidden
    hidden = workspace.hidden

    # =============================================
    # STAGE 1: RESET GATE
    # =============================================
    # r ← Wᵣx
    # r ← r + Uᵣh_prev
    # r ← σ(r + bᵣ)
    # =============================================
    # Calculate the input projection using mul!().
    mul!(reset_gate, parameters.reset_input_weights, input)

    # Accumulate the recurrent projection.
    mul!(reset_gate, parameters.reset_recurrent_weights, previous_hidden, one(T), one(T))

    # Add the bias and apply sigmoid using a single fused broadcast.
    reset_gate .= _gru_sigmoid.(reset_gate .+ parameters.reset_bias)

    # =============================================
    # STAGE 2: UPDATE GATE
    # =============================================
    # z ← W_z x
    # z ← z + U_z h_prev
    # z ← σ(z + b_z)
    # =============================================

    # Calculate the input projection.
    mul!(update_gate, parameters.update_input_weights, input)

    # Accumulate the recurrent projection.
    mul!(update_gate, parameters.update_recurrent_weights, previous_hidden, one(T), one(T))

    # Add the bias and apply sigmoid.
    update_gate .= _gru_sigmoid.(update_gate .+ parameters.update_bias)

    # =============================================
    # STAGE 3: CANDIDATE HIDDEN STATE
    # =============================================
    # h_reset ← r ⊙ h_prev
    # h̃ ← W_c x
    # h̃ ← h̃ + U_c h_reset
    # h̃ ← tanh(h̃ + b_c)
    # =============================================
    # Calculate reset_hidden in-place.
    reset_hidden .= reset_gate .* previous_hidden
    # Calculate the candidate input projection.
    mul!(candidate_hidden, parameters.candidate_input_weights, input)
    # Accumulate the candidate recurrent projection.
    mul!(candidate_hidden, parameters.candidate_recurrent_weights, reset_hidden, one(T), one(T))
    # Add the bias and apply tanh.
    candidate_hidden .= tanh.(candidate_hidden .+ parameters.candidate_bias)

    # =============================================
    # STAGE 4: FINAL HIDDEN STATE
    # =============================================
    # h ← z ⊙ h_prev + (1 - z) ⊙ h̃
    # =============================================
    # Calculate the final hidden state using a single fused broadcast.
    hidden .= update_gate .* previous_hidden .+ (one(T) .- update_gate) .* candidate_hidden

    # =============================================
    # OUTPUT VALIDATION
    # =============================================

    for buffer in (reset_gate, update_gate, candidate_hidden, hidden)
        kernel_all_finite(buffer) || throw(ArgumentError("Nonfinite GRU activation"))
    end
    return nothing
end
