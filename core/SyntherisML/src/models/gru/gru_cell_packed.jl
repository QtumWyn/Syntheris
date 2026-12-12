function _gru_cell_forward_packed_prevalidated!(
    workspace::GRUPackedCellWorkspace{T},
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    # PRECONDITIONS:
    # - Valid packed parameter snapshot.
    # - Compatible dimensions and precision.
    # - Finite inputs and parameters.
    # - Correctly sized workspace buffers.
    # - No prohibited memory aliasing.
    #
    # This is an internal experimental kernel.
    H = workspace.hidden_dim
    input_projection = workspace.input_projection
    recurrent_projection = workspace.recurrent_projection
    reset_hidden = workspace.reset_hidden
    hidden = workspace.hidden

    # =============================================
    # CREATE NONCOPYING BUFFER VIEWS
    # =============================================
    reset_gate = @view input_projection[1:H]
    update_gate = @view input_projection[(H + 1):(2 * H)]
    candidate_hidden = @view input_projection[(2 * H + 1):(3 * H)]
    reset_recurrent = @view recurrent_projection[1:H]
    update_recurrent = @view recurrent_projection[(H + 1):(2 * H)]

    # =============================================
    # STAGE 1: PACKED INPUT PROJECTION
    # =============================================
    # [p_r; p_z; p_c] ← W_packed x
    # =============================================
    # Calculate all three input projections
    # using ONE mul!() invocation.
    mul!(input_projection, parameters.input_weights, input)

    # =============================================
    # STAGE 2: PACKED RECURRENT PROJECTION
    # =============================================
    # [q_r; q_z] ← U_packed h_prev
    # =============================================
    # Calculate both gate recurrent projections
    # using ONE mul!() invocation.
    mul!(recurrent_projection, parameters.gate_recurrent_weights, previous_hidden)

    # =============================================
    # STAGE 3: GATE ACTIVATIONS
    # =============================================
    # r ← σ(p_r + q_r + b_r)
    # z ← σ(p_z + q_z + b_z)
    # =============================================
    # Fuse the reset input projection, recurrent projection, bias and sigmoid.
    reset_gate .= _gru_sigmoid.(reset_gate .+ reset_recurrent .+ parameters.reset_bias)

    # Perform the corresponding update gate transformation.
    update_gate .= _gru_sigmoid.(update_gate .+ update_recurrent .+ parameters.update_bias)

    # =============================================
    # STAGE 4: CANDIDATE TRANSFORMATION
    # =============================================
    # h_reset ← r ⊙ h_prev
    # h̃ ← p_c + U_c h_reset
    # h̃ ← tanh(h̃ + b_c)
    # =============================================

    # Calculate the filtered previous hidden state.
    reset_hidden .= reset_gate .* previous_hidden

    # Accumulate the candidate recurrent projection
    # into candidate_hidden using mul!().
    #
    # REMEMBER:
    # candidate_hidden already contains W_c x!
    mul!(candidate_hidden, parameters.candidate_recurrent_weights, reset_hidden, one(T), one(T))

    # Add the bias and apply tanh.
    candidate_hidden .= tanh.(candidate_hidden .+ parameters.candidate_bias)

    # =============================================
    # STAGE 5: HIDDEN STATE INTERPOLATION
    # =============================================
    # h ← z ⊙ h_prev + (1 - z) ⊙ h̃
    # =============================================
    # Calculate the final hidden state using fused broadcasted assignment.
    hidden .= update_gate .* previous_hidden .+ (one(T) .- update_gate) .* candidate_hidden

    # =============================================
    # OUTPUT VALIDATION
    # =============================================
    # input_projection now contains both gates and the candidate hidden state.
    kernel_all_finite(input_projection) &&
    kernel_all_finite(hidden) || throw(ArgumentError("Nonfinite packed GRU activation"))
    return nothing
end


function _gru_cell_forward_packed_accumulating_prevalidated!(
    workspace::GRUPackedCellWorkspace{T},
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    # PRECONDITIONS:
    # - Valid packed parameter snapshot.
    # - Compatible dimensions and precision.
    # - Finite inputs and parameters.
    # - Correctly sized workspace buffers.
    # - No prohibited memory aliasing.
    H = workspace.hidden_dim
    input_projection = workspace.input_projection
    reset_hidden = workspace.reset_hidden
    hidden = workspace.hidden

    # =============================================
    # CREATE NONCOPYING BUFFER VIEWS
    # =============================================
    gate_projection = @view input_projection[1:(2 * H)]
    reset_gate = @view input_projection[1:H]
    update_gate = @view input_projection[(H + 1):(2 * H)]
    candidate_hidden = @view input_projection[(2 * H + 1):(3 * H)]

    # =============================================
    # STAGE 1: PACKED INPUT PROJECTION
    # =============================================
    # [p_r; p_z; p_c] ← W_packed x
    # =============================================
    mul!(input_projection, parameters.input_weights, input)

    # =============================================
    # STAGE 2: PACKED RECURRENT ACCUMULATION
    # =============================================
    # [p_r; p_z] ← [p_r; p_z] + U_packed h_prev
    # Accumulate directly into the first 2H elements
    # of input_projection.
    # =============================================
    mul!(gate_projection, parameters.gate_recurrent_weights, previous_hidden, one(T), one(T))

    # =============================================
    # STAGE 3: GATE ACTIVATIONS
    # =============================================
    # r ← σ(p_r + q_r + b_r)
    # z ← σ(p_z + q_z + b_z)
    # Recurrent projections are already accumulated.
    # =============================================
    reset_gate .= _gru_sigmoid.(reset_gate .+ parameters.reset_bias)
    update_gate .= _gru_sigmoid.(update_gate .+ parameters.update_bias)

    # =============================================
    # STAGE 4: CANDIDATE TRANSFORMATION
    # =============================================
    # h_reset ← r ⊙ h_prev
    # h̃ ← p_c + U_c h_reset
    # h̃ ← tanh(h̃ + b_c)
    # =============================================
    reset_hidden .= reset_gate .* previous_hidden
    mul!(candidate_hidden, parameters.candidate_recurrent_weights, reset_hidden, one(T), one(T))
    candidate_hidden .= tanh.(candidate_hidden .+ parameters.candidate_bias)

    # =============================================
    # STAGE 5: HIDDEN STATE INTERPOLATION
    # =============================================
    # h ← z ⊙ h_prev + (1 - z) ⊙ h̃
    # =============================================
    hidden .= update_gate .* previous_hidden .+ (one(T) .- update_gate) .* candidate_hidden

    # =============================================
    # OUTPUT VALIDATION
    # =============================================
    kernel_all_finite(input_projection) &&
    kernel_all_finite(hidden) || throw(ArgumentError("Nonfinite packed GRU activation"))
    return nothing
end



