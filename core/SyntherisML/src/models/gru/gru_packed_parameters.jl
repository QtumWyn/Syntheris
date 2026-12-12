function _gru_pack_parameters_prevalidated(parameters::NamedTuple)::NamedTuple
    # PRECONDITIONS:
    # Parameters have already passed GRU validation.
    # =============================================
    # PACK INPUT PROJECTIONS
    # =============================================
    # W_packed = [W_r; W_z; W_c]
    # Shape: 3H × D
    # =============================================
    # Vertically concatenate the three input weight matrices.
    input_weights = vcat(
        parameters.reset_input_weights,
        parameters.update_input_weights,
        parameters.candidate_input_weights
    )

    # =============================================
    # PACK RECURRENT PROJECTIONS
    # =============================================
    # U_packed = [U_r; U_z]
    #
    # Shape: 2H × H
    # =============================================
    # Vertically concatenate the reset and update recurrent weight matrices.
    gate_recurrent_weights = vcat(parameters.reset_recurrent_weights, parameters.update_recurrent_weights)

    # =============================================
    # INDEPENDENT PARAMETERS
    # =============================================
    # Copy the candidate recurrent weights and all three bias vectors.
    # Use copy() to ensure the packed snapshot does not alias the original parameters.
    candidate_recurrent_weights = copy(parameters.candidate_recurrent_weights)
    reset_bias = copy(parameters.reset_bias)
    update_bias = copy(parameters.update_bias)
    candidate_bias = copy(parameters.candidate_bias)
    return (;
        input_weights,
        gate_recurrent_weights,
        candidate_recurrent_weights,
        reset_bias,
        update_bias,
        candidate_bias
    )
end
