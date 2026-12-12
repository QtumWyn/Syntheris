@inline function _gru_sigmoid(x::T)::T where {T<:AbstractFloat}
    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # For x ≥ 0:
    # σ(x) = 1 / (1 + exp(-x))
    #
    # For x < 0:
    # σ(x) = exp(x) / (1 + exp(x))
    #
    # =============================================
    if x >= zero(T)
        return one(T) / (one(T) + exp(-x))
    else
        exponential = exp(x)
        return exponential / (one(T) + exponential)
    end
end

function _validate_gru_cell(
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    parameters::NamedTuple
)::Tuple{Int,Int} where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported GRU precision"))
    Base.require_one_based_indexing(input, previous_hidden)
    D = length(input)
    H = length(previous_hidden)
    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    expected_keys = (
        :reset_input_weights,
        :reset_recurrent_weights,
        :reset_bias,
        :update_input_weights,
        :update_recurrent_weights,
        :update_bias,
        :candidate_input_weights,
        :candidate_recurrent_weights,
        :candidate_bias
    )
    keys(parameters) == expected_keys || throw(ArgumentError("Invalid GRU parameter fields"))
    groups = (
        (
            parameters.reset_input_weights,
            parameters.reset_recurrent_weights,
            parameters.reset_bias
        ),
        (
            parameters.update_input_weights,
            parameters.update_recurrent_weights,
            parameters.update_bias
        ),
        (
            parameters.candidate_input_weights,
            parameters.candidate_recurrent_weights,
            parameters.candidate_bias
        )
    )

    for (input_weights, recurrent_weights, bias) in groups
        input_weights isa AbstractMatrix{T} || throw(ArgumentError("Invalid GRU input weight type"))
        recurrent_weights isa AbstractMatrix{T} || throw(ArgumentError("Invalid GRU recurrent weight type"))
        bias isa AbstractVector{T} || throw(ArgumentError("Invalid GRU bias type"))
        Base.require_one_based_indexing(input_weights, recurrent_weights, bias)
        size(input_weights) == (H, D) || throw(DimensionMismatch("Invalid GRU input weights"))
        size(recurrent_weights) == (H, H) || throw(DimensionMismatch("Invalid GRU recurrent weights"))
        length(bias) == H || throw(DimensionMismatch("Invalid GRU bias"))
        kernel_all_finite(input_weights) || throw(ArgumentError("Nonfinite GRU input weights"))
        kernel_all_finite(recurrent_weights) || throw(ArgumentError("Nonfinite GRU recurrent weights"))
        kernel_all_finite(bias) || throw(ArgumentError("Nonfinite GRU bias"))
    end

    kernel_all_finite(input) || throw(ArgumentError("Nonfinite GRU input"))
    kernel_all_finite(previous_hidden) || throw(ArgumentError("Nonfinite previous hidden state"))
    return D, H
end


function gru_cell_forward(
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    parameters::NamedTuple
)::NamedTuple where {T<:AbstractFloat}
    _validate_gru_cell(input, previous_hidden, parameters)
    # xₜ     = input
    # hₜ₋₁   = previous_hidden
    # aᵣ     = reset_preactivation
    # rₜ     = reset_gate
    # a_z    = update_preactivation
    # zₜ     = update_gate
    # h_reset = reset_hidden
    # a_c     = candidate_preactivation
    # h̃ₜ      = candidate_hidden
    # hₜ      = hidden
    # =============================================
    # STAGE 1: RESET GATE
    # =============================================
    # r = σ(Wᵣx + Uᵣh_prev + bᵣ)
    # =============================================
    reset_preactivation = (parameters.reset_input_weights * input) + (parameters.reset_recurrent_weights * previous_hidden) + parameters.reset_bias

    # Apply sigmoid elementwise.
    reset_gate = _gru_sigmoid.(reset_preactivation)

    # =============================================
    # STAGE 2: UPDATE GATE
    # =============================================
    # z = σ(W_z x + U_z h_prev + b_z)
    # =============================================
    update_preactivation = (parameters.update_input_weights * input) + (parameters.update_recurrent_weights * previous_hidden) + parameters.update_bias

    # Apply sigmoid elementwise.
    update_gate = _gru_sigmoid.(update_preactivation)

    # =============================================
    # STAGE 3: CANDIDATE HIDDEN STATE
    # =============================================
    # h_reset = r ⊙ h_prev
    # h̃ = tanh(W_c x + U_c h_reset + b_c)
    # =============================================
    reset_hidden = reset_gate .* previous_hidden
    candidate_preactivation = (parameters.candidate_input_weights * input) + (parameters.candidate_recurrent_weights * reset_hidden) + parameters.candidate_bias

    # Apply tanh elementwise.
    candidate_hidden = tanh.(candidate_preactivation)

    # =============================================
    # STAGE 4: FINAL HIDDEN STATE
    # =============================================
    # h = z ⊙ h_prev + (1 - z) ⊙ h̃
    # =============================================
    # Calculate hidden.
    hidden = update_gate .* previous_hidden .+ (one(T) .- update_gate) .* candidate_hidden

    # =============================================
    # OUTPUT VALIDATION
    # =============================================

    for buffer in (reset_gate, update_gate, candidate_hidden, hidden)
        kernel_all_finite(buffer) || throw(ArgumentError("Nonfinite GRU activation"))
    end

    return (; reset_gate, update_gate, candidate_hidden, hidden)
end
