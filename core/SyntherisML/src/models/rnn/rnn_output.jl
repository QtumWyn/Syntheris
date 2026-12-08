function _validate_rnn_output_inputs(
    hidden_state_history::AbstractMatrix{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T}
)::Nothing where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported model precision"))
    Base.require_one_based_indexing(hidden_state_history, output_weights, output_bias)
    H, columns = size(hidden_state_history)
    V = size(output_weights, 1)
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    V > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    columns > 0 || throw(DimensionMismatch("Missing initial hidden state"))
    size(output_weights, 2) == H || throw(DimensionMismatch("Invalid output weight dimensions"))
    length(output_bias) == V || throw(DimensionMismatch("Invalid output bias dimensions"))
    kernel_all_finite(hidden_state_history) || throw(ArgumentError("Hidden states must be finite"))
    kernel_all_finite(output_weights) || throw(ArgumentError("Output weights must be finite"))
    kernel_all_finite(output_bias) || throw(ArgumentError("Output bias must be finite"))
    return nothing
end

function rnn_sequence_logits(
    hidden_state_history::AbstractMatrix{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T}
)::Matrix{T} where {T<:AbstractFloat}
    _validate_rnn_output_inputs(hidden_state_history, output_weights, output_bias)

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # S = hidden_state_history[:, 2:end]
    #
    # Z = Wₕᵧ × S + bᵧ
    # =============================================

    # Create a view of the hidden states, excluding the initial hidden state.
    S = @view hidden_state_history[:, 2:end]

    # Multiply the output weights by the selected hidden states.
    logits = output_weights * S

    # Broadcast the output bias across the resulting logits.
    logits .+= output_bias
    return logits
end

function rnn_sequence_logits!(
    destination::StridedMatrix{T},
    hidden_state_history::AbstractMatrix{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T}
)::Nothing where {T<:AbstractFloat}
    _validate_rnn_output_inputs(hidden_state_history, output_weights, output_bias)
    Base.require_one_based_indexing(destination)
    V = size(output_weights, 1)
    L = size(hidden_state_history, 2) - 1
    size(destination) == (V, L) || throw(DimensionMismatch("Invalid logit destination dimensions"))
    kernel_require_no_alias(destination, hidden_state_history)
    kernel_require_no_alias(destination, output_weights)
    kernel_require_no_alias(destination, output_bias)
    L == 0 && return nothing

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # S = hidden_state_history[:, 2:end]
    #
    # Z ← Wₕᵧ × S
    # Z ← Z + bᵧ
    # =============================================

    # Create a view of the hidden states, excluding the initial hidden state.
    S = @view hidden_state_history[:, 2:end]

    # Perform matrix multiplication directly into destination.
    mul!(destination, output_weights, S)

    # Add the output bias in place.
    destination .+= output_bias
    return nothing
end