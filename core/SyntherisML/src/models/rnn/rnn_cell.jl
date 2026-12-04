function rnn_cell_forward(
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    input_weights::AbstractMatrix{T},
    recurrent_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T}
)::Vector{T} where {T<:AbstractFloat}
    D = length(input)
    H = length(previous_hidden)

    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    size(input_weights) == (H, D) || throw(DimensionMismatch("Invalid input weight dimensions"))
    size(recurrent_weights) == (H, H) || throw(DimensionMismatch("Invalid recurrent weight dimensions"))
    length(hidden_bias) == H || throw( DimensionMismatch("Invalid hidden bias dimensions"))
    Base.require_one_based_indexing(
        input,
        previous_hidden,
        input_weights,
        recurrent_weights,
        hidden_bias
    )

    all(isfinite, input) || throw(ArgumentError("Nonfinite input"))
    all(isfinite, previous_hidden) || throw(ArgumentError("Nonfinite previous hidden state"))
    all(isfinite, input_weights) || throw(ArgumentError("Nonfinite input weights"))
    all(isfinite, recurrent_weights) || throw(ArgumentError("Nonfinite recurrent weights"))
    all(isfinite, hidden_bias) || throw(ArgumentError("Nonfinite hidden bias"))
    # =============================================
    # MATHEMATICAL REFERENCE
    # =============================================
    # Current Input:            xₜ       ∈ ℝᴰ
    # Previous Hidden State:    hₜ₋₁     ∈ ℝᴴ
    # Input Weights:            Wₓₕ      ∈ ℝᴴˣᴰ
    # Recurrent Weights:        Wₕₕ      ∈ ℝᴴˣᴴ
    # Hidden Bias:              bₕ       ∈ ℝᴴ
    # Updated Hidden State:     hₜ       ∈ ℝᴴ
    # Combined Preactivation: aₜ ∈ ℝᴴ
    #
    # aₜ = Wₓₕxₜ + Wₕₕhₜ₋₁ + bₕ
    # hₜ = tanh(aₜ)


    # Transform the current input.
    # Wₓₕxₜ
    input_transform = input_weights * input

    # Wₕₕhₜ₋₁
    recurrent_transform = recurrent_weights * previous_hidden

    # Combine both transformations and bias.
    # aₜ = Wₓₕxₜ + Wₕₕhₜ₋₁ + bₕ
    preactivation = input_transform + recurrent_transform + hidden_bias

    # Return the new hidden state.
    # hₜ = tanh(aₜ)
    return tanh.(preactivation)
end

function rnn_cell_forward!(
    destination::AbstractVector{T},
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    input_weights::AbstractMatrix{T},
    recurrent_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T}
)::Nothing where {T<:AbstractFloat}
    D = length(input)
    H = length(previous_hidden)
    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    length(destination) == H || throw(DimensionMismatch("Invalid destination dimensions"))
    size(input_weights) == (H, D) || throw(DimensionMismatch("Invalid input weight dimensions"))
    size(recurrent_weights) == (H, H) || throw(DimensionMismatch("Invalid recurrent weight dimensions"))
    length(hidden_bias) == H || throw(DimensionMismatch("Invalid hidden bias dimensions"))
    Base.require_one_based_indexing(
        destination,
        input,
        previous_hidden,
        input_weights,
        recurrent_weights,
        hidden_bias
    )

    kernel_require_no_alias(
        destination,
        (
        input,
        previous_hidden,
        input_weights,
        recurrent_weights,
        hidden_bias
        )
    )
    kernel_all_finite(input) || throw(ArgumentError("Nonfinite input"))
    kernel_all_finite(previous_hidden) || throw(ArgumentError("Nonfinite previous hidden state"))
    kernel_all_finite(input_weights) || throw(ArgumentError("Nonfinite input weights"))
    kernel_all_finite(recurrent_weights) || throw(ArgumentError("Nonfinite recurrent weights"))
    kernel_all_finite(hidden_bias) || throw(ArgumentError("Nonfinite hidden bias"))
    return _rnn_cell_forward_unchecked!(
        destination,
        input,
        previous_hidden,
        input_weights,
        recurrent_weights,
        hidden_bias
    )
end

function _rnn_cell_forward_unchecked!(
    destination::AbstractVector{T},
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    input_weights::AbstractMatrix{T},
    recurrent_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T}
)::Nothing where {T<:AbstractFloat}
    # Overwrite destination with Wₓₕxₜ.
    mul!(destination, input_weights, input)

    # Accumulate Wₕₕhₜ₋₁ into destination.
    mul!(destination, recurrent_weights, previous_hidden, one(T), one(T))

    # Add the hidden bias and apply tanh directly in destination.
    destination .= tanh.(destination .+ hidden_bias)
    return nothing
end