function rnn_sequence_forward(
    inputs::AbstractMatrix{T},
    initial_hidden::AbstractVector{T},
    input_weights::AbstractMatrix{T},
    recurrent_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T}
)::Matrix{T} where {T<:AbstractFloat}
    D, L = size(inputs)
    H = length(initial_hidden)
    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    size(input_weights) == (H, D) || throw(DimensionMismatch("Invalid input weight dimensions"))
    size(recurrent_weights) == (H, H) || throw(DimensionMismatch("Invalid recurrent weight dimensions"))
    length(hidden_bias) == H || throw(DimensionMismatch("Invalid hidden bias dimensions"))
    Base.require_one_based_indexing(
        inputs,
        initial_hidden,
        input_weights,
        recurrent_weights,
        hidden_bias
    )
    kernel_all_finite(inputs) || throw(ArgumentError("Nonfinite input sequence"))
    kernel_all_finite(initial_hidden) || throw(ArgumentError("Nonfinite initial hidden state"))
    kernel_all_finite(input_weights) || throw(ArgumentError("Nonfinite input weights"))
    kernel_all_finite(recurrent_weights) || throw(ArgumentError("Nonfinite recurrent weights"))
    kernel_all_finite(hidden_bias) || throw(ArgumentError("Nonfinite hidden bias"))

    # =============================================
    # MATHEMATICAL REFERENCE
    # =============================================
    # X      ∈ ℝᴰˣᴸ
    # h₀     ∈ ℝᴴ
    # Wₓₕ    ∈ ℝᴴˣᴰ
    # Wₕₕ    ∈ ℝᴴˣᴴ
    # bₕ     ∈ ℝᴴ
    #
    # hₜ = tanh(Wₓₕxₜ + Wₕₕhₜ₋₁ + bₕ)
    #
    # states[:, 1]     = h₀
    # states[:, t + 1] = hₜ
    # =============================================

    # Allocate the hidden-state history matrix.
    hidden_state_history = Matrix{T}(undef, H, L + 1)

    # Store the initial hidden state in the first column.
    hidden_state_history[:, 1] = initial_hidden

    # Iterate over every timestep.
    for timestep in 1:L
        current_input = @view inputs[:, timestep]
        previous_hidden = @view hidden_state_history[:, timestep]
        hidden_state_history[:, timestep + 1] = rnn_cell_forward(
            current_input,
            previous_hidden,
            input_weights,
            recurrent_weights,
            hidden_bias
        )
    end

    # Return the complete state history.
    return hidden_state_history
end

function rnn_sequence_forward!(
    destination::StridedMatrix{T},
    inputs::AbstractMatrix{T},
    initial_hidden::AbstractVector{T},
    input_weights::AbstractMatrix{T},
    recurrent_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T}
)::Nothing where {T<:AbstractFloat}
    D, L = size(inputs)
    H = length(initial_hidden)
    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    size(destination) == (H, L + 1) || throw(DimensionMismatch("Invalid destination dimensions"))
    size(input_weights) == (H, D) || throw(DimensionMismatch("Invalid input weight dimensions"))
    size(recurrent_weights) == (H, H) || throw(DimensionMismatch("Invalid recurrent weight dimensions"))
    length(hidden_bias) == H || throw(DimensionMismatch("Invalid hidden bias dimensions"))
    Base.require_one_based_indexing(
        destination,
        inputs,
        initial_hidden,
        input_weights,
        recurrent_weights,
        hidden_bias
    )
    # Require contiguous elements within each column.
    stride(destination, 1) == 1 || throw(ArgumentError("Destination columns must be contiguous"))

    # Guarantee that successive columns do not overlap.
    stride(destination, 2) >= H || throw(ArgumentError("Invalid destination column stride"))
    kernel_require_no_alias(
        destination,
        (
        inputs,
        initial_hidden,
        input_weights,
        recurrent_weights,
        hidden_bias
        )
    )
    kernel_all_finite(inputs) || throw(ArgumentError("Nonfinite input sequence"))
    kernel_all_finite(initial_hidden) || throw(ArgumentError("Nonfinite initial hidden state"))
    kernel_all_finite(input_weights) || throw(ArgumentError("Nonfinite input weights"))
    kernel_all_finite(recurrent_weights) || throw(ArgumentError("Nonfinite recurrent weights"))
    kernel_all_finite(hidden_bias) || throw(ArgumentError("Nonfinite hidden bias"))

    # =============================================
    # MATHEMATICAL REFERENCE
    # =============================================
    # X      ∈ ℝᴰˣᴸ
    # h₀     ∈ ℝᴴ
    # Wₓₕ    ∈ ℝᴴˣᴰ
    # Wₕₕ    ∈ ℝᴴˣᴴ
    # bₕ     ∈ ℝᴴ
    #
    # destination ∈ ℝᴴˣ⁽ᴸ⁺¹⁾
    #
    # hₜ = tanh(Wₓₕxₜ + Wₕₕhₜ₋₁ + bₕ)
    #
    # destination[:, 1]     = h₀
    # destination[:, t + 1] = hₜ
    # =============================================

    # Copy initial_hidden into the first column.
    destination[:, 1] = initial_hidden

    # Iterate over every timestep.
    for timestep in 1:L
        current_input = @view inputs[:, timestep]
        previous_hidden = @view destination[:, timestep]
        kernel_all_finite(previous_hidden) || throw(
            ArgumentError("Nonfinite previous hidden state at timestep $timestep")
        )
        dest_column = @view destination[:, timestep + 1]
        _rnn_cell_forward_unchecked!(
            dest_column,
            current_input,
            previous_hidden,
            input_weights,
            recurrent_weights,
            hidden_bias
        )
    end
    return nothing
end

function rnn_sequence_forward_projected!(
    destination::StridedMatrix{T},
    inputs::AbstractMatrix{T},
    initial_hidden::AbstractVector{T},
    input_weights::AbstractMatrix{T},
    recurrent_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T}
)::Nothing where {T<:AbstractFloat}
    D, L = size(inputs)
    H = length(initial_hidden)
    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    size(destination) == (H, L + 1) || throw(DimensionMismatch("Invalid destination dimensions"))
    size(input_weights) == (H, D) || throw(DimensionMismatch("Invalid input weight dimensions"))
    size(recurrent_weights) == (H, H) || throw(DimensionMismatch("Invalid recurrent weight dimensions"))
    length(hidden_bias) == H || throw(DimensionMismatch("Invalid hidden bias dimensions"))
    Base.require_one_based_indexing(
        destination,
        inputs,
        initial_hidden,
        input_weights,
        recurrent_weights,
        hidden_bias
    )
    # Require contiguous elements within each column.
    stride(destination, 1) == 1 || throw(ArgumentError("Destination columns must be contiguous"))

    # Guarantee that successive columns do not overlap.
    stride(destination, 2) >= H || throw(ArgumentError("Invalid destination column stride"))
    kernel_require_no_alias(
        destination,
        (
        inputs,
        initial_hidden,
        input_weights,
        recurrent_weights,
        hidden_bias
        )
    )
    kernel_all_finite(inputs) || throw(ArgumentError("Nonfinite input sequence"))
    kernel_all_finite(initial_hidden) || throw(ArgumentError("Nonfinite initial hidden state"))
    kernel_all_finite(input_weights) || throw(ArgumentError("Nonfinite input weights"))
    kernel_all_finite(recurrent_weights) || throw(ArgumentError("Nonfinite recurrent weights"))
    kernel_all_finite(hidden_bias) || throw(ArgumentError("Nonfinite hidden bias"))

    # =============================================
    # MATHEMATICAL REFERENCE
    # =============================================
    # X      ∈ ℝᴰˣᴸ
    # h₀     ∈ ℝᴴ
    # Wₓₕ    ∈ ℝᴴˣᴰ
    # Wₕₕ    ∈ ℝᴴˣᴴ
    # bₕ     ∈ ℝᴴ
    #
    # destination ∈ ℝᴴˣ⁽ᴸ⁺¹⁾
    #
    # hₜ = tanh(Wₓₕxₜ + Wₕₕhₜ₋₁ + bₕ)
    #
    # destination[:, 1]     = h₀
    # destination[:, t + 1] = hₜ
    # =============================================

    # Copy initial_hidden into the first column.
    destination[:, 1] = initial_hidden

    # Handle an empty sequence.
    L == 0 && return nothing

    # Obtain a view covering all destination columns except the initial hidden state.
    # Shape: H × L
    projection_column = @view destination[:, 2:end]

    # Calculate every input projection using one mul!.
    # U = WₓₕX
    mul!(projection_column, input_weights, inputs)

    for timestep in 1:L
        previous_hidden = @view destination[:, timestep]
        kernel_all_finite(previous_hidden) || throw(
            ArgumentError("Nonfinite previous hidden state at timestep $timestep")
        )
        dest_column = @view destination[:, timestep + 1]

        # Accumulate the recurrent transformation into the existing input projection.
        mul!(dest_column, recurrent_weights, previous_hidden, one(T), one(T))

        # Add the bias and apply tanh using fused broadcast.
        dest_column .= tanh.(dest_column .+ hidden_bias)
    end
    return nothing
end