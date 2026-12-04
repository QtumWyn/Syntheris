function rnn_cell_backward(
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    hidden::AbstractVector{T},
    input_weights::AbstractMatrix{T},
    recurrent_weights::AbstractMatrix{T},
    hidden_gradient::AbstractVector{T}
)::NamedTuple where {T<:AbstractFloat}
    D = length(input)
    H = length(previous_hidden)
    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    length(hidden) == H || throw(DimensionMismatch("Invalid hidden state dimensions"))
    length(hidden_gradient) == H || throw(DimensionMismatch("Invalid hidden gradient dimensions"))
    size(input_weights) == (H, D) || throw(DimensionMismatch("Invalid input weight dimensions"))
    size(recurrent_weights) == (H, H) || throw(DimensionMismatch("Invalid recurrent weight dimensions"))
    arguments = (
        input,
        previous_hidden,
        hidden,
        input_weights,
        recurrent_weights,
        hidden_gradient
    )
    Base.require_one_based_indexing(arguments...)
    kernel_foreach(arguments) do argument
        kernel_all_finite(argument) || throw(
            ArgumentError("Nonfinite backward argument")
        )
    end
    all(h -> -one(T) <= h <= one(T), hidden) || throw(ArgumentError("Invalid tanh activation"))

    # =============================================
    # MATHEMATICAL REFERENCE
    # =============================================
    # xₜ       ∈ ℝᴰ
    # hₜ₋₁     ∈ ℝᴴ
    # hₜ       ∈ ℝᴴ
    # gₜ       ∈ ℝᴴ
    # δₜ       ∈ ℝᴴ
    # Wₓₕ      ∈ ℝᴴˣᴰ
    # Wₕₕ      ∈ ℝᴴˣᴴ
    # δₜ = gₜ ⊙ (1 - hₜ²)
    # ∂ℒ/∂xₜ   = Wₓₕᵀδₜ
    # ∂ℒ/∂hₜ₋₁ = Wₕₕᵀδₜ
    # ∂ℒ/∂Wₓₕ  = δₜxₜᵀ
    # ∂ℒ/∂Wₕₕ  = δₜhₜ₋₁ᵀ
    # ∂ℒ/∂bₕ   = δₜ
    # =============================================

    # Calculate the preactivation gradient.
    preactivation_gradient = hidden_gradient .* (one(T) .- hidden.^2)

    # Calculate the input gradient.
    input_grads = input_weights' * preactivation_gradient

    # Calculate the previous hidden-state gradient.
    previous_hidden_grads = recurrent_weights' * preactivation_gradient

    # Calculate the input weight gradient.
    input_weight_grads = preactivation_gradient * input'

    # Calculate the recurrent weight gradient.
    recurrent_weight_grads = preactivation_gradient * previous_hidden'

    # Calculate the hidden bias gradient.
    hidden_bias_grads = preactivation_gradient
    return (
        input_grads=input_grads,
        previous_hidden_grads=previous_hidden_grads,
        input_weight_grads=input_weight_grads,
        recurrent_weight_grads=recurrent_weight_grads,
        hidden_bias_grads=hidden_bias_grads
    )
end