function rnn_sequence_backward(
    inputs::AbstractMatrix{T},
    hidden_state_history::AbstractMatrix{T},
    input_weights::AbstractMatrix{T},
    recurrent_weights::AbstractMatrix{T},
    hidden_gradients::AbstractMatrix{T}
)::NamedTuple where {T<:AbstractFloat}
    D, L = size(inputs)
    H = size(hidden_state_history, 1)
    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    size(hidden_state_history) == (H, L + 1) || throw(DimensionMismatch("Invalid hidden state history dimensions"))
    size(input_weights) == (H, D) || throw(DimensionMismatch("Invalid input weight dimensions"))
    Base.require_one_based_indexing(
        inputs,
        hidden_state_history,
        input_weights,
        recurrent_weights,
        hidden_gradients
    )
    kernel_all_finite(input_weights) || throw(ArgumentError("Nonfinite input weights"))

    # =============================================
    # MATHEMATICAL REFERENCE
    # =============================================
    #
    # ∂ℒ/∂X    = WₓₕᵀΔ
    # ∂ℒ/∂Wₓₕ  = ΔXᵀ
    # ∂ℒ/∂Wₕₕ  = ΔH_prevᵀ
    # ∂ℒ/∂bₕ   = Σδₜ
    # ∂ℒ/∂h₀   = g₀ + r₀
    # =============================================

    # Calculate temporal hidden-state gradients.
    (; delta_history, initial_hidden_grads) =
        rnn_sequence_hidden_gradients(
            hidden_state_history,
            recurrent_weights,
            hidden_gradients
        )

    # Calculate the shared parameter gradients.
    (; input_weight_grads, recurrent_weight_grads, hidden_bias_grads) =
        rnn_sequence_parameter_gradients(
            inputs,
            hidden_state_history,
            delta_history
        )

    # Calculate the input gradients.
    #
    # ∂ℒ/∂X = WₓₕᵀΔ
    input_grads = input_weights' * delta_history

    return (
        ;
        input_grads,
        initial_hidden_grads,
        input_weight_grads,
        recurrent_weight_grads,
        hidden_bias_grads,
        delta_history
    )
end

function rnn_sequence_backward!(
    workspace::RNNBackwardWorkspace{T},
    inputs::AbstractMatrix{T},
    hidden_state_history::AbstractMatrix{T},
    input_weights::AbstractMatrix{T},
    recurrent_weights::AbstractMatrix{T},
    hidden_gradients::AbstractMatrix{T}
)::Nothing where {T<:AbstractFloat}
    D = workspace.input_dim
    H = workspace.hidden_dim
    L = workspace.sequence_length
    D > 0 || throw(ArgumentError("Invalid input dimension"))
    H > 0 || throw(ArgumentError("Invalid hidden dimension"))
    L >= 0 || throw(ArgumentError("Invalid sequence length"))

    # Validate external dimensions.
    size(inputs) == (D, L) || throw(DimensionMismatch("Invalid input dimensions"))
    size(hidden_state_history) == (H, L + 1) || throw(DimensionMismatch("Invalid hidden state history dimensions"))
    size(input_weights) == (H, D) || throw(DimensionMismatch("Invalid input weight dimensions"))
    size(recurrent_weights) == (H, H) || throw(DimensionMismatch("Invalid recurrent weight dimensions"))
    size(hidden_gradients) == (H, L + 1) || throw(DimensionMismatch("Invalid hidden gradient dimensions"))

    # Validate all six workspace buffers.
    size(workspace.delta_history) == (H, L) || throw(DimensionMismatch("Invalid workspace delta dimensions"))
    size(workspace.input_grads) == (D, L) || throw(DimensionMismatch("Invalid workspace input gradient dimensions"))
    length(workspace.initial_hidden_grads) == H || throw(DimensionMismatch("Invalid workspace initial gradient dimensions"))
    size(workspace.input_weight_grads) == (H, D) || throw(DimensionMismatch("Invalid workspace input weight gradient dimensions"))
    size(workspace.recurrent_weight_grads) == (H, H) || throw(DimensionMismatch("Invalid workspace recurrent weight gradient dimensions"))
    length(workspace.hidden_bias_grads) == H || throw(DimensionMismatch("Invalid workspace bias gradient dimensions"))

    arguments = (
        inputs,
        hidden_state_history,
        input_weights,
        recurrent_weights,
        hidden_gradients
    )

    destinations = (
        workspace.delta_history,
        workspace.input_grads,
        workspace.initial_hidden_grads,
        workspace.input_weight_grads,
        workspace.recurrent_weight_grads,
        workspace.hidden_bias_grads
    )

    Base.require_one_based_indexing(arguments...)
    kernel_require_pairwise_no_alias(destinations)
    kernel_require_no_alias_between(destinations, arguments)

    # The temporal recurrence validates the history,
    # recurrent weights and upstream gradients.
    #
    # Validate the remaining external arguments
    # before any workspace mutation.

    kernel_all_finite(inputs) || throw(ArgumentError("Nonfinite inputs"))
    kernel_all_finite(input_weights) || throw(ArgumentError("Nonfinite input weights"))

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # ∂ℒ/∂X    = WₓₕᵀΔ
    # ∂ℒ/∂Wₓₕ  = ΔXᵀ
    # ∂ℒ/∂Wₕₕ  = ΔH_prevᵀ
    # ∂ℒ/∂bₕ   = Σδₜ
    # ∂ℒ/∂h₀   = g₀ + r₀
    # =============================================

    # Calculate temporal gradients using our preallocated temporal recurrence function.
    rnn_sequence_hidden_gradients!(
        workspace,
        hidden_state_history,
        recurrent_weights,
        hidden_gradients
    )

    # Calculate shared parameter gradients using our preallocated parameter gradient function.
    rnn_sequence_parameter_gradients!(
        workspace,
        inputs,
        hidden_state_history
    )

    # Calculate input gradients directly into workspace.input_grads using mul!.
    mul!(workspace.input_grads, input_weights', workspace.delta_history)
    return nothing
end