function rnn_sequence_parameter_gradients(
    inputs::AbstractMatrix{T},
    hidden_state_history::AbstractMatrix{T},
    delta_history::AbstractMatrix{T}
)::NamedTuple where {T<:AbstractFloat}
    D, L = size(inputs)
    H = size(hidden_state_history, 1)
    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    size(hidden_state_history) == (H, L + 1) || throw(DimensionMismatch("Invalid hidden state history dimensions"))
    size(delta_history) == (H, L) || throw(DimensionMismatch("Invalid delta history dimensions"))
    arguments = (
        inputs,
        hidden_state_history,
        delta_history
    )
    Base.require_one_based_indexing(arguments...)
    kernel_foreach(arguments) do argument
        kernel_all_finite(argument) || throw(ArgumentError("Nonfinite gradient argument"))
    end

    # =============================================
    # MATHEMATICAL REFERENCE
    # =============================================
    #
    # X      ∈ ℝᴰˣᴸ
    # Δ      ∈ ℝᴴˣᴸ
    # H_prev ∈ ℝᴴˣᴸ
    #
    # ∂ℒ/∂Wₓₕ = ΔXᵀ
    # ∂ℒ/∂Wₕₕ = ΔH_prevᵀ
    # ∂ℒ/∂bₕ  = Σδₜ
    # =============================================

    # Obtain a view containing the previous hiddenstates for all timesteps.
    previous_hidden_states = @view hidden_state_history[:, 1:L]

    # Calculate the recurrent weight gradients.
    input_weight_grads = delta_history * inputs'

    # Calculate the input weight gradients.
    recurrent_weight_grads = delta_history * previous_hidden_states'

    # Calculate the hidden bias gradients.
    hidden_bias_grads = vec(sum(delta_history; dims=2))
    return (
        input_weight_grads=input_weight_grads,
        recurrent_weight_grads=recurrent_weight_grads,
        hidden_bias_grads=hidden_bias_grads
    )
end

function rnn_sequence_parameter_gradients!(
    workspace::RNNBackwardWorkspace{T},
    inputs::AbstractMatrix{T},
    hidden_state_history::AbstractMatrix{T}
)::Nothing where {T<:AbstractFloat}
    D = workspace.input_dim
    H = workspace.hidden_dim
    L = workspace.sequence_length
    D > 0 || throw(ArgumentError("Invalid input dimension"))
    H > 0 || throw(ArgumentError("Invalid hidden dimension"))
    L >= 0 || throw(ArgumentError("Invalid sequence length"))
    size(inputs) == (D, L) || throw(DimensionMismatch("Invalid input dimensions"))
    size(hidden_state_history) == (H, L + 1) || throw(DimensionMismatch("Invalid hidden state history dimensions"))
    delta_history = workspace.delta_history
    size(delta_history) == (H, L) || throw(DimensionMismatch("Invalid delta history dimensions"))
    input_weight_grads = workspace.input_weight_grads
    recurrent_weight_grads = workspace.recurrent_weight_grads
    hidden_bias_grads = workspace.hidden_bias_grads
    size(input_weight_grads) == (H, D) || throw(DimensionMismatch("Invalid input weight gradient dimensions"))
    size(recurrent_weight_grads) == (H, H) || throw(DimensionMismatch("Invalid recurrent weight gradient dimensions"))
    length(hidden_bias_grads) == H || throw(DimensionMismatch("Invalid bias gradient dimensions"))
    arguments = (
        inputs,
        hidden_state_history,
        delta_history
    )
    destinations = (
        input_weight_grads,
        recurrent_weight_grads,
        hidden_bias_grads
    )

    Base.require_one_based_indexing(arguments...)
    kernel_require_pairwise_no_alias(destinations)
    kernel_require_no_alias_between(destinations, arguments)
    kernel_require_no_alias_between(
        destinations,
        (workspace.input_grads, workspace.initial_hidden_grads)
    )
    kernel_foreach(arguments) do argument
        kernel_all_finite(argument) || throw(ArgumentError("Nonfinite gradient argument"))
    end

    # =============================================
    # MATHEMATICAL REFERENCE
    # =============================================
    #
    # ∂ℒ/∂Wₓₕ = ΔXᵀ
    # ∂ℒ/∂Wₕₕ = ΔH_prevᵀ
    # ∂ℒ/∂bₕ  = Σδₜ
    # =============================================


    # Obtain a view of all previous hidden states.
    previous_hidden_states = @view hidden_state_history[:, 1:L]

    # Calculate input weight gradients using mul!.
    mul!(input_weight_grads, delta_history, inputs')

    # Calculate recurrent weight gradients using mul!.
    mul!(recurrent_weight_grads, delta_history, previous_hidden_states')


    # Reset the hidden bias gradient buffer.
    fill!(hidden_bias_grads, zero(T))

    # Accumulate every timestep's bias contribution.
    #
    # Traverse columns in the outer loop and
    # hidden neurons in the inner loop.
    @inbounds for timestep in 1:L
        for neuron in 1:H
            hidden_bias_grads[neuron] += delta_history[neuron, timestep]
        end
    end
    return nothing
end
