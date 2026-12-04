function rnn_sequence_hidden_gradients(
    hidden_state_history::AbstractMatrix{T},
    recurrent_weights::AbstractMatrix{T},
    hidden_gradients::AbstractMatrix{T}
)::NamedTuple where {T<:AbstractFloat}
    H, columns = size(hidden_state_history)
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    columns > 0 || throw(ArgumentError("History must contain an initial state"))
    L = columns - 1
    size(recurrent_weights) == (H, H) || throw(DimensionMismatch("Invalid recurrent weight dimensions"))
    size(hidden_gradients) == (H, L + 1) || throw(DimensionMismatch("Invalid hidden gradient dimensions"))
    arguments = (
        hidden_state_history,
        recurrent_weights,
        hidden_gradients
    )
    Base.require_one_based_indexing(arguments...)
    kernel_foreach(arguments) do argument
        kernel_all_finite(argument) || throw(
            ArgumentError("Nonfinite backward argument")
        )
    end

    activations = @view hidden_state_history[:, 2:end]
    all(h -> -one(T) <= h <= one(T), activations) || throw(ArgumentError("Invalid tanh activation"))

    # =============================================
    # MATHEMATICAL REFERENCE
    # =============================================
    #
    # gₜ = direct hidden-state gradient
    # rₜ = recurrent gradient from future states
    #
    # δₜ = (gₜ + rₜ) ⊙ (1 - hₜ²)
    #
    # rₜ₋₁ = Wₕₕᵀδₜ
    #
    # ∂ℒ/∂h₀ = g₀ + r₀
    # =============================================

    delta_history = Matrix{T}(undef, H, L)
    grad_carry = zeros(T, H)

    for timestep in L:-1:1
        hidden = @view hidden_state_history[:, timestep + 1]
        direct_gradient = @view hidden_gradients[:, timestep + 1]

        # Combine direct and recurrent gradients.
        total_hidden_gradient = direct_gradient + grad_carry

        # Apply the tanh activation derivative.
        delta_t = total_hidden_gradient .* (one(T) .- hidden.^2)

        # Store the resulting preactivation gradient in its corresponding history column.
        delta_history[:, timestep] = delta_t

        # Propagate the preactivation gradient backward through the recurrent weight matrix.
        # Update recurrent_gradient.
        grad_carry = recurrent_weights' * delta_t
    end

    # Combine the direct initial-state gradient with the remaining recurrent gradient.
    initial_hidden_grads = hidden_gradients[:, 1] + grad_carry
    return (
        delta_history=delta_history,
        initial_hidden_grads=initial_hidden_grads
    )
end

function rnn_sequence_hidden_gradients!(
    workspace::RNNBackwardWorkspace{T},
    hidden_state_history::AbstractMatrix{T},
    recurrent_weights::AbstractMatrix{T},
    hidden_gradients::AbstractMatrix{T}
)::Nothing where {T<:AbstractFloat}
    H = workspace.hidden_dim
    L = workspace.sequence_length
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    L >= 0 || throw(ArgumentError("Sequence length cannot be negative"))
    size(hidden_state_history) == (H, L + 1) || throw(DimensionMismatch("Invalid hidden state history dimensions"))
    size(recurrent_weights) == (H, H) || throw(DimensionMismatch("Invalid recurrent weight dimensions"))
    size(hidden_gradients) == (H, L + 1) || throw(DimensionMismatch("Invalid hidden gradient dimensions"))
    size(workspace.delta_history) == (H, L) || throw(DimensionMismatch("Invalid workspace delta dimensions"))
    length(workspace.initial_hidden_grads) == H || throw(DimensionMismatch("Invalid workspace carry dimensions"))
    arguments = (
        hidden_state_history,
        recurrent_weights,
        hidden_gradients
    )

    Base.require_one_based_indexing(arguments...)
    destinations = (workspace.delta_history, workspace.initial_hidden_grads)
    kernel_require_pairwise_no_alias(destinations)
    kernel_require_no_alias_between(destinations, arguments)
    kernel_foreach(arguments) do argument
        kernel_all_finite(argument) || throw(
            ArgumentError("Nonfinite backward argument")
        )
    end

    activations = @view hidden_state_history[:, 2:end]
    all(h -> -one(T) <= h <= one(T), activations) || throw(ArgumentError("Invalid tanh activation"))

    # =============================================
    # MATHEMATICAL REFERENCE
    # =============================================
    #
    # δₜ = (gₜ + rₜ) ⊙ (1 - hₜ²)
    #
    # rₜ₋₁ = Wₕₕᵀδₜ
    #
    # ∂ℒ/∂h₀ = g₀ + r₀
    # =============================================

    delta_history = workspace.delta_history
    grad_carry = workspace.initial_hidden_grads

    # Reset the gradient carry to zero.
    fill!(grad_carry, zero(T))

    for timestep in L:-1:1
        hidden = @view hidden_state_history[:, timestep + 1]
        direct_gradient = @view hidden_gradients[:, timestep + 1]

        # Obtain a view into the current delta column.
        delta_t = @view delta_history[:, timestep]

        # Fuse gradient addition and activation differentiation directly into delta_t.
        # δₜ = (gₜ + rₜ) ⊙ (1 - hₜ²)
        delta_t .= (direct_gradient .+ grad_carry) .* (one(T) .- hidden.^2)


        # Overwrite grad_carry with the recurrent gradient using mul!.
        # rₜ₋₁ = Wₕₕᵀδₜ
        mul!(grad_carry, recurrent_weights', delta_t)
    end

    direct_initial_gradient = @view hidden_gradients[:, 1]

    # Accumulate the direct initial-state gradient into grad_carry without allocating.
    grad_carry .+= direct_initial_gradient

    return nothing

end