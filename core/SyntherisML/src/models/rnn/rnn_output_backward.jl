function _validate_rnn_output_backward(
    hidden_state_history::AbstractMatrix{T},
    output_weights::AbstractMatrix{T},
    logit_grads::AbstractMatrix{T}
)::NTuple{3, Int} where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported model precision"))
    Base.require_one_based_indexing(
        hidden_state_history,
        output_weights,
        logit_grads
    )
    H, columns = size(hidden_state_history)
    V, L = size(logit_grads)
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    V > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    columns == L + 1 || throw(DimensionMismatch("Invalid hidden history length"))
    size(output_weights) == (V, H) || throw(DimensionMismatch("Invalid output weight dimensions"))
    kernel_foreach((hidden_state_history, output_weights, logit_grads)) do buffer
        kernel_all_finite(buffer) || throw(ArgumentError("Backward inputs must be finite"))
    end
    return V, H, L
end

function rnn_output_backward(
    hidden_state_history::AbstractMatrix{T},
    output_weights::AbstractMatrix{T},
    logit_grads::AbstractMatrix{T}
)::NamedTuple where {T<:AbstractFloat}
    V, H, L = _validate_rnn_output_backward(hidden_state_history, output_weights, logit_grads)

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # S = hidden_state_history[:, 2:end]
    #
    # ∇Wₕᵧ = G × Sᵀ
    #
    # ∇bᵧ = Σₜ G[:, t]
    #
    # ∇S = Wₕᵧᵀ × G
    #
    # =============================================

    # Create a view of the hidden states, excluding the initial hidden state.
    S = @view hidden_state_history[:, 2:end]

    # Calculate output_weight_grads.
    output_weight_grads = logit_grads * S'

    # Calculate output_bias_grads by summing across the timestep dimension. Return a vector, not a V × 1 matrix.
    output_bias_grads = vec(sum(logit_grads; dims=2))
    hidden_gradients = zeros(T, H, L + 1)

    # Calculate the direct hidden-state gradients. Store the result in columns 2:end of hidden_gradients.
    hidden_gradients[:, 2:end] = output_weights' * logit_grads

    return (;
        output_weight_grads,
        output_bias_grads,
        hidden_gradients
    )
end

function rnn_output_backward!(
    output_weight_grads::StridedMatrix{T},
    output_bias_grads::StridedVector{T},
    hidden_gradients::StridedMatrix{T},
    hidden_state_history::AbstractMatrix{T},
    output_weights::AbstractMatrix{T},
    logit_grads::AbstractMatrix{T}
)::Nothing where {T<:AbstractFloat}
    V, H, L = _validate_rnn_output_backward(hidden_state_history, output_weights, logit_grads)
    Base.require_one_based_indexing(output_weight_grads, output_bias_grads, hidden_gradients)
    size(output_weight_grads) == (V, H) || throw(DimensionMismatch("Invalid output weight gradients"))
    length(output_bias_grads) == V || throw(DimensionMismatch("Invalid output bias gradients"))
    size(hidden_gradients) == (H, L + 1) || throw(DimensionMismatch("Invalid hidden gradients"))
    destinations = (output_weight_grads, output_bias_grads, hidden_gradients)
    sources = (hidden_state_history, output_weights, logit_grads)
    kernel_require_pairwise_no_alias(destinations)
    kernel_require_no_alias_between(destinations, sources)

    # Empty sequence handling.
    if L == 0
        fill!(output_weight_grads, zero(T))
        fill!(output_bias_grads, zero(T))
        fill!(hidden_gradients, zero(T))
        return nothing
    end

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # ∇Wₕᵧ ← G × Sᵀ
    #
    # ∇bᵧ ← Σₜ G[:, t]
    #
    # ∇S ← Wₕᵧᵀ × G
    #
    # =============================================

    # Create a view of hidden_state_history
    # excluding its first column.
    S = @view hidden_state_history[:, 2:end]

    # Calculate output_weight_grads using mul!().
    mul!(output_weight_grads, logit_grads, S')

    # Reset bias gradient storage before accumulation.
    fill!(output_bias_grads, zero(T))

    @inbounds for timestep in 1:L
        for v in 1:V
            # Accumulate the output bias gradient.
            output_bias_grads[v] += logit_grads[v, timestep]
        end
    end

    # Reset the initial state's direct gradient.
    fill!(@view(hidden_gradients[:, 1]), zero(T))

    # Calculate the direct hidden gradients into that view using mul!().
    hidden_destination = @view hidden_gradients[:, 2:end]
    mul!(hidden_destination, output_weights', logit_grads)
    return nothing
end