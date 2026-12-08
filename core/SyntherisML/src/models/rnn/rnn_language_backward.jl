function _validate_rnn_language_backward(
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    inputs::AbstractMatrix{T},
    hidden_state_history::AbstractMatrix{T},
    logit_grads::AbstractMatrix{T}
)::NTuple{4, Int} where {
    T<:AbstractFloat,
    I<:Integer
}
    Base.require_one_based_indexing(inputs, hidden_state_history, logit_grads)
    size(hidden_state_history, 2) > 0 || throw(DimensionMismatch("Missing initial hidden state"))
    initial_hidden = @view hidden_state_history[:, 1]
    V, D, H, L = _validate_rnn_language_forward(parameters, tokens, initial_hidden)
    size(inputs) == (D, L) || throw(DimensionMismatch("Invalid embedded inputs"))
    size(hidden_state_history) == (H, L + 1) || throw(DimensionMismatch("Invalid hidden state history"))
    size(logit_grads) == (V, L) || throw(DimensionMismatch("Invalid logit gradients"))

    kernel_foreach((inputs, hidden_state_history, logit_grads)) do buffer
        kernel_all_finite(buffer) || throw(ArgumentError("Backward inputs must be finite"))
    end

    # Validate tanh activations. The initial hidden state is not constrained.
    @inbounds for timestep in 2:(L + 1)
        for neuron in 1:H
            value = hidden_state_history[neuron, timestep]
            -one(T) <= value <= one(T) || throw(ArgumentError("Hidden activation outside tanh range"))
        end
    end
    return V, D, H, L
end

function rnn_language_backward(
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    inputs::AbstractMatrix{T},
    hidden_state_history::AbstractMatrix{T},
    logit_grads::AbstractMatrix{T}
)::NamedTuple where {
    T<:AbstractFloat,
    I<:Integer
}
    V, D, H, L = _validate_rnn_language_backward(
        parameters,
        tokens,
        inputs,
        hidden_state_history,
        logit_grads
    )
    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # G → OutputBackward → ∇Wₕᵧ, ∇bᵧ, ∇H
    #
    # ∇H → BPTT → ∇Wₓₕ, ∇Wₕₕ, ∇bₕ, ∇X
    #
    # ∇X → EmbeddingBackward → ∇E
    #
    # =============================================

    # Calculate the output projection gradients. Store the returned named tuple in output_result.
    output_result = rnn_output_backward(hidden_state_history, parameters.output_weights, logit_grads)

    # Execute recurrent sequence backward using output_result.hidden_gradients. Store the result in recurrent_result.
    recurrent_result = rnn_sequence_backward(
        inputs,
        hidden_state_history,
        parameters.input_weights,
        parameters.recurrent_weights,
        output_result.hidden_gradients
    )

    # Calculate embedding_grads using recurrent_result.input_grads.
    embedding_grads = rnn_embedding_backward(recurrent_result.input_grads, tokens, V)
    return (;
        embedding_grads,
        input_weight_grads = recurrent_result.input_weight_grads,
        recurrent_weight_grads = recurrent_result.recurrent_weight_grads,
        hidden_bias_grads = recurrent_result.hidden_bias_grads,
        output_weight_grads = output_result.output_weight_grads,
        output_bias_grads = output_result.output_bias_grads,
        initial_hidden_grads = recurrent_result.initial_hidden_grads
    )
end

function rnn_language_backward!(
    workspace::RNNBackwardWorkspace{T},
    embedding_grads::StridedMatrix{T},
    output_weight_grads::StridedMatrix{T},
    output_bias_grads::StridedVector{T},
    hidden_gradients::StridedMatrix{T},
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    inputs::AbstractMatrix{T},
    hidden_state_history::AbstractMatrix{T},
    logit_grads::AbstractMatrix{T}
)::Nothing where {
    T<:AbstractFloat,
    I<:Integer
}
    V, D, H, L = _validate_rnn_language_backward(
        parameters,
        tokens,
        inputs,
        hidden_state_history,
        logit_grads
    )

    # Validate workspace dimensions.
    (
        workspace.input_dim == D &&
        workspace.hidden_dim == H &&
        workspace.sequence_length == L
    ) || throw(DimensionMismatch("Invalid recurrent backward workspace"))

    # Validate external destination dimensions.
    size(embedding_grads) == (D, V) || throw(DimensionMismatch("Invalid embedding gradients"))
    size(output_weight_grads) == (V, H) || throw(DimensionMismatch("Invalid output weight gradients"))
    length(output_bias_grads) == V || throw(DimensionMismatch("Invalid output bias gradients"))
    size(hidden_gradients) == (H, L + 1) || throw(DimensionMismatch("Invalid direct hidden gradients"))

    # Validate internal workspace buffers.
    size(workspace.delta_history) == (H, L) || throw(DimensionMismatch("Invalid delta history"))
    size(workspace.input_grads) == (D, L) || throw(DimensionMismatch("Invalid input gradients"))
    length(workspace.initial_hidden_grads) == H || throw(DimensionMismatch("Invalid initial hidden gradients"))
    size(workspace.input_weight_grads) == (H, D) || throw(DimensionMismatch("Invalid input weight gradients"))
    size(workspace.recurrent_weight_grads) == (H, H) || throw(DimensionMismatch("Invalid recurrent weight gradients"))
    length(workspace.hidden_bias_grads) == H || throw(DimensionMismatch("Invalid hidden bias gradients"))

    destinations = (
        embedding_grads,
        output_weight_grads,
        output_bias_grads,
        hidden_gradients,
        workspace.delta_history,
        workspace.input_grads,
        workspace.initial_hidden_grads,
        workspace.input_weight_grads,
        workspace.recurrent_weight_grads,
        workspace.hidden_bias_grads
    )

    sources = (
        values(parameters)...,
        tokens,
        inputs,
        hidden_state_history,
        logit_grads
    )
    Base.require_one_based_indexing(destinations...)
    kernel_require_pairwise_no_alias(destinations)
    kernel_require_no_alias_between(destinations, sources)

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # Stage 1: Output projection differentiation
    #
    # Stage 2: Backpropagation through time
    #
    # Stage 3: Embedding scatter accumulation
    #
    # =============================================

    # Calculate the output weight, output bias, and direct hidden gradients in place.
    rnn_output_backward!(
        output_weight_grads,
        output_bias_grads,
        hidden_gradients,
        hidden_state_history,
        parameters.output_weights,
        logit_grads
    )

    # Execute recurrent backward propagation using the existing workspace.
    rnn_sequence_backward!(
        workspace,
        inputs,
        hidden_state_history,
        parameters.input_weights,
        parameters.recurrent_weights,
        hidden_gradients
    )

    # Scatter workspace.input_grads into embedding_grads.
    rnn_embedding_backward!(embedding_grads, workspace.input_grads, tokens)
    return nothing
end