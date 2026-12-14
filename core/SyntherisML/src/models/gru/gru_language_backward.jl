function _validate_gru_language_backward(
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    targets::AbstractVector{J},
    inputs::AbstractMatrix{T},
    forward::NamedTuple,
    logits::AbstractMatrix{T}
)::NTuple{4,Int} where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer
}
    keys(forward) == (
        :reset_gate_history,
        :update_gate_history,
        :candidate_hidden_history,
        :hidden_state_history
    ) || throw(ArgumentError("Invalid GRU forward history keys"))

    states = forward.hidden_state_history
    states isa AbstractMatrix{T} || throw(ArgumentError("Invalid hidden-state history"))

    Base.require_one_based_indexing(states, inputs, logits)

    size(states, 2) > 0 || throw(DimensionMismatch("Missing initial hidden state"))
    initial_hidden = @view states[:, 1]
    V, D, H, L = _validate_gru_language_forward(parameters, tokens, initial_hidden)

    size(inputs) == (D, L) || throw(DimensionMismatch("Invalid embedded inputs"))
    size(logits) == (V, L) || throw(DimensionMismatch("Invalid vocabulary logits"))
    _validate_rnn_language_loss(logits, targets)

    # Validate recurrent histories using an existing finite
    # H × L history as a validation-only gradient surrogate.
    #
    # Actual direct gradients have not yet been computed.
    _validate_gru_sequence_backward(
        inputs,
        forward,
        forward.candidate_hidden_history,
        parameters.gru
    )
    return V, D, H, L
end

@inline function _gru_language_backward_buffers(workspace::GRULanguageBackwardWorkspace)
    return (
        workspace.logit_grads,
        workspace.hidden_gradients,
        workspace.embedding_grads,
        workspace.output_weight_grads,
        workspace.output_bias_grads,
        _gru_sequence_backward_buffers(
                workspace.sequence_workspace
        )...
    )
end

function _validate_gru_language_backward_workspace(
    workspace::GRULanguageBackwardWorkspace{T},
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    targets::AbstractVector{J},
    inputs::AbstractMatrix{T},
    forward::NamedTuple,
    logits::AbstractMatrix{T}
)::Nothing where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer
}
    V, D, H, L = _validate_gru_language_backward(
        parameters,
        tokens,
        targets,
        inputs,
        forward,
        logits
    )

    (
        workspace.vocabulary_size == V &&
        workspace.embedding_dim == D &&
        workspace.hidden_dim == H &&
        workspace.sequence_length == L
    ) || throw(DimensionMismatch("Invalid language backward workspace"))

    size(workspace.logit_grads) == (V, L) || throw(DimensionMismatch("Invalid logit gradients"))
    size(workspace.hidden_gradients) == (H, L + 1) || throw(DimensionMismatch("Invalid hidden gradients"))
    size(workspace.embedding_grads) == (D, V) || throw(DimensionMismatch("Invalid embedding gradients"))
    size(workspace.output_weight_grads) == (V, H) || throw(DimensionMismatch("Invalid output weight gradients"))
    length(workspace.output_bias_grads) == V || throw(DimensionMismatch("Invalid output bias gradients"))

    # Validate nested workspace structure before mutation.
    _validate_gru_sequence_backward_workspace(
        workspace.sequence_workspace,
        inputs,
        forward,
        forward.candidate_hidden_history,
        parameters.gru
    )

    destinations = _gru_language_backward_buffers(workspace)
    sources = (
        parameters.embeddings,
        values(parameters.gru)...,
        parameters.output_weights,
        parameters.output_bias,

        tokens,
        targets,
        inputs,
        logits,
        values(forward)...
    )

    kernel_require_pairwise_no_alias(destinations)
    kernel_require_no_alias_between(destinations, sources)
    return nothing
end

function gru_language_backward(
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    targets::AbstractVector{J},
    inputs::AbstractMatrix{T},
    forward::NamedTuple,
    logits::AbstractMatrix{T}
)::NamedTuple where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer
}
    V, D, H, L = _validate_gru_language_backward(
        parameters,
        tokens,
        targets,
        inputs,
        forward,
        logits
    )

    # =============================================
    # STAGE 1: Cross-entropy differentiation.
    # Allocate logit_grads with dimensions V × L.
    # Calculate the loss and normalized logit
    # gradients using rnn_language_loss!().
    # =============================================
    logit_grads = Matrix{T}(undef, V, L)
    loss = rnn_language_loss!(logit_grads, logits, targets)

    # =============================================
    # STAGE 2: Output projection differentiation.
    # Calculate the output weight gradients,
    # output bias gradients, and direct hidden
    # gradients using rnn_output_backward().
    # Store the returned NamedTuple in output_result.
    # =============================================
    output_result = rnn_output_backward(
        forward.hidden_state_history,
        parameters.output_weights,
        logit_grads
    )

    # =============================================
    # STAGE 3: GRU backpropagation through time.
    # Borrow columns 2:end of the direct hidden
    # gradient history.
    # Execute gru_sequence_backward().
    # Store the result in recurrent_result.
    # =============================================
    direct_gradients = @view output_result.hidden_gradients[:, 2:end]
    recurrent_result = gru_sequence_backward(inputs, forward, direct_gradients, parameters.gru)

    # =============================================
    # STAGE 4: Embedding gradient accumulation.
    # Calculate embedding_grads from the recurrent
    # input gradient history and original tokens.
    # =============================================
    embedding_grads = rnn_embedding_backward(recurrent_result.input_grads, tokens, V)

    # =============================================
    # STAGE 5: Assemble the parameter gradients.
    # =============================================
    parameter_grads = (;
        embeddings = embedding_grads,
        gru = recurrent_result.parameter_grads,
        output_weights = output_result.output_weight_grads,
        output_bias = output_result.output_bias_grads
    )

    initial_hidden_grads = recurrent_result.initial_hidden_grads

    isfinite(loss) || throw(ArgumentError("Nonfinite language loss"))

    _gru_backward_require_finite((
        parameter_grads.embeddings,
        values(parameter_grads.gru)...,
        parameter_grads.output_weights,
        parameter_grads.output_bias,
        initial_hidden_grads
    ))

    return (;
        loss,
        parameter_grads,
        initial_hidden_grads
    )
end

function gru_language_backward!(
    workspace::GRULanguageBackwardWorkspace{T},
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    targets::AbstractVector{J},
    inputs::AbstractMatrix{T},
    forward::NamedTuple,
    logits::AbstractMatrix{T}
)::Float64 where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer
}
    _validate_gru_language_backward_workspace(
        workspace,
        parameters,
        tokens,
        targets,
        inputs,
        forward,
        logits
    )

    # =============================================
    # STAGE 1: Cross-entropy differentiation.
    #
    # Write normalized logit gradients directly
    # into workspace.logit_grads.
    #
    # Preserve the returned scalar loss.
    # =============================================
    loss = rnn_language_loss!(workspace.logit_grads, logits, targets)

    # =============================================
    # STAGE 2: Output projection differentiation.
    #
    # Write output parameter gradients and direct
    # hidden gradients into existing buffers.
    # =============================================
    rnn_output_backward!(
        workspace.output_weight_grads,
        workspace.output_bias_grads,
        workspace.hidden_gradients,
        forward.hidden_state_history,
        parameters.output_weights,
        workspace.logit_grads
    )

    # =============================================
    # STAGE 3: GRU backpropagation through time.
    #
    # Borrow the H × L direct gradient history.
    #
    # Execute our optimized recurrent backward
    # engine using the nested workspace.
    # =============================================
    direct_gradients = @view workspace.hidden_gradients[:, 2:end]
    gru_sequence_backward!(workspace.sequence_workspace, inputs, forward, direct_gradients, parameters.gru)

    # =============================================
    # STAGE 4: Embedding gradient accumulation.
    #
    # Scatter the recurrent input gradients into
    # workspace.embedding_grads.
    # =============================================
    rnn_embedding_backward!(workspace.embedding_grads, workspace.sequence_workspace.input_grads, tokens)

    isfinite(loss) || throw(ArgumentError("Nonfinite language loss"))
    _gru_backward_require_finite(_gru_language_backward_buffers(workspace))
    return loss
end

@inline function gru_language_parameter_grads(
    workspace::GRULanguageBackwardWorkspace
)::NamedTuple
    return (;
        embeddings = workspace.embedding_grads,
        gru = workspace.sequence_workspace.parameter_grads,
        output_weights = workspace.output_weight_grads,
        output_bias = workspace.output_bias_grads
    )
end