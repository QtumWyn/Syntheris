@inline function _gru_language_parameter_arrays(parameters::NamedTuple)::Tuple
    return (
        parameters.embeddings,
        values(parameters.gru)...,
        parameters.output_weights,
        parameters.output_bias
    )
end

@inline function _gru_require_matching_shapes(::Tuple{}, ::Tuple{})::Nothing
    return nothing
end

@inline function _gru_require_matching_shapes(
    parameters::P,
    gradients::G
)::Nothing where {P<:Tuple,G<:Tuple}
    length(parameters) == length(gradients) || throw(DimensionMismatch("Incompatible gradient count"))
    size(first(parameters)) == size(first(gradients)) || throw(DimensionMismatch("Incompatible parameter gradients"))
    _gru_require_matching_shapes(Base.tail(parameters), Base.tail(gradients))
    return nothing
end

function _validate_gru_train_step(
    workspace::GRUTrainingWorkspace{T},
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    targets::AbstractVector{J},
    initial_hidden::AbstractVector{T}
)::Nothing where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer
}
    V, D, H, L = _validate_gru_language_forward(parameters, tokens, initial_hidden)

    (
        workspace.vocabulary_size == V &&
        workspace.embedding_dim == D &&
        workspace.hidden_dim == H &&
        workspace.sequence_length == L
    ) || throw(DimensionMismatch("Invalid GRU training workspace"))

    Base.require_one_based_indexing(targets)
    length(targets) == L || throw(DimensionMismatch("Invalid target sequence length"))

    for target in targets
        0 <= target < V || throw(ArgumentError("Target token outside vocabulary"))
    end

    forward = workspace.forward_workspace
    backward = workspace.backward_workspace
    _validate_gru_language_forward_workspace(forward, parameters, tokens, initial_hidden)

    (
        backward.vocabulary_size == V &&
        backward.embedding_dim == D &&
        backward.hidden_dim == H &&
        backward.sequence_length == L
    ) || throw(DimensionMismatch("Invalid language backward workspace"))

    size(backward.logit_grads) == (V, L) || throw(DimensionMismatch("Invalid logit gradients"))
    size(backward.hidden_gradients) == (H, L + 1) || throw(DimensionMismatch("Invalid hidden gradients"))
    size(backward.embedding_grads) == (D, V) || throw(DimensionMismatch("Invalid embedding gradients"))
    size(backward.output_weight_grads) == (V, H) || throw(DimensionMismatch("Invalid output weight gradients"))
    length(backward.output_bias_grads) == V || throw(DimensionMismatch("Invalid output bias gradients"))

    sequence = backward.sequence_workspace
    (
        sequence.input_dim == D &&
        sequence.hidden_dim == H &&
        sequence.sequence_length == L
    ) || throw(DimensionMismatch("Invalid GRU backward workspace"))

    for history in (
        sequence.reset_delta_history,
        sequence.update_delta_history,
        sequence.candidate_delta_history,
        sequence.reset_hidden_history
    )
        size(history) == (H, L) || throw(DimensionMismatch("Invalid delta history"))
    end

    size(sequence.input_grads) == (D, L) || throw(DimensionMismatch("Invalid input gradient buffer"))

    for buffer in (
        sequence.initial_hidden_grads,
        sequence.total_hidden_gradient,
        sequence.reset_hidden_grads
    )
        length(buffer) == H || throw(DimensionMismatch("Invalid recurrent scratch buffer"))
    end

    keys(sequence.parameter_grads) == keys(parameters.gru) || throw(ArgumentError("Invalid recurrent gradient keys"))

    _gru_validate_gradient_buffers(T, values(sequence.parameter_grads), values(parameters.gru))
    parameter_buffers = _gru_language_parameter_arrays(parameters)
    kernel_foreach(parameter_buffers) do parameter
        parameter isa Array{T} || throw(ArgumentError("Training requires dense parameter arrays"))
    end

    gradient_buffers = _gru_language_parameter_arrays(gru_language_parameter_grads(backward))
    _gru_require_matching_shapes(parameter_buffers, gradient_buffers)
    forward_buffers = _gru_language_forward_buffers(forward)
    backward_buffers = _gru_language_backward_buffers(backward)

    external_inputs = (tokens, targets, initial_hidden)
    # Validate storage independence within each group.
    kernel_require_pairwise_no_alias(forward_buffers)
    kernel_require_pairwise_no_alias(backward_buffers)
    kernel_require_pairwise_no_alias(parameter_buffers)

    # Validate independence between forward and backward.
    kernel_require_no_alias_between(forward_buffers, backward_buffers)

    # Validate workspace independence from parameters.
    kernel_require_no_alias_between(forward_buffers, parameter_buffers)
    kernel_require_no_alias_between(backward_buffers, parameter_buffers)

    # Validate workspace independence from external inputs.
    kernel_require_no_alias_between(forward_buffers, external_inputs)
    kernel_require_no_alias_between(backward_buffers, external_inputs)

    # Validate parameter independence from external inputs.
    kernel_require_no_alias_between(parameter_buffers, external_inputs)
    return nothing
end

function gru_train_step!(
    workspace::GRUTrainingWorkspace{T},
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    targets::AbstractVector{J},
    initial_hidden::AbstractVector{T};
    learning_rate::Real = 0.1,
    max_norm::Real = 5.0
)::NamedTuple where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer
}
    rate = T(learning_rate)
    threshold = Float64(max_norm)
    isfinite(rate) && rate > zero(T) || throw(ArgumentError("Learning rate must be positive and finite"))
    isfinite(threshold) && threshold > 0.0 || throw(ArgumentError("Clipping threshold must be positive and finite"))
    _validate_gru_train_step(workspace, parameters, tokens, targets, initial_hidden)
    forward = workspace.forward_workspace
    backward = workspace.backward_workspace

    # =============================================
    # STAGE 1: FORWARD PROPAGATION
    # =============================================
    # Execute the complete optimized GRU language-model forward pass.
    # =============================================
    gru_language_forward!(forward, parameters, tokens, initial_hidden)

    # =============================================
    # STAGE 2: BORROW FORWARD HISTORIES
    # =============================================
    # Retrieve our four recurrent activation histories without copying numerical storage.
    # =============================================
    histories = gru_language_forward_histories(forward)

    # =============================================
    # STAGE 3: COMPLETE DIFFERENTIATION
    # =============================================
    #
    # Execute gru_language_backward!().
    #
    # Preserve the returned scalar loss.
    # =============================================
    loss = gru_language_backward!(
        backward,
        parameters,
        tokens,
        targets,
        forward.inputs,
        histories,
        forward.logits
    )

    isfinite(loss) || throw(ArgumentError("Training loss must be finite"))

    # =============================================
    # STAGE 4: PARAMETER AND GRADIENT ENUMERATION
    # =============================================
    #
    # Borrow the complete gradient NamedTuple.
    #
    # Flatten both parameters and gradients into
    # corresponding tuples of twelve arrays.
    # =============================================
    parameter_grads = gru_language_parameter_grads(backward)
    parameter_arrays = _gru_language_parameter_arrays(parameters)
    gradient_arrays = _gru_language_parameter_arrays(parameter_grads)

    # =============================================
    # STAGE 5: GLOBAL GRADIENT CLIPPING
    # =============================================
    # Clip the complete gradient tuple in place.
    # =============================================
    gradient_norm = clip_global_gradients!(gradient_arrays, threshold)

    # =============================================
    # STAGE 6: NUMERICAL UPDATE PREFLIGHT
    # =============================================
    # Verify every prospective SGD result before
    # modifying any of the model parameters.
    # =============================================
    _rnn_sgd_require_finite(parameter_arrays, gradient_arrays, rate)

    # =============================================
    # STAGE 7: IN-PLACE PARAMETER ADAPTATION
    # =============================================
    # Execute the existing SGD update kernel.
    # =============================================
    _rnn_sgd_update!(parameter_arrays, gradient_arrays, rate)
    return (; loss, gradient_norm)
end