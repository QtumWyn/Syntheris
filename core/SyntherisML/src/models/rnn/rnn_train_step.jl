function _validate_rnn_train_step(
    workspace::RNNTrainingWorkspace{T},
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    targets::AbstractVector{J},
    initial_hidden::AbstractVector{T}
)::Nothing where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer
}
    V, D, H, L = _validate_rnn_language_forward(parameters, tokens, initial_hidden)
    L > 0 || throw(ArgumentError("Training sequence must be nonempty"))

    (
        workspace.vocab_size == V &&
        workspace.embedding_dim == D &&
        workspace.hidden_dim == H &&
        workspace.sequence_length == L
    ) || throw(DimensionMismatch("Incompatible training workspace"))
    Base.require_one_based_indexing(targets)
    length(targets) == L || throw(DimensionMismatch("Invalid target sequence length"))
    for target in targets
        0 <= target < V || throw(ArgumentError("Target token outside vocabulary"))
    end
    backward = workspace.backward_workspace
    (
        backward.input_dim == D &&
        backward.hidden_dim == H &&
        backward.sequence_length == L
    ) || throw(DimensionMismatch("Incompatible backward workspace"))

    buffers = (
        workspace.inputs,
        workspace.hidden_state_history,
        workspace.logits,
        workspace.logit_grads,
        workspace.embedding_grads,
        workspace.output_weight_grads,
        workspace.output_bias_grads,
        workspace.hidden_gradients,
        backward.delta_history,
        backward.input_grads,
        backward.initial_hidden_grads,
        backward.input_weight_grads,
        backward.recurrent_weight_grads,
        backward.hidden_bias_grads
    )

    expected_shapes = (
        (D, L),
        (H, L + 1),
        (V, L),
        (V, L),
        (D, V),
        (V, H),
        (V,),
        (H, L + 1),
        (H, L),
        (D, L),
        (H,),
        (H, D),
        (H, H),
        (H,)
    )

    map(size, buffers) == expected_shapes || throw(DimensionMismatch("Invalid training buffer dimensions"))
    parameter_buffers = values(parameters)
    kernel_foreach(parameter_buffers) do parameter
        parameter isa Array{T} || throw(ArgumentError("Training requires dense parameter arrays"))
    end

    external_inputs = (tokens, targets, initial_hidden)
    kernel_require_pairwise_no_alias(buffers)
    kernel_require_pairwise_no_alias(parameter_buffers)
    kernel_require_no_alias_between(buffers, (parameter_buffers..., external_inputs...))
    kernel_require_no_alias_between(parameter_buffers, external_inputs)

    return nothing
end

@inline function _rnn_sgd_require_finite(
    ::Tuple{},
    ::Tuple{},
    learning_rate::T
)::Nothing where {T<:AbstractFloat}
    return nothing
end

@inline function _rnn_sgd_require_finite(
    parameters::Tuple,
    gradients::Tuple,
    learning_rate::T
)::Nothing where {T<:AbstractFloat}
    parameter = first(parameters)
    gradient = first(gradients)
    valid = true
    @inbounds @simd for i in eachindex(parameter, gradient)
        candidate = fma(-learning_rate, gradient[i], parameter[i])
        valid &= isfinite(candidate)
    end
    valid || throw(ArgumentError("SGD update would produce nonfinite parameters"))
    _rnn_sgd_require_finite(Base.tail(parameters), Base.tail(gradients), learning_rate)
    return nothing
end

@inline function _rnn_sgd_update!(
    ::Tuple{},
    ::Tuple{},
    learning_rate::T
)::Nothing where {T<:AbstractFloat}
    return nothing
end

@inline function _rnn_sgd_update!(
    parameters::Tuple,
    gradients::Tuple,
    learning_rate::T
)::Nothing where {T<:AbstractFloat}
    parameter = first(parameters)
    gradient = first(gradients)
    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # θᵢ ← θᵢ - ηgᵢ
    #
    # =============================================
    @inbounds @simd for i in eachindex(parameter, gradient)
        # Update parameter[i] using learning_rate
        # and gradient[i].
        #
        # Use fma() as in our numerical safety helper.
        parameter[i] = fma(-learning_rate, gradient[i], parameter[i])
    end

    _rnn_sgd_update!(Base.tail(parameters), Base.tail(gradients), learning_rate)
    return nothing
end

function rnn_train_step!(
    workspace::RNNTrainingWorkspace{T},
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

    _validate_rnn_train_step(
        workspace,
        parameters,
        tokens,
        targets,
        initial_hidden
    )

    # =============================================
    # STAGE 1: FORWARD PROPAGATION
    # =============================================

    # Call rnn_language_forward!() using the workspace's forward buffers.
    rnn_language_forward!(
        workspace.inputs,
        workspace.hidden_state_history,
        workspace.logits,
        parameters,
        tokens,
        initial_hidden
    )

    # =============================================
    # STAGE 2: LOSS AND LOGIT GRADIENTS
    # =============================================

    # Call rnn_language_loss!().
    loss = rnn_language_loss!(workspace.logit_grads, workspace.logits, targets)
    isfinite(loss) || throw(ArgumentError("Training loss must be finite"))

    # =============================================
    # STAGE 3: BACKWARD PROPAGATION
    # =============================================

    # Call rnn_language_backward!() using the appropriate workspace buffers.
    rnn_language_backward!(
        workspace.backward_workspace,
        workspace.embedding_grads,
        workspace.output_weight_grads,
        workspace.output_bias_grads,
        workspace.hidden_gradients,
        parameters,
        tokens,
        workspace.inputs,
        workspace.hidden_state_history,
        workspace.logit_grads
    )
    # =============================================
    # STAGE 4: GLOBAL GRADIENT CLIPPING
    # =============================================


    # Retrieve the six trainable parameter gradients using rnn_parameter_gradients().
    gradients = rnn_parameter_gradients(workspace)

    # Clip values(gradients) using threshold.
    gradient_norm = clip_global_gradients!(values(gradients), threshold)

    # =============================================
    # STAGE 5: PARAMETER UPDATE
    # =============================================
    _rnn_sgd_require_finite(values(parameters), values(gradients), rate)

    # Execute _rnn_sgd_update!().
    _rnn_sgd_update!(values(parameters), values(gradients), rate)
    return (; loss, gradient_norm)
end