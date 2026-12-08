function _validate_rnn_train_epoch(
    workspace::RNNTrainingWorkspace{T},
    parameters::NamedTuple,
    corpus::AbstractVector{I},
    initial_hidden::AbstractVector{T}
)::Int where {
    T<:AbstractFloat,
    I<:Integer
}
    Base.require_one_based_indexing(corpus)
    L = workspace.sequence_length
    V = workspace.vocab_size
    count = rnn_corpus_sequence_count(length(corpus), L)
    count > 0 || throw(ArgumentError("Corpus contains no complete training sequences"))
    first_sequence = rnn_corpus_sequence(corpus, L, 1)
    _validate_rnn_train_step(
        workspace,
        parameters,
        first_sequence.tokens,
        first_sequence.targets,
        initial_hidden
    )

    backward = workspace.backward_workspace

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

    kernel_require_no_alias_between(buffers, (corpus,))
    kernel_require_no_alias_between(values(parameters), (corpus,))
    last_index = count * L + 1
    @inbounds for i in 1:last_index
        0 <= corpus[i] < V || throw(ArgumentError("Corpus token outside vocabulary"))
    end
    return count
end

@noinline function _rnn_train_corpus_sequence!(
    workspace::RNNTrainingWorkspace{T},
    parameters::NamedTuple,
    corpus::AbstractVector{I},
    initial_hidden::AbstractVector{T},
    sequence_index::Int,
    learning_rate::T,
    max_norm::Float64
)::NamedTuple where {
    T<:AbstractFloat,
    I<:Integer
}
    # =============================================
    # SEQUENCE RETRIEVAL
    # =============================================

    # Retrieve the appropriate corpus sequence.
    sequence = rnn_corpus_sequence(
        corpus,
        workspace.sequence_length,
        sequence_index
    )

    # =============================================
    # TRAINING
    # =============================================

    # Execute and return the result of rnn_train_step!().
    return rnn_train_step!(
        workspace,
        parameters,
        sequence.tokens,
        sequence.targets,
        initial_hidden;
        learning_rate=learning_rate,
        max_norm=max_norm
    )
end

function rnn_train_epoch!(
    workspace::RNNTrainingWorkspace{T},
    parameters::NamedTuple,
    corpus::AbstractVector{I},
    initial_hidden::AbstractVector{T};
    learning_rate::Real = 0.1,
    max_norm::Real = 5.0
)::NamedTuple where {
    T<:AbstractFloat,
    I<:Integer
}
    rate = T(learning_rate)
    threshold = Float64(max_norm)
    isfinite(rate) && rate > zero(T) || throw(ArgumentError("Learning rate must be positive and finite"))

    isfinite(threshold) && threshold > 0.0 || throw(ArgumentError("Clipping threshold must be positive and finite"))
    count = _validate_rnn_train_epoch(workspace, parameters, corpus, initial_hidden)
    L = workspace.sequence_length

    # =============================================
    # STATISTICAL ACCUMULATORS
    # =============================================
    loss_sum = 0.0
    gradient_norm_sum = 0.0
    maximum_gradient_norm = 0.0
    clipped_steps = 0

    # =============================================
    # CORPUS TRAINING
    # =============================================
    for sequence_index in 1:count
        # Train on the current sequence using _rnn_train_corpus_sequence!().
        result = _rnn_train_corpus_sequence!(
            workspace,
            parameters,
            corpus,
            initial_hidden,
            sequence_index,
            rate,
            threshold
        )

        # Accumulate the sequence loss.
        loss_sum += result.loss

        # Accumulate the pre-clipping gradient norm.
        gradient_norm_sum += result.gradient_norm

        # Update maximum_gradient_norm.
        maximum_gradient_norm = max(maximum_gradient_norm, result.gradient_norm)

        # Increment clipped_steps if the original
        # gradient norm exceeds threshold.
        clipped_steps += (result.gradient_norm > threshold)
    end

    # =============================================
    # EPOCH STATISTICS
    # =============================================

    # Calculate mean_loss.
    mean_loss = loss_sum / count

    # Calculate mean_gradient_norm.
    mean_gradient_norm = gradient_norm_sum / count

    # Calculate processed_pairs.
    processed_pairs = count * L

    # Calculate remaining_pairs.
    remaining_pairs = length(corpus) - 1 - processed_pairs
    return (;
        mean_loss,
        mean_gradient_norm,
        maximum_gradient_norm,
        clipped_steps,
        sequence_count = count,
        processed_pairs,
        remaining_pairs
    )
end