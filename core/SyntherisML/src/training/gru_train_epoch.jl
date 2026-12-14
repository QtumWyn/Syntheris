function _validate_gru_train_epoch(
    workspace::GRUTrainingWorkspace{T},
    parameters::NamedTuple,
    corpus::AbstractVector{I},
    initial_hidden::AbstractVector{T}
)::Int where {
    T<:AbstractFloat,
    I<:Integer
}
    Base.require_one_based_indexing(corpus)
    L = workspace.sequence_length
    V = workspace.vocabulary_size
    sequence_count = rnn_corpus_sequence_count(length(corpus), L)
    sequence_count > 0 || throw(ArgumentError("Corpus contains no complete training sequences"))
    first_sequence = rnn_corpus_sequence(corpus, L, 1)
    _validate_gru_train_step(
        workspace,
        parameters,
        first_sequence.tokens,
        first_sequence.targets,
        initial_hidden
    )

    forward_buffers = _gru_language_forward_buffers(workspace.forward_workspace)
    backward_buffers = _gru_language_backward_buffers(workspace.backward_workspace)
    parameter_buffers = _gru_language_parameter_arrays(parameters)

    # Check the entire corpus, not only the first sequence,
    # for storage overlap.

    kernel_require_no_alias_between(forward_buffers, (corpus,))
    kernel_require_no_alias_between(backward_buffers, (corpus,))
    kernel_require_no_alias_between(parameter_buffers, (corpus,))

    # Validate all prediction pairs that will be trained.
    last_index = sequence_count * L + 1
    @inbounds for i in 1:last_index
        0 <= corpus[i] < V || throw(ArgumentError("Corpus token outside vocabulary"))
    end
    return sequence_count
end

@noinline function _gru_train_corpus_sequence!(
    workspace::GRUTrainingWorkspace{T},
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
    # STAGE 1: SEQUENCE RETRIEVAL
    #
    # Borrow the input tokens and shifted targets
    # using our existing corpus utility.
    # =============================================
    (; tokens, targets) = rnn_corpus_sequence(corpus, workspace.sequence_length, sequence_index)

    # =============================================
    # STAGE 2: TRAINING
    #
    # Execute and return gru_train_step!().
    # =============================================
    gru_train_step!(
        workspace,
        parameters,
        tokens,
        targets,
        initial_hidden;
        learning_rate=learning_rate,
        max_norm=max_norm
    )
end

function gru_train_epoch!(
    workspace::GRUTrainingWorkspace{T},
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

    count = _validate_gru_train_epoch(workspace, parameters, corpus, initial_hidden)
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
        # Train on the current corpus sequence.
        result = _gru_train_corpus_sequence!(
            workspace,
            parameters,
            corpus,
            initial_hidden,
            sequence_index,
            rate,
            threshold
        )

        # Accumulate the returned sequence loss.
        loss_sum += result.loss

        # Accumulate the pre-clipping gradient norm.
        gradient_norm_sum += result.gradient_norm

        # Update the maximum observed gradient norm.
        maximum_gradient_norm = max(maximum_gradient_norm, result.gradient_norm)

        # Increment clipped_steps if clipping occurred.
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