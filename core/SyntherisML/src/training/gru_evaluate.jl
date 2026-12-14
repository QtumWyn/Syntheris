function _validate_gru_evaluation(
    workspace::GRULanguageForwardWorkspace{T},
    parameters::NamedTuple,
    corpus::AbstractVector{I},
    initial_hidden::AbstractVector{T},
    tail_workspace::Union{
    Nothing,
    GRULanguageForwardWorkspace{T}
}
)::Int where {
    T<:AbstractFloat,
    I<:Integer
}
    Base.require_one_based_indexing(corpus)
    length(corpus) >= 2 || throw(ArgumentError("Evaluation requires at least one prediction pair"))
    V, D, H, N = _validate_gru_language_forward(parameters, corpus, initial_hidden)
    L = workspace.sequence_length

    (
        workspace.vocabulary_size == V &&
        workspace.embedding_dim == D &&
        workspace.hidden_dim == H &&
        L > 0
    ) || throw(DimensionMismatch("Incompatible evaluation workspace"))

    pair_count = N - 1
    full_count = pair_count ÷ L
    remaining = pair_count % L

    if full_count > 0
        tokens = @view corpus[1:L]
        _validate_gru_language_forward_workspace(workspace, parameters, tokens, initial_hidden)
        kernel_require_no_alias_between(_gru_language_forward_buffers(workspace), (corpus,))
    end

    if remaining > 0
        tail_workspace === nothing && throw(ArgumentError("Evaluation requires a tail workspace"))
        tail_workspace.sequence_length == remaining || throw(DimensionMismatch("Invalid tail workspace length"))
        start_index = full_count * L + 1
        tokens = @view corpus[start_index:(start_index + remaining - 1)]
        _validate_gru_language_forward_workspace(tail_workspace, parameters, tokens, initial_hidden)

        tail_buffers = _gru_language_forward_buffers(tail_workspace)
        kernel_require_no_alias_between(tail_buffers, (corpus,))

        if full_count > 0
            kernel_require_no_alias_between(_gru_language_forward_buffers(workspace), tail_buffers)
        end
    end
    return pair_count
end

@noinline function _gru_evaluate_sequence!(
    workspace::GRULanguageForwardWorkspace{T},
    parameters::NamedTuple,
    corpus::AbstractVector{I},
    initial_hidden::AbstractVector{T},
    start_index::Int
)::NamedTuple where {
    T<:AbstractFloat,
    I<:Integer
}
    L = workspace.sequence_length

    # =============================================
    # STAGE 1: CORPUS VIEWS
    # Calculate the final input index.
    # Borrow the input tokens and shifted targets.
    # =============================================
    end_index = start_index + L - 1
    input_tokens = @view corpus[start_index:end_index]
    target_tokens = @view corpus[(start_index + 1):(end_index + 1)]

    # =============================================
    # STAGE 2: FORWARD PROPAGATION
    #
    # Execute gru_language_forward!().
    # =============================================
    gru_language_forward!(
        workspace,
        parameters,
        input_tokens,
        initial_hidden
    )

    # =============================================
    # STAGE 3: LOSS CALCULATION
    #
    # Calculate mean cross-entropy using
    # the existing loss function.
    # =============================================
    loss = rnn_language_loss(
        workspace.logits,
        target_tokens
    )

    isfinite(loss) || throw(ArgumentError("Evaluation loss must be finite"))

    # =============================================
    # STAGE 4: PREDICTION ACCURACY
    # Reuse our existing RNN prediction-counting function.
    # =============================================
    correct_predictions = _rnn_correct_predictions(
        workspace.logits,
        target_tokens
    )

    return (; loss, correct_predictions)
end

function gru_evaluate_corpus!(
    workspace::GRULanguageForwardWorkspace{T},
    parameters::NamedTuple,
    corpus::AbstractVector{I},
    initial_hidden::AbstractVector{T};
    tail_workspace::Union{
        Nothing,
        GRULanguageForwardWorkspace{T}
    } = nothing
)::NamedTuple where {
    T<:AbstractFloat,
    I<:Integer
}
    pair_count = _validate_gru_evaluation(
        workspace,
        parameters,
        corpus,
        initial_hidden,
        tail_workspace
    )

    L = workspace.sequence_length
    loss_sum = 0.0
    correct_predictions = 0
    processed_pairs = 0
    sequence_count = 0

    # =============================================
    # CORPUS EVALUATION
    # =============================================

    for start_index in 1:L:pair_count
        # Determine the active sequence length.
        active_length = min(L, (pair_count - start_index + 1))

        # Select the main workspace or tail workspace.
        result = if active_length == L
            _gru_evaluate_sequence!(
                workspace,
                parameters,
                corpus,
                initial_hidden,
                start_index
            )
        else
            _gru_evaluate_sequence!(
                tail_workspace::GRULanguageForwardWorkspace{T},
                parameters,
                corpus,
                initial_hidden,
                start_index
            )
        end

        # Accumulate its length-weighted loss.
        loss_sum += active_length * result.loss

        # Accumulate correct predictions.
        correct_predictions += result.correct_predictions

        # Accumulate processed prediction pairs.
        processed_pairs += active_length

        # Increment the sequence count.
        sequence_count += 1
    end

    # =============================================
    # EVALUATION METRICS
    # =============================================

    # Mean loss.
    mean_loss = loss_sum / processed_pairs
    isfinite(mean_loss) || throw(ArgumentError("Mean evaluation loss must be finite"))

    # Perplexity.
    perplexity = exp(mean_loss)

    # Bits per byte.
    bits_per_byte = mean_loss / log(2.0)

    #  Accuracy.
    accuracy = correct_predictions / processed_pairs
    return (;
        mean_loss,
        perplexity,
        bits_per_byte,
        accuracy,
        correct_predictions,
        processed_pairs,
        sequence_count
    )
end