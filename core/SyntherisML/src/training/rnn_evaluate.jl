function _validate_rnn_evaluation(
    workspace::RNNTrainingWorkspace{T},
    parameters::NamedTuple,
    corpus::AbstractVector{I},
    initial_hidden::AbstractVector{T}
)::Int where {
    T<:AbstractFloat,
    I<:Integer
}
    length(corpus) >= 2 || throw(ArgumentError("Evaluation requires at least one prediction pair"))
    V, D, H, N = _validate_rnn_language_forward(parameters, corpus, initial_hidden)
    L = workspace.sequence_length
    (
        workspace.vocab_size == V &&
        workspace.embedding_dim == D &&
        workspace.hidden_dim == H &&
        L > 0
    ) || throw(DimensionMismatch("Incompatible evaluation workspace"))

    buffers = (
        workspace.inputs,
        workspace.hidden_state_history,
        workspace.logits
    )

    expected_shapes = (
        (D, L),
        (H, L + 1),
        (V, L)
    )

    map(size, buffers) == expected_shapes || throw(DimensionMismatch("Invalid evaluation buffer dimensions"))
    kernel_require_pairwise_no_alias(buffers)
    kernel_require_no_alias_between(buffers, (values(parameters)..., corpus, initial_hidden))
    return N - 1
end

function _rnn_correct_predictions(
    logits::AbstractMatrix{T},
    targets::AbstractVector{I}
)::Int where {
    T<:AbstractFloat,
    I<:Integer
}
    V, L = size(logits)
    correct_predictions = 0

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # ŷₜ = argmaxᵥ Zᵥₜ
    #
    # =============================================

    @inbounds for timestep in 1:L
        best_row = 1
        best_logit = logits[1, timestep]
        for row in 2:V
            # Retrieve the current logit.
            current_logit = logits[row, timestep]

            # If the current logit exceeds best_logit, update best_logit and best_row.
            if current_logit > best_logit
                best_logit = current_logit
                best_row = row
            end
        end

        # Convert best_row to a zero-based token ID.
        predicted_token = best_row - 1

        # Increment correct_predictions if the predicted token equals the target token.
        correct_predictions += (predicted_token == targets[timestep])
    end
    return correct_predictions
end

@noinline function _rnn_evaluate_sequence!(
    workspace::RNNTrainingWorkspace{T},
    parameters::NamedTuple,
    corpus::AbstractVector{I},
    initial_hidden::AbstractVector{T},
    start_index::Int,
    active_length::Int
)::NamedTuple where {
    T<:AbstractFloat,
    I<:Integer
}
    # =============================================
    # CORPUS VIEWS
    # =============================================
    # Calculate end_index.
    end_index = start_index + active_length - 1

    # Create the input token view.
    input_tokens = @view corpus[start_index:end_index]

    # Create the shifted target view.
    targets = @view corpus[(start_index + 1):(end_index + 1)]

    # =============================================
    # ACTIVE WORKSPACE VIEWS
    # =============================================
    inputs = @view workspace.inputs[:, 1:active_length]
    hidden_state_history = @view workspace.hidden_state_history[:, 1:(active_length + 1)]
    logits = @view workspace.logits[:, 1:active_length]

    # =============================================
    # FORWARD PROPAGATION
    # =============================================
    # Execute rnn_language_forward!() using our active workspace views.
    rnn_language_forward!(
        inputs,
        hidden_state_history,
        logits,
        parameters,
        input_tokens,
        initial_hidden
    )
    # =============================================
    # EVALUATION
    # =============================================

    # Calculate loss using rnn_language_loss().
    loss = rnn_language_loss(logits, targets)

    isfinite(loss) || throw(ArgumentError("Evaluation loss must be finite"))

    # Calculate correct_predictions using
    # _rnn_correct_predictions().
    correct_predictions = _rnn_correct_predictions(logits, targets)

    return (; loss, correct_predictions)
end

function rnn_evaluate_corpus!(
    workspace::RNNTrainingWorkspace{T},
    parameters::NamedTuple,
    corpus::AbstractVector{I},
    initial_hidden::AbstractVector{T}
)::NamedTuple where {
    T<:AbstractFloat,
    I<:Integer
}
    pair_count = _validate_rnn_evaluation(workspace, parameters, corpus, initial_hidden)
    L = workspace.sequence_length
    loss_sum = 0.0
    correct_predictions = 0
    processed_pairs = 0
    sequence_count = 0

    # =============================================
    # CORPUS EVALUATION
    # =============================================

    for start_index in 1:L:pair_count
        # Calculate active_length.
        # It must not exceed either L or the number of remaining prediction pairs.
        active_length = min(L, (pair_count - start_index + 1))

        # Execute _rnn_evaluate_sequence!().
        result = _rnn_evaluate_sequence!(
            workspace,
            parameters,
            corpus,
            initial_hidden,
            start_index,
            active_length
        )

        # Accumulate the sequence's total loss,
        # NOT merely its mean loss.
        loss_sum += active_length * result.loss

        # Accumulate correct predictions.
        correct_predictions += result.correct_predictions

        # Accumulate processed prediction pairs.
        processed_pairs += active_length
        sequence_count += 1
    end

    # =============================================
    # EVALUATION METRICS
    # =============================================

    # Calculate mean_loss.
    mean_loss = loss_sum / processed_pairs
    isfinite(mean_loss) || throw(ArgumentError("Mean evaluation loss must be finite"))

    # Calculate perplexity.
    perplexity = exp(mean_loss)

    # Calculate bits_per_byte.
    bits_per_byte = mean_loss / log(2.0)

    # Calculate accuracy as a fraction between 0 and 1.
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