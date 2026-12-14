function _validate_gru_language_forward(
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    initial_hidden::AbstractVector{T}
)::NTuple{4,Int} where {
    T<:AbstractFloat,
    I<:Integer
}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported model precision"))
    keys(parameters) == (
        :embeddings,
        :gru,
        :output_weights,
        :output_bias
    ) || throw(ArgumentError("Invalid model parameter fields"))

    (;
        embeddings,
        gru,
        output_weights,
        output_bias
    ) = parameters

    (
        embeddings isa AbstractMatrix{T} &&
        gru isa NamedTuple &&
        output_weights isa AbstractMatrix{T} &&
        output_bias isa AbstractVector{T}
    ) || throw(ArgumentError("Inconsistent parameter types"))

    Base.require_one_based_indexing(
        embeddings,
        output_weights,
        output_bias,
        tokens,
        initial_hidden
    )

    D, V = size(embeddings)
    H = length(initial_hidden)
    L = length(tokens)

    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))

    L > 0 || throw(ArgumentError("Sequence must be nonempty"))
    _validate_rnn_embedding_inputs(embeddings, tokens)

    size(output_weights) == (V, H) || throw(DimensionMismatch("Invalid output weights"))
    length(output_bias) == V || throw(DimensionMismatch("Invalid output bias"))
    kernel_all_finite(output_weights) || throw(ArgumentError("Nonfinite output weights"))
    kernel_all_finite(output_bias) || throw(ArgumentError("Nonfinite output bias"))

    first_embedding = @view embeddings[:, 1]
    _validate_gru_cell(first_embedding, initial_hidden, gru)

    return V, D, H, L
end

@inline function _gru_language_forward_buffers(workspace::GRULanguageForwardWorkspace)
    sequence = workspace.sequence_workspace
    cell = sequence.cell_workspace

    return (
        workspace.inputs,
        workspace.logits,

        sequence.reset_gate_history,
        sequence.update_gate_history,
        sequence.candidate_hidden_history,
        sequence.hidden_state_history,

        cell.reset_gate,
        cell.update_gate,
        cell.reset_hidden,
        cell.candidate_hidden,
        cell.hidden
    )
end

function _validate_gru_language_forward_workspace(
    workspace::GRULanguageForwardWorkspace{T},
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    initial_hidden::AbstractVector{T}
)::Nothing where {
    T<:AbstractFloat,
    I<:Integer
}
    V, D, H, L = _validate_gru_language_forward(parameters, tokens, initial_hidden)

    (
        workspace.vocabulary_size == V &&
        workspace.embedding_dim == D &&
        workspace.hidden_dim == H &&
        workspace.sequence_length == L
    ) || throw(DimensionMismatch("Invalid language workspace"))

    size(workspace.inputs) == (D, L) || throw(DimensionMismatch("Invalid input buffer"))
    size(workspace.logits) == (V, L) || throw(DimensionMismatch("Invalid logit buffer"))

    sequence = workspace.sequence_workspace

    (
        sequence.input_dim == D &&
        sequence.hidden_dim == H &&
        sequence.sequence_length == L
    ) || throw(DimensionMismatch("Invalid nested GRU workspace"))

    for history in (
        sequence.reset_gate_history,
        sequence.update_gate_history,
        sequence.candidate_hidden_history
    )
        size(history) == (H, L) || throw(DimensionMismatch("Invalid gate history"))
    end

    size(sequence.hidden_state_history) == (H, L + 1) || throw(DimensionMismatch("Invalid hidden history"))

    cell = sequence.cell_workspace

    (
        cell.input_dim == D &&
        cell.hidden_dim == H
    ) || throw(DimensionMismatch("Invalid nested cell workspace"))

    for buffer in (
        cell.reset_gate,
        cell.update_gate,
        cell.reset_hidden,
        cell.candidate_hidden,
        cell.hidden
    )
        length(buffer) == H || throw(DimensionMismatch("Invalid cell buffer"))
    end

    buffers = _gru_language_forward_buffers(workspace)

    sources = (
        parameters.embeddings,
        values(parameters.gru)...,
        parameters.output_weights,
        parameters.output_bias,
        tokens,
        initial_hidden
    )

    kernel_require_pairwise_no_alias(buffers)
    kernel_require_no_alias_between(buffers, sources)
    return nothing
end

function gru_language_forward(
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    initial_hidden::AbstractVector{T}
)::NamedTuple where {
    T<:AbstractFloat,
    I<:Integer
}
    _validate_gru_language_forward(parameters, tokens, initial_hidden)

    # =========================================
    # STAGE 1: Gather token embeddings.
    # X = EmbeddingLookup(E, tokens)
    # Result: D × L
    # =========================================
    inputs = rnn_sequence_embeddings(parameters.embeddings, tokens)

    # =========================================
    # STAGE 2: GRU sequence propagation.
    # Result: NamedTuple containing all four
    # forward activation histories.
    # =========================================
    forward = gru_sequence_forward(inputs, initial_hidden, parameters.gru)

    # =========================================
    # STAGE 3: Vocabulary projection.
    # Z = W_o S[:, 2:end] + b_o
    # Result: V × L
    # =========================================
    logits = rnn_sequence_logits(forward.hidden_state_history, parameters.output_weights, parameters.output_bias)
    kernel_all_finite(logits) || throw(ArgumentError("Nonfinite vocabulary logits"))
    return (; inputs, forward, logits)
end

function gru_language_forward!(
    workspace::GRULanguageForwardWorkspace{T},
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    initial_hidden::AbstractVector{T}
)::Nothing where {
    T<:AbstractFloat,
    I<:Integer
}
    _validate_gru_language_forward_workspace(workspace, parameters, tokens, initial_hidden)

    # =========================================
    # STAGE 1: Gather embeddings directly into
    # our reusable input matrix.
    # =========================================
    rnn_sequence_embeddings!(workspace.inputs, parameters.embeddings, tokens)

    # =========================================
    # STAGE 2: Perform optimized sequence-wide
    # GRU forward propagation.
    # =========================================
    gru_sequence_forward_projected!(workspace.sequence_workspace, workspace.inputs, initial_hidden, parameters.gru)

    # =========================================
    # STAGE 3: Project the resulting hidden
    # history directly into reusable logits.
    # =========================================
    rnn_sequence_logits!(
        workspace.logits,
        workspace.sequence_workspace.hidden_state_history,
        parameters.output_weights,
        parameters.output_bias
    )

    kernel_all_finite(workspace.logits) || throw(ArgumentError("Nonfinite vocabulary logits"))
    return nothing
end

@inline function gru_language_forward_histories(
workspace::GRULanguageForwardWorkspace
)::NamedTuple
    sequence = workspace.sequence_workspace

    return (;
        reset_gate_history = sequence.reset_gate_history,
        update_gate_history = sequence.update_gate_history,
        candidate_hidden_history = sequence.candidate_hidden_history,
        hidden_state_history = sequence.hidden_state_history
    )
end