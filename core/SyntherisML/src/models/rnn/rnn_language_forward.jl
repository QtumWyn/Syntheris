function _validate_rnn_language_forward(
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    initial_hidden::AbstractVector{T}
)::NTuple{4, Int} where {
    T<:AbstractFloat,
    I<:Integer
}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported model precision"))
    keys(parameters) == (
        :embeddings,
        :input_weights,
        :recurrent_weights,
        :hidden_bias,
        :output_weights,
        :output_bias
    ) || throw(ArgumentError("Invalid model parameter fields"))

    (;
        embeddings,
        input_weights,
        recurrent_weights,
        hidden_bias,
        output_weights,
        output_bias
    ) = parameters

    (
        embeddings isa AbstractMatrix{T} &&
        input_weights isa AbstractMatrix{T} &&
        recurrent_weights isa AbstractMatrix{T} &&
        hidden_bias isa AbstractVector{T} &&
        output_weights isa AbstractMatrix{T} &&
        output_bias isa AbstractVector{T}
    ) || throw(ArgumentError("Inconsistent parameter types"))

    Base.require_one_based_indexing(
        values(parameters)...,
        initial_hidden,
        tokens
    )

    D, V = size(embeddings)
    H = length(initial_hidden)
    L = length(tokens)
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    _validate_rnn_embedding_inputs(embeddings, tokens)
    size(input_weights) == (H, D) || throw(DimensionMismatch("Invalid input weights"))
    size(recurrent_weights) == (H, H) || throw(DimensionMismatch("Invalid recurrent weights"))
    length(hidden_bias) == H || throw(DimensionMismatch("Invalid hidden bias"))
    size(output_weights) == (V, H) || throw(DimensionMismatch("Invalid output weights"))
    length(output_bias) == V || throw(DimensionMismatch("Invalid output bias"))

    remaining_inputs = (
        input_weights,
        recurrent_weights,
        hidden_bias,
        output_weights,
        output_bias,
        initial_hidden
    )

    kernel_foreach(remaining_inputs) do buffer
        kernel_all_finite(buffer) || throw(ArgumentError("Model inputs must be finite"))
    end
    return V, D, H, L
end

function rnn_language_forward(
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    initial_hidden::AbstractVector{T}
)::NamedTuple where {
    T<:AbstractFloat,
    I<:Integer
}
    _validate_rnn_language_forward(parameters, tokens, initial_hidden)

    (;
        embeddings,
        input_weights,
        recurrent_weights,
        hidden_bias,
        output_weights,
        output_bias
    ) = parameters

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # X = EmbeddingLookup(E, tokens)
    #
    # S = RNN(X, h₀, Wₓₕ, Wₕₕ, bₕ)
    #
    # Z = Wₕᵧ × S[:, 2:end] + bᵧ
    # =============================================

    # Calculate inputs using our allocating embedding function.
    inputs = rnn_sequence_embeddings(embeddings, tokens)

    # Calculate hidden_state_history using our allocating recurrent sequence function.
    hidden_state_history = rnn_sequence_forward(inputs, initial_hidden, input_weights, recurrent_weights, hidden_bias)

    # Calculate logits using our allocating vocabulary projection function.
    logits = rnn_sequence_logits(hidden_state_history, output_weights, output_bias)
    return (;
        inputs,
        hidden_state_history,
        logits
    )
end

function rnn_language_forward!(
    inputs::StridedMatrix{T},
    hidden_state_history::StridedMatrix{T},
    logits::StridedMatrix{T},
    parameters::NamedTuple,
    tokens::AbstractVector{I},
    initial_hidden::AbstractVector{T}
)::Nothing where {
    T<:AbstractFloat,
    I<:Integer
}
    V, D, H, L = _validate_rnn_language_forward(parameters, tokens, initial_hidden)
    Base.require_one_based_indexing(inputs, hidden_state_history, logits)
    size(inputs) == (D, L) || throw(DimensionMismatch("Invalid input destination"))
    size(hidden_state_history) == (H, L + 1) || throw(DimensionMismatch("Invalid history destination"))
    size(logits) == (V, L) || throw(DimensionMismatch("Invalid logits destination"))

    (
        stride(hidden_state_history, 1) == 1 &&
        stride(hidden_state_history, 2) >= H
    ) || throw(ArgumentError("Unsupported hidden history layout"))

    destinations = (inputs, hidden_state_history, logits)
    sources = (
        values(parameters)...,
        tokens,
        initial_hidden
    )
    kernel_require_pairwise_no_alias(destinations)
    kernel_require_no_alias_between(destinations, sources)

    (;
        embeddings,
        input_weights,
        recurrent_weights,
        hidden_bias,
        output_weights,
        output_bias
    ) = parameters

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # X ← EmbeddingLookup(E, tokens)
    #
    # S ← RNN(X, h₀, Wₓₕ, Wₕₕ, bₕ)
    #
    # Z ← Wₕᵧ × S[:, 2:end] + bᵧ
    # =============================================

    # Gather embeddings directly into inputs.
    # Gather embeddings directly into inputs.
    rnn_sequence_embeddings!(inputs, embeddings, tokens)

    # Perform projected recurrent propagation.
    rnn_sequence_forward_projected!(
        hidden_state_history,
        inputs,
        initial_hidden,
        input_weights,
        recurrent_weights,
        hidden_bias
    )

    # Project hidden states into logits.
    rnn_sequence_logits!(
        logits,
        hidden_state_history,
        output_weights,
        output_bias
    )

    return nothing
end