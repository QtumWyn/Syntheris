function context_backward(
    embeddings::AbstractMatrix{T},
    hidden_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T},
    contexts::AbstractMatrix{I},
    targets::AbstractVector{J}
)::NamedTuple where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer
}
    V, D = size(embeddings)
    C, B = size(contexts)
    F, U = size(hidden_weights)
    output_vocab, output_hidden = size(output_weights)
    V > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    C > 0 || throw(ArgumentError("Context length must be positive"))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    F > 0 || throw(ArgumentError("Hidden neuron count must be positive"))
    U == C * D || throw(DimensionMismatch("Expected $(C * D) hidden input features, received $U"))

    length(hidden_bias) == F || throw(DimensionMismatch("Expected $F hidden biases"))
    output_hidden == F || throw(DimensionMismatch("Expected $F output weight columns"))
    output_vocab == V || throw(DimensionMismatch("Expected $V output weight rows"))
    length(output_bias) == V || throw(DimensionMismatch("Expected $V output biases"))
    length(targets) == B || throw(DimensionMismatch("Expected $B target tokens"))
    all(t -> 0 <= t < V, contexts) || throw(ArgumentError("Context token IDs must be within 0:$(V - 1)"))
    all(t -> 0 <= t < V, targets) || throw(ArgumentError("Target token IDs must be within 0:$(V - 1)"))

    context_features = gather_context_embeddings(embeddings, contexts)
    hidden_representations = context_hidden_activations(context_features, hidden_weights, hidden_bias)
    logits = context_output_logits(hidden_representations, output_weights, output_bias)
    logit_grads = similar(logits)
    loss = fused_softmax_cross_entropy!(logit_grads, logits, targets)
    hidden_grads = context_hidden_gradients(hidden_representations, output_weights, logit_grads)
    hidden_weight_grads, hidden_bias_grads, context_grads = context_hidden_parameter_gradients(
        context_features, hidden_weights, hidden_grads

    )
    embedding_grads = context_embedding_gradients(context_grads, contexts, output_vocab)
    output_weight_grads = (logit_grads * hidden_representations') ./ T(B)
    output_bias_grads = vec(sum(logit_grads; dims=2)) ./ T(B)
    return (;
        loss,
        embedding_grads,
        hidden_weight_grads,
        hidden_bias_grads,
        output_weight_grads,
        output_bias_grads
    )
end

function context_backward!(
    workspace::ContextWorkspace{T, DimensionFirst},
    embeddings::AbstractMatrix{T},
    hidden_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T},
    contexts::AbstractMatrix{I},
    targets::AbstractVector{J}
)::Float64 where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer,
    DimensionFirst
}
    DimensionFirst isa Bool || throw(ArgumentError("Invalid embedding layout"))
    V, D = DimensionFirst ? (size(embeddings, 2), size(embeddings, 1)) : size(embeddings)
    C, B = size(contexts)
    F, U = size(hidden_weights)
    V > 0 || throw(ArgumentError("Vocabulary must be positive"))
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    C > 0 || throw(ArgumentError("Context length must be positive"))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    F > 0 || throw(ArgumentError("Hidden units must be positive"))
    expected_U = Base.Checked.checked_mul(C, D)
    U == expected_U || throw(DimensionMismatch("Invalid hidden weight input dimension"))
    length(hidden_bias) == F || throw(DimensionMismatch("Invalid hidden bias length"))
    size(output_weights) == (V, F) || throw(DimensionMismatch("Invalid output weight dimensions"))
    length(output_bias) == V || throw(DimensionMismatch("Invalid output bias length"))
    length(targets) == B || throw(DimensionMismatch("Invalid target count"))
    workspace.vocabulary_size == V || throw(DimensionMismatch("Workspace vocabulary mismatch"))
    workspace.context_length == C || throw(DimensionMismatch("Workspace context length mismatch"))
    workspace.embedding_dim == D || throw(DimensionMismatch("Workspace embedding dimension mismatch"))
    workspace.hidden_units == F || throw(DimensionMismatch("Workspace hidden unit mismatch"))
    B <= workspace.batch_capacity || throw(DimensionMismatch("Batch exceeds workspace capacity"))
    size(workspace.embedding_grads) == size(embeddings) || throw(
        DimensionMismatch("Embedding gradient storage must match embeddings")
    )

    Base.require_one_based_indexing(
        embeddings,
        hidden_weights,
        hidden_bias,
        output_weights,
        output_bias,
        contexts,
        targets
    )
    all(t -> 0 <= t < V, contexts) || throw(ArgumentError("Invalid context token ID"))
    all(t -> 0 <= t < V, targets) || throw(ArgumentError("Invalid target token ID"))
    parameters = (embeddings, hidden_weights, hidden_bias, output_weights, output_bias)

    buffers = (
        workspace.context_features,
        workspace.hidden_representations,
        workspace.logits,
        workspace.logit_grads,
        workspace.hidden_grads,
        workspace.context_grads,
        workspace.embedding_grads,
        workspace.hidden_weight_grads,
        workspace.hidden_bias_grads,
        workspace.output_weight_grads,
        workspace.output_bias_grads
    )
    kernel_require_no_alias_between(buffers, parameters)
    kernel_require_no_alias_between(buffers, (contexts, targets))

    # Active batch views
    H = @view workspace.context_features[:, 1:B]
    Q = @view workspace.hidden_representations[:, 1:B]
    Z = @view workspace.logits[:, 1:B]
    G = @view workspace.logit_grads[:, 1:B]
    Δ = @view workspace.hidden_grads[:, 1:B]
    dH = @view workspace.context_grads[:, 1:B]

    if DimensionFirst
        gather_context_embeddings_layout!(H, embeddings, contexts, Val(true), Val(true))
    else
        gather_context_embeddings!(H, embeddings, contexts)
    end

    # Calculate hidden activations.
    context_hidden_activations!(Q, H, hidden_weights, hidden_bias)

    # Calculate output logits.
    context_output_logits!(Z, Q, output_weights, output_bias)

    # Calculate fused cross-entropy loss and logit gradients.
    loss = fused_softmax_cross_entropy!(G, Z, targets)

    # Calculate hidden gradients.
    context_hidden_gradients!(Δ, Q, output_weights, G)

    # Calculate hidden parameter gradients
    # and context feature gradients.
    context_hidden_parameter_gradients!(
        workspace.hidden_weight_grads,
        workspace.hidden_bias_grads,
        dH,
        H,
        hidden_weights,
        Δ
    )

    # Calculate embedding gradients.
    if DimensionFirst
        scatter_context_embedding_gradients_layout!(
            workspace.embedding_grads,
            dH,
            contexts,
            Val(true),
            Val(true)
        )
    else
        context_embedding_gradients!(workspace.embedding_grads, dH, contexts)
    end
    # Calculate output parameter gradients.
    context_output_parameter_gradients!(
        workspace.output_weight_grads,
        workspace.output_bias_grads,
        Q,
        G
    )

    return loss
end
