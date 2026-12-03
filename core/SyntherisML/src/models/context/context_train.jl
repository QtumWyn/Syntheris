using Random

function context_train!(
    embeddings::AbstractMatrix{T},
    hidden_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T},
    contexts::AbstractMatrix{I},
    targets::AbstractVector{J};
    epochs::Integer=10,
    batch_size::Integer=32,
    learning_rate::Real=0.1,
    shuffle::Bool=true,
    rng::AbstractRNG=Random.default_rng()
)::Vector{T} where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer
}
    V, D = size(embeddings)
    C, N = size(contexts)
    F, U = size(hidden_weights)
    η = T(learning_rate)
    epochs > 0 || throw(ArgumentError("Epoch count must be positive"))
    batch_size > 0 || throw(ArgumentError("Batch size must be positive"))
    N > 0 || throw(ArgumentError("Training dataset must not be empty"))
    V > 0 && D > 0 && C > 0 && F > 0 || throw(ArgumentError("Model dimensions must be positive"))
    isfinite(η) && η > zero(T) || throw(ArgumentError("Learning rate must be positive and finite"))
    length(targets) == N || throw(DimensionMismatch("Expected $N target tokens"))
    U == C * D || throw(DimensionMismatch("Incorrect hidden input dimensions"))
    length(hidden_bias) == F || throw(DimensionMismatch("Incorrect hidden bias dimensions"))
    size(output_weights) == (V, F) || throw(DimensionMismatch("Incorrect output weight dimensions"))
    length(output_bias) == V || throw(DimensionMismatch("Incorrect output bias dimensions"))
    all(t -> 0 <= t < V, contexts) || throw(ArgumentError("Invalid context token IDs"))
    all(t -> 0 <= t < V, targets) || throw(ArgumentError("Invalid target token IDs"))

    loss_history = zeros(T, epochs)
    order = collect(1:N)

    for epoch in 1:epochs
        epoch_loss = 0.0
        if shuffle
            shuffle!(rng, order)
        end
        for start in 1:batch_size:N
            stop = min(start + batch_size -1, N)
            indices = @view order[start:stop]
            batch_contexts = @view contexts[:, indices]
            batch_targets = @view targets[indices]
            batch_loss = context_train_step!(
                embeddings,
                hidden_weights,
                hidden_bias,
                output_weights,
                output_bias,
                batch_contexts,
                batch_targets,
                η
            )
            epoch_loss += Float64(batch_loss) * length(indices)
        end
        mean_loss = epoch_loss / N
        loss_history[epoch] = T(mean_loss)
    end
    return loss_history
end

function context_train!(
    workspace::ContextWorkspace{T, DimensionFirst},
    embeddings::AbstractMatrix{T},
    hidden_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T},
    contexts::AbstractMatrix{I},
    targets::AbstractVector{J};
    epochs::Integer = 10,
    batch_size::Integer = 32,
    learning_rate::Real = 0.1,
    shuffle::Bool = true,
    rng::AbstractRNG = Random.default_rng()
)::Vector{T} where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer,
    DimensionFirst
}
    DimensionFirst isa Bool || throw(ArgumentError("Invalid embedding layout"))
    V, D = DimensionFirst ? (size(embeddings, 2), size(embeddings, 1)) : size(embeddings)
    C, N = size(contexts)
    F, U = size(hidden_weights)
    epochs > 0 || throw(ArgumentError("Epoch count must be positive"))
    batch_size > 0 || throw(ArgumentError("Batch size must be positive"))
    isfinite(learning_rate) || throw(ArgumentError("Learning rate must be finite"))
    learning_rate > 0 || throw(ArgumentError("Learning rate must be positive"))
    η = T(learning_rate)
    isfinite(η) || throw(ArgumentError("Learning rate exceeds model precision"))
    η > zero(T) || throw(ArgumentError("Learning rate underflows model precision"))
    V > 0 || throw(ArgumentError("Vocabulary must be positive"))
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    C > 0 || throw(ArgumentError("Context length must be positive"))
    N > 0 || throw(ArgumentError("Training dataset must be nonempty"))
    F > 0 || throw(ArgumentError("Hidden units must be positive"))
    expected_U = Base.Checked.checked_mul(C, D)
    U == expected_U || throw(DimensionMismatch("Invalid hidden weight input dimension"))
    length(hidden_bias) == F || throw(DimensionMismatch("Invalid hidden bias length"))
    size(output_weights) == (V, F) || throw(DimensionMismatch("Invalid output weight dimensions"))
    length(output_bias) == V || throw(DimensionMismatch("Invalid output bias length"))
    length(targets) == N || throw(DimensionMismatch("Invalid target count"))
    workspace.vocabulary_size == V || throw(DimensionMismatch("Workspace vocabulary mismatch"))
    workspace.context_length == C || throw(DimensionMismatch("Workspace context length mismatch"))
    workspace.embedding_dim == D || throw(DimensionMismatch("Workspace embedding dimension mismatch"))
    workspace.hidden_units == F || throw(DimensionMismatch("Workspace hidden unit mismatch"))
    size(workspace.embedding_grads) == size(embeddings) || throw(
        DimensionMismatch("Embedding gradient storage must match embeddings")
    )
    effective_batch_size = Int(min(batch_size, N))
    effective_batch_size <= workspace.batch_capacity || throw(DimensionMismatch("Batch exceeds workspace capacity"))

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

    # Allocate training bookkeeping once.
    history = Vector{T}(undef, epochs)
    order = shuffle ? collect(1:N) : nothing
    parameters = (
        embeddings,
        hidden_weights,
        hidden_bias,
        output_weights,
        output_bias
    )

    # Multi-epoch training.
    for epoch in 1:epochs
        if shuffle
            Random.shuffle!(rng, order)
        end
        total_loss = 0.0

        for first_index in 1:effective_batch_size:N
            last_index = min(first_index + effective_batch_size - 1, N)
            batch_range = first_index:last_index
            loss = if shuffle
                context_train_batch!(
                    workspace,
                    parameters,
                    contexts,
                    targets,
                    batch_range,
                    order::Vector{Int},
                    η
                )
            else
                context_train_batch!(
                    workspace,
                    parameters,
                    contexts,
                    targets,
                    batch_range,
                    nothing,
                    η
                )
            end
            actual_batch_size = length(batch_range)
            total_loss += Float64(loss) * actual_batch_size
        end
        history[epoch] = T(total_loss / N)
    end
    return history
end

@noinline function context_train_batch!(
    workspace::ContextWorkspace{T},
    parameters::Tuple,
    contexts::AbstractMatrix,
    targets::AbstractVector,
    batch_range::UnitRange{Int},
    order::Union{Nothing, Vector{Int}},
    learning_rate::T
)::T where {T<:AbstractFloat}
    indices = order === nothing ? batch_range : view(order, batch_range)
    batch_contexts = @view contexts[:, indices]
    batch_targets = @view targets[indices]
    return context_train_step!(
        workspace,
        parameters...,
        batch_contexts,
        batch_targets,
        learning_rate
    )
end

function context_train!(
    training::ContextTrainingWorkspace{T},
    workspace::ContextWorkspace{T, DimensionFirst},
    embeddings::AbstractMatrix{T},
    hidden_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T},
    contexts::AbstractMatrix{I},
    targets::AbstractVector{J};
    epochs::Integer = length(training.history),
    batch_size::Integer = 32,
    learning_rate::Real = 0.1,
    shuffle::Bool = true,
    rng::AbstractRNG = Random.default_rng()
)::Vector{T} where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer,
    DimensionFirst
}
    DimensionFirst isa Bool || throw(ArgumentError("Invalid embedding layout"))
    V, D = DimensionFirst ? (size(embeddings, 2), size(embeddings, 1)) : size(embeddings)
    C, N = size(contexts)
    F, U = size(hidden_weights)
    epochs > 0 || throw(ArgumentError("Epoch count must be positive"))
    batch_size > 0 || throw(ArgumentError("Batch size must be positive"))
    isfinite(learning_rate) || throw(ArgumentError("Learning rate must be finite"))
    learning_rate > 0 || throw(ArgumentError("Learning rate must be positive"))
    η = T(learning_rate)
    isfinite(η) || throw(ArgumentError("Learning rate exceeds model precision"))
    η > zero(T) || throw(ArgumentError("Learning rate underflows model precision"))
    V > 0 || throw(ArgumentError("Vocabulary must be positive"))
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    C > 0 || throw(ArgumentError("Context length must be positive"))
    N > 0 || throw(ArgumentError("Training dataset must be nonempty"))
    F > 0 || throw(ArgumentError("Hidden units must be positive"))
    expected_U = Base.Checked.checked_mul(C, D)
    U == expected_U || throw(DimensionMismatch("Invalid hidden weight input dimension"))
    length(hidden_bias) == F || throw(DimensionMismatch("Invalid hidden bias length"))
    size(output_weights) == (V, F) || throw(DimensionMismatch("Invalid output weight dimensions"))
    length(output_bias) == V || throw(DimensionMismatch("Invalid output bias length"))
    length(targets) == N || throw(DimensionMismatch("Invalid target count"))
    workspace.vocabulary_size == V || throw(DimensionMismatch("Workspace vocabulary mismatch"))
    workspace.context_length == C || throw(DimensionMismatch("Workspace context length mismatch"))
    workspace.embedding_dim == D || throw(DimensionMismatch("Workspace embedding dimension mismatch"))
    workspace.hidden_units == F || throw(DimensionMismatch("Workspace hidden unit mismatch"))
    size(workspace.embedding_grads) == size(embeddings) || throw(
        DimensionMismatch("Embedding gradient storage must match embeddings")
    )
    effective_batch_size = Int(min(batch_size, N))
    effective_batch_size <= workspace.batch_capacity || throw(DimensionMismatch("Batch exceeds workspace capacity"))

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
    length(training.history) == epochs || throw(DimensionMismatch("History length must match epoch count"))
    length(training.order) == N || throw(DimensionMismatch("Permutation length must match dataset size"))

    history = training.history
    order = training.order
    parameters = (
        embeddings,
        hidden_weights,
        hidden_bias,
        output_weights,
        output_bias
    )

    bookkeeping = (history, order)
    computational_buffers = (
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

    kernel_require_pairwise_no_alias(bookkeeping)
    kernel_require_no_alias_between(bookkeeping, parameters)
    kernel_require_no_alias_between(bookkeeping, computational_buffers)
    kernel_require_no_alias_between(bookkeeping, (contexts, targets))

    if shuffle
        @inbounds for index in eachindex(order)
            order[index] = index
        end
    end

    # Multi-epoch training.
    for epoch in 1:epochs
        if shuffle
            Random.shuffle!(rng, order)
        end
        total_loss = 0.0

        for first_index in 1:effective_batch_size:N
            last_index = min(first_index + effective_batch_size - 1, N)
            batch_range = first_index:last_index
            loss = if shuffle
                context_train_batch!(
                    workspace,
                    parameters,
                    contexts,
                    targets,
                    batch_range,
                    order::Vector{Int},
                    η
                )
            else
                context_train_batch!(
                    workspace,
                    parameters,
                    contexts,
                    targets,
                    batch_range,
                    nothing,
                    η
                )
            end
            actual_batch_size = length(batch_range)
            total_loss += Float64(loss) * actual_batch_size
        end
        history[epoch] = T(total_loss / N)
    end
    return history
end