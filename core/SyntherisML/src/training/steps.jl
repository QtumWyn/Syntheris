function train_step(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer,
    learning_rate::Real
)::Tuple{
    AbstractMatrix{<:AbstractFloat},
    AbstractMatrix{<:AbstractFloat},
    AbstractVector{<:AbstractFloat},
    AbstractFloat
}
    loss = cross_entropy_loss(forward_logits(embeddings, weights, bias, token_id), target_id)
    embedding_grads, weight_grads, bias_grads = model_gradients(
        embeddings, weights, bias, token_id, target_id
    )
    updated_embeddings, updated_weights, updated_bias = sgd_model_step(
        embeddings,
        weights,
        bias,
        embedding_grads,
        weight_grads,
        bias_grads,
        learning_rate
    )
    return (updated_embeddings, updated_weights, updated_bias, loss)
end

function analytical_train_step(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer,
    learning_rate::Real
)::Tuple{
    AbstractMatrix{<:AbstractFloat},
    AbstractMatrix{<:AbstractFloat},
    AbstractVector{<:AbstractFloat},
    AbstractFloat
}
    loss = cross_entropy_loss(forward_logits(embeddings, weights, bias, token_id), target_id)
    embedding_grads, weight_grads, bias_grads = analytical_model_gradients(
        embeddings, weights, bias, token_id, target_id
    )
    updated_embeddings, updated_weights, updated_bias = sgd_model_step(
        embeddings,
        weights,
        bias,
        embedding_grads,
        weight_grads,
        bias_grads,
        learning_rate
    )
    return (updated_embeddings, updated_weights, updated_bias, loss)
end

function sparse_analytical_train_step(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer,
    learning_rate::Real
)::Tuple{
    AbstractMatrix{<:AbstractFloat},
    AbstractMatrix{<:AbstractFloat},
    AbstractVector{<:AbstractFloat},
    AbstractFloat
}
    loss = cross_entropy_loss(forward_logits(embeddings, weights, bias, token_id), target_id)
    gradients = sparse_analytical_gradients(
        embeddings, weights, bias, token_id, target_id
    )
    updated_embeddings, updated_weights, updated_bias = sparse_sgd_model_step(
        embeddings,
        weights,
        bias,
        gradients,
        learning_rate
    )
    return (updated_embeddings, updated_weights, updated_bias, loss)
end

function sparse_analytical_train_step!(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer,
    learning_rate::Real
)::AbstractFloat
    loss = cross_entropy_loss(forward_logits(embeddings, weights, bias, token_id), target_id)
    gradients = sparse_analytical_gradients(
        embeddings, weights, bias, token_id, target_id
    )
    sparse_sgd_model_step!(embeddings, weights, bias, gradients, learning_rate)
    return loss
end

function batch_analytical_train_step!(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer},
    target_tokens::AbstractVector{<:Integer},
    learning_rate::Real
)::AbstractFloat
    gradients = batch_analytical_gradients(
        embeddings,
        weights,
        bias,
        input_tokens,
        target_tokens
    )
    total_loss = 0.0

    for (input_id, target_id) in zip(input_tokens, target_tokens)
        example_loss = cross_entropy_loss(forward_logits(embeddings, weights, bias, input_id), target_id)
        total_loss += example_loss
    end

    mean_loss = total_loss / length(input_tokens)
    batch_sgd_model_step!(embeddings, weights, bias, gradients, learning_rate)
    return mean_loss
end

function vectorized_batch_train_step!(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer},
    target_tokens::AbstractVector{<:Integer},
    learning_rate::Real
)::AbstractFloat
    results = vectorized_batch_loss_and_gradients(
        embeddings,
        weights,
        bias,
        input_tokens,
        target_tokens
    )
    batch_sgd_model_step!(embeddings, weights, bias, results, learning_rate)
    return results.loss
end

function workspace_batch_train_step!(
    workspace::TrainingWorkspace{T},
    embeddings::AbstractMatrix{T},
    weights::AbstractMatrix{T},
    bias::AbstractVector{T},
    input_tokens::AbstractVector{<:Integer},
    target_tokens::AbstractVector{<:Integer},
    learning_rate::Real
)::Float64 where {T<:AbstractFloat}
    batch_size = length(input_tokens)
    capacity = size(workspace.logits, 2)

    batch_size > 0 || throw(ArgumentError("Batch must be positive"))
    length(input_tokens) == length(target_tokens) || throw(ArgumentError("Input and Target lengths must be equal"))
    batch_size <= capacity || throw(ArgumentError("Batch size must be less than or equal to capacity"))

    # Create active buffer views.
    H = @view workspace.batch_embeddings[:, 1:batch_size]
    Z = @view workspace.logits[:, 1:batch_size]
    G = @view workspace.logit_grads[:, 1:batch_size]
    dH = @view workspace.embedding_columns[:, 1:batch_size]

    # Calculate forward logits into Z.
    # Use your six-argument batch_forward_logits!()
    batch_forward_logits!(Z, H, embeddings, weights, bias, input_tokens)

    # Calculate mean pre-update loss from Z.
    loss = batch_softmax_loss_and_gradients!(
        G, Z, target_tokens
    )

    # Calculate output gradients into:
    # workspace.weight_grads
    # workspace.bias_grads
    batch_output_gradients!(workspace.weight_grads, workspace.bias_grads, G, H)

    # Calculate embedding columns into dH.
    batch_embedding_gradient_columns!(dH, weights, G)

    # Scatter dH into workspace.embedding_grads.
    scatter_embedding_gradients!(workspace.embedding_grads, dH, input_tokens)

    # Update embeddings, weights, and bias
    # directly in place using their buffers.
    embeddings .-= learning_rate .* workspace.embedding_grads
    weights .-= learning_rate .* workspace.weight_grads
    bias .-= learning_rate .* workspace.bias_grads

    return loss
end
