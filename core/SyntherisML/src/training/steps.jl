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
