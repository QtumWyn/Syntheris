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