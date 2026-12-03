function context_train_step!(
    embeddings::AbstractMatrix{T},
    hidden_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T},
    contexts::AbstractMatrix{I},
    targets::AbstractVector{J},
    learning_rate::Real
)::T where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer
}
    η = T(learning_rate)
    isfinite(η) && η > zero(T) || throw(ArgumentError("Learning rate must be positive and finite"))

    results = context_backward(
        embeddings,
        hidden_weights,
        hidden_bias,
        output_weights,
        output_bias,
        contexts,
        targets
    )
    loss = results.loss
    context_update!(
        embeddings,
        hidden_weights,
        hidden_bias,
        output_weights,
        output_bias,
        results,
        η
    )
    return loss
end

function context_train_step!(
    workspace::ContextWorkspace{T},
    embeddings::AbstractMatrix{T},
    hidden_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T},
    contexts::AbstractMatrix{I},
    targets::AbstractVector{J},
    learning_rate::Real
)::T where {
    T<:AbstractFloat,
    I<:Integer,
    J<:Integer
}
    isfinite(learning_rate) || throw(ArgumentError("Learning rate must be finite"))
    learning_rate > 0 || throw(ArgumentError("Learning rate must be positive"))
    η = T(learning_rate)
    isfinite(η) || throw(ArgumentError("Learning rate exceeds model precision"))
    η > zero(T) || throw(ArgumentError("Learning rate underflows model precision"))
    loss = context_backward!(
        workspace,
        embeddings,
        hidden_weights,
        hidden_bias,
        output_weights,
        output_bias,
        contexts,
        targets
    )

    grads = (
        embedding_grads = workspace.embedding_grads,
        hidden_weight_grads = workspace.hidden_weight_grads,
        hidden_bias_grads = workspace.hidden_bias_grads,
        output_weight_grads = workspace.output_weight_grads,
        output_bias_grads = workspace.output_bias_grads
    )

    context_update!(
        embeddings,
        hidden_weights,
        hidden_bias,
        output_weights,
        output_bias,
        grads,
        η
    )

    return T(loss)
end
