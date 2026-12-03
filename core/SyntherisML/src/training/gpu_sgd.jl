function gpu_sgd_model_step!(
    embeddings::CuArray{T,2},
    weights::CuArray{T,2},
    bias::CuArray{T,1},
    embedding_grads::CuArray{T,2},
    weight_grads::CuArray{T,2},
    bias_grads::CuArray{T,1},
    learning_rate::Real
)::Nothing where {T<:AbstractFloat}
    # Extract model dimensions
    vocab_size, embedding_dim = size(embeddings)

    # Validate nonempty parameters
    vocab_size > 0 || throw(ArgumentError("Vocabulary size must be greater than zero"))
    embedding_dim > 0 || throw(ArgumentError("Embedding dimension must be greater than zero"))
    all(>(0), size(weights)) || throw(ArgumentError("Weight matrix dimensions must be nonempty"))
    !isempty(bias) || throw(ArgumentError("Bias vector cannot be empty"))

    # Validate parameter dimensions
    size(weights) == size(embeddings) || throw(DimensionMismatch(
        "Weights must have dimensions " *
        "$(size(embeddings)), received $(size(weights))"
    ))
    length(bias) == vocab_size || throw(DimensionMismatch(
        "Expected $vocab_size bias values, " *
        "received $(length(bias))"
    ))

    # Validate gradient dimensions
    size(embedding_grads) == size(embeddings) || throw(DimensionMismatch(
        "Embedding gradient dimensions do not match the embedding matrix"
    ))
    size(weight_grads) == size(weights) || throw(DimensionMismatch(
        "Weight gradient dimensions do not match the weight matrix"
    ))
    length(bias_grads) == length(bias) || throw(DimensionMismatch(
        "Bias gradient length does not match the bias vector"
    ))

    # Validate learning rate
    isfinite(learning_rate) || throw(ArgumentError("Learning rate must be finite"))
    learning_rate >= 0 || throw(ArgumentError("Learning rate cannot be negative"))

    # Convert to the parameter precision.
    η = T(learning_rate)
    isfinite(η) || throw(ArgumentError("Learning rate overflows parameter precision"))

    # Update embeddings in place.
    embeddings .-= η .* embedding_grads
    # Update weights in place.
    weights .-= η .* weight_grads
    # Update biases in place.
    bias .-= η .* bias_grads

    return nothing
end

function gpu_batch_train_step!(
    embeddings::CuArray{T,2},
    weights::CuArray{T,2},
    bias::CuArray{T,1},
    input_tokens::CuArray{I,1},
    target_tokens::CuArray{I,1},
    learning_rate::Real
)::Float64 where {T<:AbstractFloat,I<:Integer}
    # Extract model dimensions
    vocab_size, embedding_dim = size(embeddings)
    batch_size = length(input_tokens)

    batch_size > 0 || throw(ArgumentError("Batch must be positive"))
    length(input_tokens) == length(target_tokens) || throw(DimensionMismatch("Input and target lengths must match"))
    # Validate nonempty parameters
    vocab_size > 0 || throw(ArgumentError("Vocabulary size must be greater than zero"))
    embedding_dim > 0 || throw(ArgumentError("Embedding dimension must be greater than zero"))
    all(>(0), size(weights)) || throw(ArgumentError("Weight matrix dimensions must be nonempty"))
    !isempty(bias) || throw(ArgumentError("Bias vector cannot be empty"))

    # Validate parameter dimensions
    size(weights) == size(embeddings) || throw(DimensionMismatch(
        "Weights must have dimensions " *
        "$(size(embeddings)), received $(size(weights))"
    ))
    length(bias) == vocab_size || throw(DimensionMismatch(
        "Expected $vocab_size bias values, " *
        "received $(length(bias))"
    ))

    # Validate learning rate
    isfinite(learning_rate) || throw(ArgumentError("Learning rate must be finite"))
    learning_rate >= 0 || throw(ArgumentError("Learning rate cannot be negative"))

    # Convert to the parameter precision.
    η = T(learning_rate)
    isfinite(η) || throw(ArgumentError("Learning rate overflows parameter precision"))
    minimum(input_tokens) >= 0 || throw(ArgumentError("Input token IDs cannot be negative"))
    maximum(input_tokens) < vocab_size || throw(ArgumentError("Input token ID exceeds vocabulary"))
    minimum(target_tokens) >= 0 || throw(ArgumentError("Target token IDs cannot be negative"))
    maximum(target_tokens) < vocab_size || throw(ArgumentError("Target token ID exceeds vocabulary"))

    batch_embeddings = permutedims(embeddings[input_tokens .+ 1, :])
    logits = (weights * batch_embeddings) .+ reshape(bias, :, 1)
    column_maxima = maximum(logits; dims=1)
    shifted = logits .- column_maxima
    log_partition = column_maxima .+ log.(sum(exp.(shifted); dims=1))
    row_ids = CuArray(Int32.(collect(0:(vocab_size - 1))))
    row_grid = reshape(row_ids, :, 1)
    token_grid = reshape(target_tokens, 1, :)
    target_mask = T.(row_grid .== token_grid)

    target_logits = sum(logits .* target_mask; dims=1)
    mean_loss = Float64(sum(log_partition .- target_logits)) / batch_size

    logit_grads = gpu_batch_logit_gradients(logits, target_tokens)

    (; weight_grads, bias_grads) = gpu_output_gradients(logit_grads, batch_embeddings)
    embedding_grads = gpu_embedding_gradients(weights, logit_grads, input_tokens)
    gpu_sgd_model_step!(embeddings, weights, bias, embedding_grads, weight_grads, bias_grads, η)

    return mean_loss
end