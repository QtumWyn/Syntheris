using Zygote

function initialize_embeddings(
    vocab_size::Integer,
    embedding_dim::Integer
)::Matrix{Float32}
    return randn(Float32, vocab_size, embedding_dim)
end

function get_embedding(
    embeddings::AbstractMatrix{<:AbstractFloat},
    token_id::Integer
)::AbstractVector{<:AbstractFloat}
    row_index = token_id + 1
    return embeddings[row_index, :]
end

function initialize_output_layer(
    embedding_dim::Integer,
    vocab_size::Integer
)::Tuple{Matrix{Float32}, Vector{Float32}}
    weight_matrix = initialize_embeddings(vocab_size, embedding_dim)
    bias_vector = zeros(Float32, vocab_size)
    return (weight_matrix, bias_vector)
end

function forward_logits(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer
)::AbstractVector{<:AbstractFloat}
    embedding = get_embedding(embeddings, token_id)
    weighted = weights * embedding
    return weighted + bias
end

function softmax(
    logits::AbstractVector{<:AbstractFloat}
)::AbstractVector{<:AbstractFloat}
    max_logit = maximum(logits)
    adjusted = logits .- max_logit
    exponentials = exp.(adjusted)
    total = sum(exponentials)
    return exponentials ./ total
end

function predict_next_probabilities(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer
)::AbstractVector{<:AbstractFloat}
    logits = forward_logits(embeddings, weights, bias, token_id)
    return softmax(logits)
end

function neural_token_loss(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer
)::AbstractFloat
    next_probabilities = predict_next_probabilities(
        embeddings, weights, bias, token_id
    )
    target_probability = next_probabilities[target_id + 1]
    return negative_log_probability(target_probability)
end

function logsumexp(
    logits::AbstractVector{<:AbstractFloat}
)::AbstractFloat
    max = maximum(logits)
    adjusted = logits .- max
    exponentials = exp.(adjusted)
    sum_exp = sum(exponentials)
    return log(sum_exp) + max
end

function cross_entropy_loss(
    logits::AbstractVector{<:AbstractFloat},
    target_id::Integer
)::AbstractFloat
    logsum = logsumexp(logits)
    target_logit = logits[target_id + 1]
    return logsum - target_logit
end

function logit_gradients(
    logits::AbstractVector{<:AbstractFloat},
    target_id::Integer
)::AbstractVector{<:AbstractFloat}
    loss = logit -> cross_entropy_loss(logit, target_id)
    result = Zygote.gradient(loss, logits)
    return result[1]
end

function bias_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer
)::AbstractVector{<:AbstractFloat}
    loss = candidate_bias -> begin
        logits = forward_logits(
            embeddings, weights, candidate_bias, token_id
        )
        return cross_entropy_loss(logits, target_id)
    end

    return Zygote.gradient(loss, bias)[1]
end

function sgd_bias_step(
    bias::AbstractVector{<:AbstractFloat},
    gradients::AbstractVector{<:AbstractFloat},
    learning::Real
)::AbstractVector{<:AbstractFloat}
    return bias .- learning .* gradients
end

function weight_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer
)::AbstractMatrix{<:AbstractFloat}
    loss = candidate_weights -> begin
        logits = forward_logits(
            embeddings, candidate_weights, bias, token_id
        )
        return cross_entropy_loss(logits, target_id)
    end

    return Zygote.gradient(loss, weights)[1]
end

function embedding_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer
)::AbstractMatrix{<:AbstractFloat}
    loss = candidate_embeddings -> begin
        logits = forward_logits(
            candidate_embeddings, weights, bias, token_id
        )
        return cross_entropy_loss(logits, target_id)
    end

    return Zygote.gradient(loss, embeddings)[1]
end

function model_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer
)::Tuple{
    AbstractMatrix{<:AbstractFloat},
    AbstractMatrix{<:AbstractFloat},
    AbstractVector{<:AbstractFloat}
}
    loss = (candidate_embeddings, candidate_weights, candidate_bias) -> begin
        logits = forward_logits(
            candidate_embeddings,
            candidate_weights,
            candidate_bias,
            token_id
        )
        return cross_entropy_loss(logits, target_id)
    end

    embedding_grads, weight_grads, bias_grads =
    Zygote.gradient(loss, embeddings, weights, bias)

    return (embedding_grads, weight_grads, bias_grads)
end

function analytical_logit_gradients(
    logits::AbstractVector{<:AbstractFloat},
    target_id::Integer
)::AbstractVector{<:AbstractFloat}
    probabilities = softmax(logits)
    target_index = target_id + 1
    probabilities[target_index] -= 1
    return probabilities
end

function analytical_bias_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer
)::AbstractVector{<:AbstractFloat}
    logits = forward_logits(embeddings, weights, bias, token_id)
    return analytical_logit_gradients(logits, target_id)
end

function analytical_weight_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer
)::AbstractMatrix{<:AbstractFloat}
    logits = forward_logits(embeddings, weights, bias, token_id)
    gradients = analytical_logit_gradients(logits, target_id)
    target_embeddings = get_embedding(embeddings, token_id)

    return gradients * target_embeddings'
end

function analytical_embedding_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer
)::AbstractMatrix{<:AbstractFloat}
    gradient_matrix = zeros(eltype(embeddings), size(embeddings))
    logits_gradients = analytical_logit_gradients(
        forward_logits(embeddings, weights, bias, token_id),
        target_id
    )
    selected_embedding_gradient = weights' * logits_gradients
    gradient_matrix[token_id + 1, :] .= selected_embedding_gradient
    return gradient_matrix
end

function analytical_model_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer
)::Tuple{
    AbstractMatrix{<:AbstractFloat},
    AbstractMatrix{<:AbstractFloat},
    AbstractVector{<:AbstractFloat}
}
    logits = forward_logits(embeddings, weights, bias, token_id)
    bias_grads =  analytical_logit_gradients(logits, target_id)

    selected_embedding = get_embedding(embeddings, token_id)
    weight_grads = bias_grads * selected_embedding'

    embedding_grads = zeros(eltype(embeddings), size(embeddings))
    embedding_grads[token_id + 1, :] .= weights' * bias_grads
    return (embedding_grads, weight_grads, bias_grads)
end

function sgd_model_step(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    embedding_grads::AbstractMatrix{<:AbstractFloat},
    weight_grads::AbstractMatrix{<:AbstractFloat},
    bias_grads::AbstractVector{<:AbstractFloat},
    learning_rate::Real
)::Tuple{
    AbstractMatrix{<:AbstractFloat},
    AbstractMatrix{<:AbstractFloat},
    AbstractVector{<:AbstractFloat}
}
    updated_embeddings = embeddings .- learning_rate .* embedding_grads
    updated_weights = weights .- learning_rate .* weight_grads
    updated_bias = bias .- learning_rate .* bias_grads

    return (updated_embeddings, updated_weights, updated_bias)
end

function sparse_analytical_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    token_id::Integer,
    target_id::Integer
)::NamedTuple
    logits = forward_logits(embeddings, weights, bias, token_id)
    logit_grads = analytical_logit_gradients(logits, target_id)
    selected_embedding = get_embedding(embeddings, token_id)
    weight_grads = logit_grads * selected_embedding'
    embedding_grad = weights' * logit_grads
    row_index = token_id + 1
    return (;
        row_index,
        embedding_grad,
        weight_grads,
        bias_grads = logit_grads
    )
end

function sparse_sgd_model_step(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    gradients::NamedTuple,
    learning_rate::Real
)::Tuple{
    AbstractMatrix{<:AbstractFloat},
    AbstractMatrix{<:AbstractFloat},
    AbstractVector{<:AbstractFloat}
}
    updated_embeddings = copy(embeddings)
    updated_embeddings[gradients.row_index, :] .-= learning_rate .* gradients.embedding_grad
    updated_weights = weights .- learning_rate .* gradients.weight_grads
    updated_bias = bias .- learning_rate .* gradients.bias_grads
    return (updated_embeddings, updated_weights, updated_bias)
end

function sparse_sgd_model_step!(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    gradients::NamedTuple,
    learning_rate::Real
)::Nothing
    @views embeddings[gradients.row_index, :] .-= learning_rate .* gradients.embedding_grad
    weights .-= learning_rate .* gradients.weight_grads
    bias .-= learning_rate .* gradients.bias_grads
    return nothing
end


function batch_analytical_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer},
    target_tokens::AbstractVector{<:Integer}
)::NamedTuple

    isempty(input_tokens) &&
    throw(ArgumentError("Batch cannot be empty"))

    length(input_tokens) == length(target_tokens) ||
    throw(ArgumentError("Input and target lengths must match"))

    batch_size = length(input_tokens)
    embedding_grads = Dict{Int, Vector{Float32}}()
    weight_grads = zeros(Float32, size(weights))
    bias_grads = zeros(Float32, size(bias))

    for (input_id, target_id) in zip(input_tokens, target_tokens)
        gradients = sparse_analytical_gradients(
            embeddings,
            weights,
            bias,
            input_id,
            target_id
        )
        row_gradient = get!(embedding_grads, gradients.row_index) do
                zeros(Float32, size(embeddings, 2))
        end

        row_gradient .+= gradients.embedding_grad
        weight_grads .+= gradients.weight_grads
        bias_grads .+= gradients.bias_grads
    end

    for gradient in values(embedding_grads)
        gradient ./= batch_size
    end

    weight_grads ./= batch_size
    bias_grads ./= batch_size

    return (; embedding_grads, weight_grads, bias_grads)
end

function batch_sgd_model_step!(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    gradients::NamedTuple,
    learning_rate::Real
)::Nothing
    for (row_index, row_gradient) in gradients.embedding_grads
        @views embeddings[row_index, :] .-= learning_rate .* row_gradient
    end

    weights .-= learning_rate .* gradients.weight_grads
    bias .-= learning_rate .* gradients.bias_grads
    return nothing
end
