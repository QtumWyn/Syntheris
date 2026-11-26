function batch_forward_logits(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer}
)::AbstractMatrix{<:AbstractFloat}
    isempty(input_tokens) &&
    throw(ArgumentError("Batch cannot be empty"))

    row_indices = input_tokens .+ 1
    embedding_rows = embeddings[row_indices, :]
    batch_embeddings = permutedims(embedding_rows)

    weighted = weights * batch_embeddings
    logit_matrix = weighted .+ reshape(bias, :, 1)
    return logit_matrix
end

function batch_logit_gradients(
    logits::AbstractMatrix{<:AbstractFloat},
    target_tokens::AbstractVector{<:Integer}
)::AbstractMatrix{<:AbstractFloat}
    isempty(target_tokens) && throw(ArgumentError("Training dataset cannot be empty"))
    size(logits, 2) == length(target_tokens) ||
    throw(ArgumentError("Number of columns in matrix must equal the number of targets"))

    column_maxima = maximum(logits; dims=1)
    exponentials = exp.(logits .- column_maxima)
    column_sums = sum(exponentials; dims=1)
    probabilities = exponentials ./ column_sums

    for (column_index, token) in enumerate(target_tokens)
        probabilities[token + 1, column_index] -= 1
    end
    return probabilities
end


function vectorized_output_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer},
    target_tokens::AbstractVector{<:Integer}
)::NamedTuple
    (isempty(target_tokens) || isempty(input_tokens)) &&
        throw(ArgumentError("Input and Target vectors cannot be empty"))
    length(input_tokens) == length(target_tokens) ||
        throw(ArgumentError("Number of inputs must equal the number of targets"))

    batch_size = length(input_tokens)
    row_indices = input_tokens .+ 1
    embedding_rows = embeddings[row_indices, :]
    batch_embeddings = permutedims(embedding_rows)
    logits = batch_forward_logits(embeddings, weights, bias, input_tokens)
    logit_grads = batch_logit_gradients(logits, target_tokens)

    weight_grads = (logit_grads * batch_embeddings') ./ batch_size
    total_logit_grads = sum(logit_grads; dims=2)
    bias_grads = vec(total_logit_grads) ./ batch_size

    return (; weight_grads, bias_grads)
end

function vectorized_embedding_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer},
    target_tokens::AbstractVector{<:Integer}
)::Dict{Int, Vector{Float32}}
    (isempty(target_tokens) || isempty(input_tokens)) &&
        throw(ArgumentError("Input and Target vectors cannot be empty"))
    length(input_tokens) == length(target_tokens) ||
        throw(ArgumentError("Number of inputs must equal the number of targets"))

    batch_size = length(input_tokens)
    logits = batch_forward_logits(embeddings, weights, bias, input_tokens)
    logit_grads = batch_logit_gradients(logits, target_tokens)
    embedding_columns = (weights' * logit_grads) ./ batch_size
    embedding_grads = Dict{Int, Vector{Float32}}()

    for (column_index, token_id) in enumerate(input_tokens)
        row_index = token_id + 1
        row_gradient = get!(embedding_grads, row_index) do
            zeros(Float32, size(embeddings, 2))
        end
        @views row_gradient .+= embedding_columns[:, column_index]
    end
    return embedding_grads
end

function vectorized_batch_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer},
    target_tokens::AbstractVector{<:Integer}
)::NamedTuple
    (isempty(target_tokens) || isempty(input_tokens)) &&
        throw(ArgumentError("Input and Target vectors cannot be empty"))
    length(input_tokens) == length(target_tokens) ||
        throw(ArgumentError("Number of inputs must equal the number of targets"))

    batch_size = length(input_tokens)

    # 2. Gather embeddings (D × B).
    row_indices = input_tokens .+ 1
    batch_embeddings = permutedims(embeddings[row_indices, :])

    # 3. One forward pass. (V x B)
    logits = weights * batch_embeddings .+ reshape(bias, :, 1)

    # 4. One backward softmax pass. (V x B)
    logit_grads = batch_logit_gradients(logits, target_tokens)

    # Compute average weight gradients.
    # G * H' / B
    weight_grads = (logit_grads * batch_embeddings') ./ batch_size

    # Compute average bias gradients.
    # Sum G across columns, reshape to vector, divide by B.
    bias_grads = vec(sum(logit_grads; dims=2)) ./ batch_size

    # Compute embedding gradient columns.
    # W' * G / B
    embedding_columns = (weights' * logit_grads) ./ batch_size
    embedding_grads = Dict{Int, Vector{Float32}}()

    for (column_index, token_id) in enumerate(input_tokens)
        row_index = token_id + 1
        row_gradient = get!(embedding_grads, row_index) do
            zeros(Float32, size(embeddings, 2))
        end
        @views row_gradient .+= embedding_columns[:, column_index]
    end

    return (; embedding_grads, weight_grads, bias_grads)
end

function batch_cross_entropy_loss(
    logits::AbstractMatrix{<:AbstractFloat},
    target_tokens::AbstractVector{<:Integer}
)::Float64
    isempty(target_tokens) && throw(ArgumentError("Training dataset cannot be empty"))
    size(logits, 2) == length(target_tokens) ||
        throw(ArgumentError("Number of columns in matrix must equal the number of targets"))

    column_maxima = maximum(logits; dims=1)
    shifted = logits .- column_maxima
    log_partition = column_maxima .+ log.(sum(exp.(shifted); dims=1))
    total_loss = 0.0

    # 4. Calculate each example's cross-entropy.
    for (column_index, target_id) in enumerate(target_tokens)
        row_index = target_id + 1
        target_logit = logits[row_index, column_index]
        total_loss += log_partition[1, column_index] - target_logit
    end
    mean_loss = total_loss / length(target_tokens)
    return mean_loss
end

function vectorized_batch_loss_and_gradients(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer},
    target_tokens::AbstractVector{<:Integer}
)::NamedTuple
    (isempty(target_tokens) || isempty(input_tokens)) &&
        throw(ArgumentError("Input and Target vectors cannot be empty"))
    length(input_tokens) == length(target_tokens) ||
        throw(ArgumentError("Number of inputs must equal the number of targets"))

    batch_size = length(input_tokens)
    row_indices = input_tokens .+ 1
    batch_embeddings = permutedims(embeddings[row_indices, :])
    logits = weights * batch_embeddings .+ reshape(bias, :, 1)

    (; loss, logit_grads) = batch_softmax_loss_and_gradients(logits, target_tokens)

    weight_grads = (logit_grads * batch_embeddings') ./ batch_size
    bias_grads = vec(sum(logit_grads; dims=2)) ./ batch_size
    embedding_columns = (weights' * logit_grads) ./ batch_size

    embedding_grads = Dict{Int, Vector{Float32}}()

    for (column_index, token_id) in enumerate(input_tokens)
        row_index = token_id + 1
        row_gradient = get!(embedding_grads, row_index) do
            zeros(Float32, size(embeddings, 2))
        end
        @views row_gradient .+= embedding_columns[:, column_index]
    end

    return (; loss, embedding_grads, weight_grads, bias_grads)
end

function batch_softmax_loss_and_gradients(
    logits::AbstractMatrix{<:AbstractFloat},
    target_tokens::AbstractVector{<:Integer}
)::NamedTuple
    isempty(target_tokens) && throw(ArgumentError("Training dataset cannot be empty"))
    size(logits, 2) == length(target_tokens) ||
        throw(ArgumentError("Number of columns in matrix must equal the number of targets"))

    column_maxima = maximum(logits; dims=1)
    shifted = logits .- column_maxima
    exponentials = exp.(shifted)
    column_sums = sum(exponentials; dims=1)
    probabilities = exponentials ./ column_sums
    total_loss = 0.0

    for (column_index, token) in enumerate(target_tokens)
        row_index = token + 1
        target_shifted_logit = shifted[row_index, column_index]
        example_loss = log(column_sums[1, column_index]) -
        target_shifted_logit
        total_loss += example_loss
    end

    loss = total_loss / length(target_tokens)

    for (column_index, token) in enumerate(target_tokens)
        probabilities[token + 1, column_index] -= 1
    end
    logit_grads = probabilities

    return (; loss, logit_grads)
end
