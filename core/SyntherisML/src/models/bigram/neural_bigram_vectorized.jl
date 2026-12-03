function batch_forward_logits(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer}
)::AbstractMatrix{<:AbstractFloat}
    isempty(input_tokens) && throw(ArgumentError("Batch cannot be empty"))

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
        example_loss = log(column_sums[1, column_index]) - target_shifted_logit
        total_loss += example_loss
    end

    loss = total_loss / length(target_tokens)

    for (column_index, token) in enumerate(target_tokens)
        probabilities[token + 1, column_index] -= 1
    end
    logit_grads = probabilities

    return (; loss, logit_grads)
end

function batch_softmax_loss_and_gradients!(
    gradient_buffer::AbstractMatrix{<:AbstractFloat},
    logits::AbstractMatrix{<:AbstractFloat},
    target_tokens::AbstractVector{<:Integer}
)::Float64
    isempty(target_tokens) && throw(ArgumentError("Training dataset cannot be empty"))
    size(logits, 2) == length(target_tokens) || throw(DimensionMismatch(
        "Target count must match the logits column count"
    ))

    size(gradient_buffer) == size(logits) || throw(DimensionMismatch(
        "Expected buffer shape $(size(logits)), " *
        "got $(size(gradient_buffer))"
    ))

    # Copy logits into the reusable buffer.
    gradient_buffer .= logits
    column_maxima = maximum(gradient_buffer; dims=1)

    # Shift logits in place.
    gradient_buffer .-= column_maxima

    # Exponentiate in place.
    gradient_buffer .= exp.(gradient_buffer)

    # Calculate normalization terms.
    column_sums = sum(gradient_buffer; dims=1)
    total_loss = 0.0

    # Calculate mean cross-entropy loss.
    # Use logits, column_maxima,
    # column_sums, and target_tokens.
    for (column_index, token) in enumerate(target_tokens)
        row_index = token + 1

        target_shifted_logit =
        logits[row_index, column_index] -
        column_maxima[1, column_index]

        total_loss +=
        log(column_sums[1, column_index]) -
        target_shifted_logit
    end

    # Normalize gradient_buffer in place.
    gradient_buffer./= column_sums

    # Subtract 1 at the appropriate target
    # position in each column.
    for (column_index, token) in enumerate(target_tokens)
        gradient_buffer[token + 1, column_index] -= 1
    end

    loss = total_loss / length(target_tokens)
    return loss
end

function batch_forward_logits!(
    logits::AbstractMatrix{<:AbstractFloat},
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer}
)::Nothing
    isempty(input_tokens) && throw(ArgumentError("Training dataset cannot be empty"))
    expected_shape = (size(weights, 1), length(input_tokens))

    size(logits) == expected_shape ||
        throw(DimensionMismatch(
            "Expected logits shape $expected_shape, got $(size(logits))"
        ))

    # 2. Gather selected embeddings.
    # Expected shape: D × B
    row_indices = input_tokens .+ 1
    batch_embeddings = permutedims(embeddings[row_indices, :])

    # 3. Multiply into the existing logits matrix.
    mul!(logits, weights, batch_embeddings)

    # 4. Add bias IN PLACE.
    logits .+= reshape(bias, :, 1)

    return nothing
end

function gather_embeddings!(
    buffer::AbstractMatrix{<:AbstractFloat},
    embeddings::AbstractMatrix{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer}
)::Nothing
    isempty(input_tokens) && throw(ArgumentError("Training dataset cannot be empty"))
    expected_shape = (size(embeddings, 2), length(input_tokens))
    size(buffer) != expected_shape && throw(DimensionMismatch("Buffer dimensions do not match the expected shape"))

    for (column_index, token_id) in enumerate(input_tokens)
        row_index = token_id + 1
        @views buffer[:, column_index] .= embeddings[row_index, :]
    end
    return nothing
end

function batch_forward_logits!(
    logits::AbstractMatrix{<:AbstractFloat},
    batch_embeddings::AbstractMatrix{<:AbstractFloat},
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer}
)::Nothing
    isempty(input_tokens) && throw(ArgumentError("Training dataset cannot be empty"))
    expected_shape = (size(weights, 1), length(input_tokens))
    size(logits) == expected_shape ||
    throw(DimensionMismatch(
        "Expected logits shape $expected_shape, got $(size(logits))"
    ))

    # Fill batch_embeddings using
    # gather_embeddings!()
    gather_embeddings!(batch_embeddings, embeddings, input_tokens)

    # Multiply weights by batch_embeddings
    # directly into logits using mul!().
    mul!(logits, weights, batch_embeddings)
    # Add the bias to every column in place.
    logits .+= reshape(bias, :, 1)
    return nothing
end

function batch_logit_gradients!(
    gradient_buffer::AbstractMatrix{<:AbstractFloat},
    logits::AbstractMatrix{<:AbstractFloat},
    target_tokens::AbstractVector{<:Integer}
)::Nothing
    isempty(target_tokens) && throw(ArgumentError("Training dataset cannot be empty"))
    size(logits, 2) == length(target_tokens) ||
        throw(ArgumentError("Target count does not match batch size"))

    size(gradient_buffer) == size(logits) || throw(DimensionMismatch(
        "Expected gradient buffer shape $(size(logits)), got $(size(gradient_buffer))"
    ))

    gradient_buffer .= logits
    # Calculate column-wise maxima.
    column_maxima = maximum(gradient_buffer; dims=1)

    # Subtract maxima IN PLACE.
    gradient_buffer .-= column_maxima

    # Exponentiate IN PLACE.
    gradient_buffer .= exp.(logits .- column_maxima)

    # Calculate column sums.
    column_sums = sum(gradient_buffer; dims=1)

    # Normalize IN PLACE.
    gradient_buffer ./= column_sums

    # Subtract 1 from each target probability.
    for (column_index, token) in enumerate(target_tokens)
        gradient_buffer[token + 1, column_index] -= 1
    end

    return nothing
end

function batch_output_gradients!(
    weight_grad_buffer::AbstractMatrix{<:AbstractFloat},
    bias_grad_buffer::AbstractVector{<:AbstractFloat},
    logit_grads::AbstractMatrix{<:AbstractFloat},
    batch_embeddings::AbstractMatrix{<:AbstractFloat}
)::Nothing
    # Matrix shapes:
    # logit_grads:       V × B
    # batch_embeddings:  D × B
    # weight_grad_buffer: V × D
    # bias_grad_buffer:   V
    vocab_size = size(logit_grads, 1)
    batch_size = size(logit_grads, 2)
    embedding_dim = size(batch_embeddings, 1)
    batch_size > 0 || throw(ArgumentError("Batch size must be positive"))
    size(batch_embeddings, 2) == batch_size || throw(DimensionMismatch(
        "Expected $batch_size embedding columns, " *
        "got $(size(batch_embeddings, 2))"
    ))
    expected_weight_shape = (vocab_size, embedding_dim)
    size(weight_grad_buffer) == expected_weight_shape || throw(DimensionMismatch(
        "Expected weight gradient shape $expected_weight_shape, " *
        "got $(size(weight_grad_buffer))"
    ))
    length(bias_grad_buffer) == vocab_size || throw(DimensionMismatch(
        "Expected bias gradient length $vocab_size, " *
        "got $(length(bias_grad_buffer))"
    ))

    # Calculate output-weight gradients using mul!().
    # Transpose batch_embeddings.
    mul!(weight_grad_buffer, logit_grads , batch_embeddings')

    # Divide weight_grad_buffer by batch_size IN PLACE.
    weight_grad_buffer ./= batch_size

    # Calculate average bias gradients directly
    # into bias_grad_buffer without replacing it.
    for row in eachindex(bias_grad_buffer)
        bias_grad_buffer[row] = sum(@view logit_grads[row, :]) / batch_size
    end
    return nothing
end

function batch_embedding_gradient_columns!(
    gradient_buffer::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    logit_grads::AbstractMatrix{<:AbstractFloat}
)::Nothing
    # Shapes:
    # weights:         V × D
    # logit_grads:     V × B
    # gradient_buffer: D × B
    batch_size = size(logit_grads, 2)
    vocab_size = size(logit_grads, 1)
    batch_size > 0 || throw(ArgumentError("Batch size must be positive"))

    # Validate that the vocabulary dimensions
    # of weights and logit_grads match.
    size(weights, 1) == vocab_size || throw(DimensionMismatch(
        "Expected weights to have $vocab_size vocabulary rows, " *
        "got $(size(weights, 1))"
    ))

    # Validate the destination buffer shape.
    # Expected: D × B
    expected_shape = (size(weights, 2), batch_size)
    size(gradient_buffer) == expected_shape || throw(DimensionMismatch(
        "Expected embedding gradient buffer shape $expected_shape, " *
        "got $(size(gradient_buffer))"
    ))

    # Compute W' * G
    mul!(gradient_buffer, weights', logit_grads)

    # Divide the gradient buffer by batch_size
    # without allocating a replacement matrix.
    gradient_buffer ./= batch_size
    return nothing
end

function scatter_embedding_gradients!(
    embedding_grad_buffer::AbstractMatrix{<:AbstractFloat},
    embedding_columns::AbstractMatrix{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer}
)::Nothing
    # Shapes:
    # embedding_grad_buffer: V × D
    # embedding_columns:     D × B
    # input_tokens:          B
    vocab_size, embedding_dim = size(embedding_grad_buffer)
    batch_size = length(input_tokens)

    # Validate positive batch size and dimensions.
    # Also reject out-of-range token IDs.
    batch_size > 0 || throw(ArgumentError("Batch size must be positive"))
    size(embedding_columns, 1) == embedding_dim || throw(DimensionMismatch(
        "Expected embedding dimension $embedding_dim, " *
        "got $(size(embedding_columns, 1))"
    ))
    size(embedding_columns, 2) == batch_size || throw(DimensionMismatch(
        "Expected $batch_size gradient columns, " *
        "got $(size(embedding_columns, 2))"
    ))
    all(id -> 0 <= id < vocab_size, input_tokens) || throw(ArgumentError(
        "Token IDs must be between 0 and $(vocab_size - 1)"
    ))

    # Reset the entire reusable gradient buffer.
    fill!(embedding_grad_buffer, 0)

    for (column_index, token_id) in enumerate(input_tokens)
        row_index = token_id + 1

        # Accumulate the current gradient column
        # into the corresponding embedding row.
        @views embedding_grad_buffer[row_index, :] .+= embedding_columns[:, column_index]
    end
    return nothing
end