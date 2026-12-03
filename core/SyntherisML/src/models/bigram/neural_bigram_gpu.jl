function gpu_embedding_gradients(
    weights::CuArray{T,2},
    logit_grads::CuArray{T,2},
    input_tokens::CuArray{I,1}
)::CuArray{T,2} where {T<:AbstractFloat,I<:Integer}
    vocab_size, embedding_dim = size(weights)
    gradient_vocab_size, batch_size = size(logit_grads)
    vocab_size > 0 || throw(ArgumentError("Vocabulary size must be greater than zero"))
    embedding_dim > 0 || throw(ArgumentError("Embedding dimension must be greater than zero"))
    batch_size > 0 || throw(ArgumentError("Batch size must be greater than zero"))
    gradient_vocab_size == vocab_size || throw(DimensionMismatch(
        "Logit gradients have $gradient_vocab_size rows, " *
        "but weights require $vocab_size"
    ))
    length(input_tokens) == batch_size || throw(DimensionMismatch(
        "Expected $batch_size input tokens, " *
        "received $(length(input_tokens))"
    ))
    minimum(input_tokens) >= 0 || throw(ArgumentError(
        "Input token IDs cannot be negative"
    ))
    maximum(input_tokens) < vocab_size || throw(ArgumentError(
        "Input token IDs must be in the range " *
        "[0, $(vocab_size - 1)]"
    ))
    CUDA.allowscalar(false)

    # multiply W^T by G
    embedding_columns = (weights' * logit_grads) ./ T(batch_size)

    row_ids = CuArray(Int32.(collect(0:(vocab_size - 1))))
    row_grid = reshape(row_ids, :, 1)
    token_grid = reshape(input_tokens, 1, :)

    # Use broadcasted equality (.==) to compare row_grid and token_grid
    # Convert the Boolean matrix into floating-point type T using broadcasting.
    selection_matrix = T.(row_grid .== token_grid)
    return selection_matrix * embedding_columns'
end

function gpu_batch_logit_gradients(
    logits::CuArray{T,2},
    gpu_targets::CuArray{I,1},
)::CuArray{T,2} where {T<:AbstractFloat,I<:Integer}
    vocab_size, batch_size = size(logits)
    vocab_size > 0 || throw(ArgumentError("Logits must have at least one vocabulary row"))
    batch_size > 0 || throw(ArgumentError("Logit batch cannot be empty"))
    length(gpu_targets) == batch_size || throw(ArgumentError(
        "Logits contain $batch_size columns but targets contain $(length(gpu_targets)) entries",
    ))
    vocab_size <= typemax(Int32) || throw(ArgumentError("Vocabulary exceeds Int32 index range"))

    # Stable softmax. CUDA.jl executes these reductions and broadcasts on GPU.
    column_maxima = maximum(logits; dims=1)             # 1 x B CuArray
    exponentials = exp.(logits .- column_maxima)        # V x B CuArray
    column_sums = sum(exponentials; dims=1)             # 1 x B CuArray
    probabilities = exponentials ./ column_sums         # V x B CuArray

    # Broadcast a V x 1 row-index vector against 1 x B target IDs.
    # Produces a GPU-resident V x B Boolean mask, not CPU scalar indexing.
    gpu_row_ids = CuArray(Int32.(collect(0:(vocab_size - 1))))
    target_mask = reshape(gpu_row_ids, vocab_size, 1) .==
    reshape(gpu_targets, 1, batch_size)

    return probabilities .- target_mask
end

function gpu_output_gradients(
    logit_grads::CuArray{T,2},
    batch_embeddings::CuArray{T,2}
)::NamedTuple where {T<:AbstractFloat}

    batch_size = size(logit_grads, 2)

    batch_size > 0 ||
    throw(ArgumentError("Batch cannot be empty"))

    size(batch_embeddings, 2) == batch_size ||
    throw(DimensionMismatch(
        "Logit gradients and embeddings must share batch size"
    ))

    # ∇W = G * Hᵀ / B
    weight_grads = (
    logit_grads * batch_embeddings'
    ) ./ T(batch_size)

    # ∇b = sum(G, dims=2) / B
    bias_grads = vec(
        sum(logit_grads; dims=2)
    ) ./ T(batch_size)

    return (; weight_grads, bias_grads)
end