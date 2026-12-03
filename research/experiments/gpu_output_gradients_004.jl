
using CUDA
using LinearAlgebra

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
