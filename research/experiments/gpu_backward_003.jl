# Syntheris · GPU Experiment 003
# Lesson 25.4: Stable GPU softmax and cross-entropy logit gradients.
#
# Compare against SyntherisML.batch_logit_gradients without modifying the
# library or requiring CPU scalar indexing into CuArrays.
#
# Execute directly to run the companion tests:
#   julia --project=core/SyntherisML research/experiments/gpu_backward_003.jl
#
# Or include this file to make the functions available to another experiment.

using CUDA

CUDA.functional() || error("CUDA is not functional on this system")
CUDA.allowscalar(false)

"""
    prepare_gpu_target_ids(target_tokens, vocab_size)::CuArray{Int32,1}

Validate **zero-based** target IDs on the CPU, then upload them to GPU memory.
Call this once *before* benchmarking repeated GPU operations to exclude upload
costs from GPU-compute measurements.
"""
function prepare_gpu_target_ids(
    target_tokens::AbstractVector{<:Integer},
    vocab_size::Integer,
)::CuArray{Int32,1}
    target_tokens isa CuArray && throw(ArgumentError(
        "prepare_gpu_target_ids expects CPU target IDs; targets are already on the GPU",
    ))
    vocab_size > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    vocab_size <= typemax(Int32) || throw(ArgumentError("Vocabulary exceeds Int32 index range"))
    isempty(target_tokens) && throw(ArgumentError("Target batch cannot be empty"))

    for id in target_tokens
        0 <= id < vocab_size || throw(ArgumentError(
            "Target ID $id is outside the zero-based vocabulary range 0:$(vocab_size - 1)",
        ))
    end

    return CuArray(Int32.(target_tokens))
end

"""
    gpu_batch_logit_gradients(logits::CuArray{T,2}, gpu_targets::CuArray{I,1})

Return `softmax(logits; dims=1) - onehot(gpu_targets)` entirely on the GPU.

Dimensions: `logits` is V x B and `gpu_targets` has length B. IDs are zero-based.
This *fast* overload assumes `gpu_targets` contains valid IDs in `0:V-1`.
Prepare targets with `prepare_gpu_target_ids` to validate them once, rather
than transferring them or synchronizing for validation on every training step.

This intentionally materializes a V x B Boolean target mask. It establishes a
correct high-level CUDA.jl baseline; future lessons can fuse away the mask.
The result is P - Y, **not divided by batch size** (matches the CPU function).
"""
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

"""
    gpu_batch_logit_gradients(logits::CuArray{T,2}, cpu_targets::AbstractVector)

Convenience overload for CPU-resident target IDs. **Includes an upload** each
call. Use `prepare_gpu_target_ids` plus the GPU-target overload for benchmarks
and GPU training, where target IDs should stay resident on the device.
"""
function gpu_batch_logit_gradients(
    logits::CuArray{T,2},
    cpu_targets::AbstractVector{<:Integer},
)::CuArray{T,2} where {T<:AbstractFloat}
    size(logits, 2) == length(cpu_targets) || throw(ArgumentError(
        "Logit column count does not match target count",
    ))
    gpu_targets = prepare_gpu_target_ids(cpu_targets, size(logits, 1))
    return gpu_batch_logit_gradients(logits, gpu_targets)
end

# Running this source file directly launches the complete regression suite.
# Including it from the benchmark or test files does not launch tests twice.
if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    include(joinpath(@__DIR__, "gpu_backward_003_tests.jl"))
end
