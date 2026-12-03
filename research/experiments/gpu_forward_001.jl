using CUDA
using LinearAlgebra
using Test
using BenchmarkTools

CUDA.functional() ||
error("CUDA is not functional on this system")

# Prevent accidental CPU-style scalar indexing
# into GPU arrays.
CUDA.allowscalar(false)

# ======================================
# 1. CPU reference
# ======================================

weights = Float32.([
    1 0
    0 1
    1 1
])

batch_embeddings = Float32.([
    1 5 1 3
    2 6 2 4
])

bias = Float32.([0.5, -1.0, 2.0])

cpu_logits = weights * batch_embeddings .+
reshape(bias, :, 1)

# ======================================
# 2. Move arrays to GPU
# ======================================

# Convert weights to a CuArray.
gpu_weights = CuArray(weights)

# Convert batch_embeddings to a CuArray.
gpu_batch_embeddings = CuArray(batch_embeddings)

# Convert bias to a CuArray.
gpu_bias = CuArray(bias)

# ======================================
# 3. GPU forward pass
# ======================================

# Compute GPU logits using the same
# matrix multiplication and bias broadcast.
gpu_logits = gpu_weights * gpu_batch_embeddings .+
reshape(gpu_bias, :, 1)

# ======================================
# 4. Bring results back to CPU
# ======================================

# Convert the GPU logits into a CPU Array.
recovered_gpu_logits = Array(gpu_logits)
# ======================================
# 5. Numerical parity tests
# ======================================

@test size(cpu_logits) == (3, 4)

# Compare CPU and GPU logits using isapprox().
# Suggested atol=1e-5, rtol=1e-5.
@test isapprox(
    recovered_gpu_logits,
    cpu_logits;
        atol=1e-5,
        rtol=1e-5
)

@testset "Syntheris GPU forward-pass parity" begin
    # CPU reference
    @test size(cpu_logits) == (3, 4)

    # GPU output dimensions
    @test size(gpu_logits) == (3, 4)

    # GPU array type
    @test gpu_logits isa CuArray

    # GPU computations retain Float32 precision
    @test eltype(gpu_logits) == Float32

    # GPU and CPU numerical equivalence
    @test isapprox(
        recovered_gpu_logits,
        cpu_logits;
            atol=1e-5,
            rtol=1e-5
    )

    # Ensure all outputs are finite
    @test all(isfinite, recovered_gpu_logits)

    @test isapprox(
        recovered_gpu_logits,
        Float32.([
            1.5   5.5   1.5   3.5
            1.0   5.0   1.0   3.0
            5.0  13.0   5.0   9.0
        ]);
            atol=1e-5
    )
end

function forward_into!(dest, W, H, b)::Nothing
    mul!(dest, W, H)
    dest .+= reshape(b, :, 1)
    return nothing
end

function gpu_forward_synced!(dest, W, H, b)::Nothing
    CUDA.@sync begin
        forward_into!(dest, W, H, b)
    end
    return nothing
end

cpu_dest = similar(cpu_logits)
gpu_dest = similar(gpu_logits)

# Warm up both implementations.
forward_into!(cpu_dest, weights, batch_embeddings, bias)

CUDA.@sync forward_into!(
    gpu_dest, gpu_weights, gpu_batch_embeddings, gpu_bias
)

@test isapprox(Array(gpu_dest), cpu_dest; atol=1e-5, rtol=1e-5)

println("\n=== CPU FORWARD PASS ===")

@btime forward_into!(
    $cpu_dest, $weights, $batch_embeddings, $bias
) evals=1 samples=30

println("\n=== GPU FORWARD PASS ===")

@btime gpu_forward_synced!(
    $gpu_dest,
    $gpu_weights,
    $gpu_batch_embeddings,
    $gpu_bias
) evals=1 samples=30

println("GPU forward-pass parity verified! 🦇")
