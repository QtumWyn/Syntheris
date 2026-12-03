
using CUDA
using LinearAlgebra
using BenchmarkTools
using Random
using Statistics
using Printf
using Test

# ==========================================
# Configuration
# ==========================================

CUDA.functional() ||
error("CUDA is not functional on this system")

CUDA.allowscalar(false)

rng = MersenneTwister(42)

configurations = [
    (3, 2, 4),
    (65, 16, 256),
    (512, 128, 256),
    (2048, 256, 512),
    (4096, 512, 1024)
]

println("=== SYNTHERIS GPU CROSSOVER EXPERIMENT ===")
println("Julia version: ", VERSION)
println("Julia threads: ", Threads.nthreads())
println("BLAS threads:  ", BLAS.get_num_threads())
println("CUDA device:   ", CUDA.device())
println("Precision:     Float32")

# ==========================================
# CPU / GPU forward-pass functions
# ==========================================

function forward_into!(
destination,
weights,
embeddings,
bias
)::Nothing
    mul!(destination, weights, embeddings)
    destination .+= reshape(bias, :, 1)
    return nothing
end

function gpu_forward_synced!(
destination,
weights,
embeddings,
bias
)::Nothing
    CUDA.@sync begin
        forward_into!(
            destination, weights, embeddings, bias
        )
    end
    return nothing
end

results = NamedTuple[]

# ==========================================
# Benchmark configurations
# ==========================================

@testset "CPU / GPU forward-pass parity" begin

    for (vocab_size, embedding_dim, batch_size) in configurations

        println("\n" * "="^65)

        @printf(
        "V=%d | D=%d | B=%d\n",
        vocab_size, embedding_dim, batch_size
        )

        println("="^65)

        # ----------------------------------
        # 1. Initialize CPU matrices
        # ----------------------------------

        cpu_weights = randn(
            rng, Float32, vocab_size, embedding_dim
        )

        cpu_embeddings = randn(
            rng, Float32, embedding_dim, batch_size
        )

        cpu_bias = randn(rng, Float32, vocab_size)

        cpu_output = zeros(
            Float32, vocab_size, batch_size
        )

        # ----------------------------------
        # 2. Transfer data to GPU
        # ----------------------------------

        gpu_weights = CuArray(cpu_weights)
        gpu_embeddings = CuArray(cpu_embeddings)
        gpu_bias = CuArray(cpu_bias)

        gpu_output = CUDA.zeros(
            Float32, vocab_size, batch_size
        )

        # ----------------------------------
        # 3. Warm up both implementations
        # ----------------------------------

        forward_into!(
            cpu_output,
            cpu_weights,
            cpu_embeddings,
            cpu_bias
        )

        gpu_forward_synced!(
            gpu_output,
            gpu_weights,
            gpu_embeddings,
            gpu_bias
        )

        # ----------------------------------
        # 4. Verify numerical parity
        # ----------------------------------

        recovered = Array(gpu_output)

        @test size(recovered) == size(cpu_output)

        @test isapprox(
            recovered,
            cpu_output;
                atol=2e-3,
                rtol=2e-4
        )

        @test all(isfinite, recovered)

        max_error = maximum(
            abs.(recovered .- cpu_output)
        )

        @printf(
        "Maximum absolute error: %.8f\n",
        max_error
        )

        # ----------------------------------
        # 5. CPU benchmark
        # ----------------------------------

        cpu_trial = @benchmark forward_into!(
            $cpu_output,
            $cpu_weights,
            $cpu_embeddings,
            $cpu_bias
        ) evals=1 samples=20

        # ----------------------------------
        # 6. GPU benchmark
        # ----------------------------------

        gpu_trial = @benchmark gpu_forward_synced!(
            $gpu_output,
            $gpu_weights,
            $gpu_embeddings,
            $gpu_bias
        ) evals=1 samples=20

        # ----------------------------------
        # 7. Performance calculations
        # ----------------------------------

        cpu_time = median(cpu_trial).time
        gpu_time = median(gpu_trial).time

        speedup = cpu_time / gpu_time

        # Approximate multiply-add FLOP count.
        flops = 2.0 * vocab_size *
        embedding_dim * batch_size

        cpu_gflops = flops / cpu_time
        gpu_gflops = flops / gpu_time

        @printf("\nCPU time:    %.3f ms\n", cpu_time / 1e6)
        @printf("GPU time:    %.3f ms\n", gpu_time / 1e6)
        @printf("GPU speedup: %.3fx\n", speedup)

        @printf("\nCPU GFLOP/s: %.3f\n", cpu_gflops)
        @printf("GPU GFLOP/s: %.3f\n", gpu_gflops)

        println(
            speedup > 1 ?
            "Winner: GPU ⚡" :
            "Winner: CPU 🦇"
        )

        push!(results, (
        vocab_size = vocab_size,
        embedding_dim = embedding_dim,
        batch_size = batch_size,
        cpu_ms = cpu_time / 1e6,
        gpu_ms = gpu_time / 1e6,
        speedup = speedup,
        cpu_gflops = cpu_gflops,
        gpu_gflops = gpu_gflops,
        max_error = max_error
        ))
    end
end

# ==========================================
# Final summary
# ==========================================

println("\n" * "="^90)
println("SYNTHERIS CPU VS GPU CROSSOVER RESULTS")
println("="^90)

@printf(
"%7s %7s %7s %12s %12s %12s\n",
"V", "D", "B",
"CPU (ms)", "GPU (ms)", "GPU Speedup"
)

println("-"^90)

for r in results
    @printf(
    "%7d %7d %7d %12.4f %12.4f %11.3fx\n",
    r.vocab_size,
    r.embedding_dim,
    r.batch_size,
    r.cpu_ms,
    r.gpu_ms,
    r.speedup
    )
end

# ==========================================
# Locate first GPU victory
# ==========================================

first_gpu_win = findfirst(
    r -> r.speedup > 1,
    results
)

println("\n=== CROSSOVER ANALYSIS ===")

if first_gpu_win === nothing
    println(
        "GPU did not outperform CPU " *
        "in the tested configurations."
    )
else
    winner = results[first_gpu_win]

    println("First tested GPU victory:")

    @printf(
    "V=%d, D=%d, B=%d\n",
    winner.vocab_size,
    winner.embedding_dim,
    winner.batch_size
    )

    @printf(
    "GPU speedup: %.3fx\n",
    winner.speedup
    )
end

println("\nExperiment complete! 🦇💜⚡")
