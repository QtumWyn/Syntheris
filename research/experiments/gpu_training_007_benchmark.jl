
using CUDA
using SyntherisML
using BenchmarkTools
using LinearAlgebra
using Random
using Statistics
using Printf
using Test

CUDA.functional() || error("CUDA is unavailable")
CUDA.allowscalar(false)

# ==========================================
# Benchmark configuration
# ==========================================

rng = MersenneTwister(2026)
learning_rate = 0.01f0

configurations = [
    (65, 16, 256),
    (512, 128, 256),
    (2048, 256, 512),
]

println("=== SYNTHERIS FULL GPU TRAINING BENCHMARK 007 ===")

println("Julia version: ", VERSION)
println("Julia threads: ", Threads.nthreads())
println("BLAS threads:  ", BLAS.get_num_threads())
println("CUDA device:   ", CUDA.device())
println("Precision:     Float32")
println("Benchmark samples: 12")
println("Parameter resets included in timing: no")
println("CPU/GPU array transfers included: no")
println("GPU synchronization included: yes")

# ==========================================
# Synchronized GPU training wrapper
# ==========================================

function synced_gpu_training_step!(
E, W, b, inputs, targets, eta
)::Nothing
    CUDA.@sync begin
        SyntherisML.gpu_batch_train_step!(
            E, W, b, inputs, targets, eta
        )
    end

    return nothing
end

# ==========================================
# Reset helpers
# ==========================================

function reset_cpu_parameters!(
E, W, b, original_E, original_W, original_b
)::Nothing
    copyto!(E, original_E)
    copyto!(W, original_W)
    copyto!(b, original_b)
    return nothing
end

function reset_gpu_parameters!(
E, W, b, original_E, original_W, original_b
)::Nothing
    CUDA.@sync begin
        copyto!(E, original_E)
        copyto!(W, original_W)
        copyto!(b, original_b)
    end

    return nothing
end

# ==========================================
# Run benchmarks
# ==========================================

results = NamedTuple[]

for (V, D, B) in configurations
    println("\n" * "="^65)
    @printf("V=%d | D=%d | B=%d\n", V, D, B)
    println("="^65)

    # --------------------------------------
    # Reproducible original parameters
    # --------------------------------------

    original_E = 0.05f0 .* randn(rng, Float32, V, D)
    original_W = 0.05f0 .* randn(rng, Float32, V, D)
    original_b = zeros(Float32, V)

    inputs = Int32.(rand(rng, 0:(V - 1), B))
    targets = Int32.(rand(rng, 0:(V - 1), B))

    # Force repeated input IDs.
    inputs[1:min(4, B)] .= Int32(0)

    # CPU working parameters.
    cpu_E = copy(original_E)
    cpu_W = copy(original_W)
    cpu_b = copy(original_b)

    # GPU original and working parameters.
    gpu_original_E = CuArray(original_E)
    gpu_original_W = CuArray(original_W)
    gpu_original_b = CuArray(original_b)

    gpu_E = copy(gpu_original_E)
    gpu_W = copy(gpu_original_W)
    gpu_b = copy(gpu_original_b)

    gpu_inputs = CuArray(inputs)
    gpu_targets = CuArray(targets)

    # --------------------------------------
    # Warm up CPU and GPU
    # --------------------------------------

    SyntherisML.vectorized_batch_train_step!(
        cpu_E, cpu_W, cpu_b,
        inputs, targets, learning_rate
    )

    synced_gpu_training_step!(
        gpu_E, gpu_W, gpu_b,
        gpu_inputs, gpu_targets, learning_rate
    )

    # --------------------------------------
    # Correctness check before benchmarking
    # --------------------------------------

    reset_cpu_parameters!(
        cpu_E, cpu_W, cpu_b,
        original_E, original_W, original_b
    )

    reset_gpu_parameters!(
        gpu_E, gpu_W, gpu_b,
        gpu_original_E,
        gpu_original_W,
        gpu_original_b
    )

    expected_loss = SyntherisML.vectorized_batch_train_step!(
        cpu_E, cpu_W, cpu_b,
        inputs, targets, learning_rate
    )

    actual_loss = SyntherisML.gpu_batch_train_step!(
        gpu_E, gpu_W, gpu_b,
        gpu_inputs, gpu_targets, learning_rate
    )

    CUDA.synchronize()

    @test isapprox(
        actual_loss, expected_loss;
            atol=5e-4, rtol=5e-4
    )

    @test isapprox(
        Array(gpu_E), cpu_E;
            atol=5e-4, rtol=5e-4
    )

    @test isapprox(
        Array(gpu_W), cpu_W;
            atol=5e-4, rtol=5e-4
    )

    @test isapprox(
        Array(gpu_b), cpu_b;
            atol=5e-4, rtol=5e-4
    )

    # --------------------------------------
    # CPU benchmark
    # --------------------------------------

    cpu_trial = @benchmark SyntherisML.vectorized_batch_train_step!(
        $cpu_E,
        $cpu_W,
        $cpu_b,
        $inputs,
        $targets,
        $learning_rate
    ) setup=reset_cpu_parameters!(
        $cpu_E,
        $cpu_W,
        $cpu_b,
        $original_E,
        $original_W,
        $original_b
    ) evals=1 samples=12

    # --------------------------------------
    # GPU benchmark
    # --------------------------------------

    gpu_trial = @benchmark synced_gpu_training_step!(
        $gpu_E,
        $gpu_W,
        $gpu_b,
        $gpu_inputs,
        $gpu_targets,
        $learning_rate
    ) setup=reset_gpu_parameters!(
        $gpu_E,
        $gpu_W,
        $gpu_b,
        $gpu_original_E,
        $gpu_original_W,
        $gpu_original_b
    ) evals=1 samples=12

    # --------------------------------------
    # Results
    # --------------------------------------

    cpu_ms = median(cpu_trial).time / 1e6
    gpu_ms = median(gpu_trial).time / 1e6

    gpu_speedup = cpu_ms / gpu_ms

    @printf("CPU step:    %.5f ms\n", cpu_ms)
    @printf("GPU step:    %.5f ms\n", gpu_ms)
    @printf("GPU speedup: %.3fx\n", gpu_speedup)

    println(
        gpu_speedup > 1 ?
        "Winner: GPU ⚡" :
        "Winner: CPU 🦇"
    )

    push!(results, (;
    V, D, B, cpu_ms, gpu_ms, gpu_speedup
    ))
end

# ==========================================
# Final comparison
# ==========================================

println("\n" * "="^86)
println("SYNTHERIS FULL TRAINING STEP RESULTS")
println("="^86)

@printf(
"%7s %7s %7s %14s %14s %14s\n",
"V", "D", "B",
"CPU (ms)", "GPU (ms)", "GPU Speedup"
)

for r in results
    @printf(
    "%7d %7d %7d %14.5f %14.5f %13.3fx\n",
    r.V, r.D, r.B,
    r.cpu_ms,
    r.gpu_ms,
    r.gpu_speedup
    )
end

println("\nBenchmark complete! 🦇💜⚡")
