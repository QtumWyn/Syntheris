# Syntheris · GPU Experiment 003 optional benchmark
# Compare CPU and device-resident GPU logit gradients.
# Important: CPU->GPU uploads are deliberately OUTSIDE benchmark timing.
#
# Run:
#   julia --project=core/SyntherisML research/experiments/gpu_backward_003_benchmark.jl

using CUDA
using SyntherisML
using BenchmarkTools
using Random
using Statistics
using Printf
using Test

include(joinpath(@__DIR__, "gpu_backward_003.jl"))

CUDA.functional() || error("CUDA is not functional on this system")
CUDA.allowscalar(false)

function gpu_gradients_synced(logits, gpu_target_ids)
    gradients = gpu_batch_logit_gradients(logits, gpu_target_ids)
    CUDA.synchronize()  # Host-observed, completed GPU execution per sample.
    return gradients
end

println("=== SYNTHERIS GPU LOGIT-GRADIENT BENCHMARK 003 ===")
println("Julia version: ", VERSION)
println("Julia threads: ", Threads.nthreads())
println("CUDA device: ", CUDA.device())
println("Precision: Float32")
println("Input/target transfers timed: no")
println("GPU result download timed: no")
println("CPU and GPU both allocate new gradient outputs per call")
println("GPU masks, reductions, and row-index buffers ARE timed")

rng = MersenneTwister(42)
configurations = [(3, 4), (65, 256), (512, 256), (2048, 512)]
results = NamedTuple[]

for (vocab_size, batch_size) in configurations
    cpu_logits = 3f0 .* randn(rng, Float32, vocab_size, batch_size)
    cpu_targets = rand(rng, 0:(vocab_size - 1), batch_size)
    gpu_logits = CuArray(cpu_logits)
    gpu_targets = prepare_gpu_target_ids(cpu_targets, vocab_size)

    cpu_expected = SyntherisML.batch_logit_gradients(cpu_logits, cpu_targets)
    gpu_actual = Array(gpu_gradients_synced(gpu_logits, gpu_targets))
    @test isapprox(gpu_actual, cpu_expected; atol=1e-5, rtol=1e-5)

    # Warm compilation and library/device execution before timing.
    SyntherisML.batch_logit_gradients(cpu_logits, cpu_targets)
    gpu_gradients_synced(gpu_logits, gpu_targets)

    cpu_trial = @benchmark SyntherisML.batch_logit_gradients(
        $cpu_logits, $cpu_targets
    ) evals=1 samples=20

    gpu_trial = @benchmark gpu_gradients_synced(
        $gpu_logits, $gpu_targets
    ) evals=1 samples=20

    cpu_ms = median(cpu_trial).time / 1e6
    gpu_ms = median(gpu_trial).time / 1e6
    gpu_speedup = cpu_ms / gpu_ms
    push!(results, (; vocab_size, batch_size, cpu_ms, gpu_ms, gpu_speedup))

    @printf(
        "V=%5d B=%5d | CPU=%9.5f ms | GPU=%9.5f ms | GPU speedup=%7.3fx\n",
        vocab_size, batch_size, cpu_ms, gpu_ms, gpu_speedup,
    )
end

println("\nAll CPU/GPU benchmark parity checks passed.")
println("Note: this materialized one-hot-mask implementation is a correctness baseline,")
println("not a fused or preallocated production kernel. 🦇💜")
