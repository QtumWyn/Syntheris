# Syntheris GPU Experiment 005: CPU-versus-GPU embedding-gradient microbenchmark.
# Uses the user's production function SyntherisML.gpu_embedding_gradients.
# No model implementation is defined here. All harness code is complete.
# Run from repository root:
#   julia --project=core/SyntherisML research/experiments/gpu_embedding_gradients_005_benchmark.jl

using CUDA
using SyntherisML
using LinearAlgebra
using Random
using BenchmarkTools
using Statistics
using Printf
using Test

CUDA.functional() || error("CUDA unavailable")
CUDA.allowscalar(false)
isdefined(SyntherisML, :gpu_embedding_gradients) || error(
    "Implement SyntherisML.gpu_embedding_gradients in the model before benchmarking."
)

"""Simple allocating CPU baseline; not the optimized Syntheris preallocated workspace."""
function cpu_embedding_grads_005(
    W::Matrix{T}, G::Matrix{T}, ids::Vector{I}
)::Matrix{T} where {T<:AbstractFloat,I<:Integer}
    V, D = size(W)
    B = size(G, 2)
    B > 0 || throw(ArgumentError("Empty batch"))
    A = (W' * G) ./ T(B)
    result = zeros(T, V, D)
    for j in eachindex(ids)
        @views result[Int(ids[j]) + 1, :] .+= A[:, j]
    end
    return result
end

"""Host-observed GPU execution time, including kernel launches and synchronization."""
function gpu_embedding_grads_005_synced(W, G, ids)
    result = CUDA.@sync begin
        SyntherisML.gpu_embedding_gradients(W, G, ids)
    end
    return result
end

rng = MersenneTwister(42)
configs = [
    (65, 16, 256),
    (512, 128, 256),
    (2048, 256, 512),
]

println("=== SYNTHERIS GPU EMBEDDING GRADIENT BENCHMARK · 005 ===")
println("Julia: ", VERSION)
println("Device: ", CUDA.device())
println("Julia threads: ", Threads.nthreads())
println("BLAS threads: ", BLAS.get_num_threads())
println("Precision: Float32; samples=12; evals=1")
println("Transfers/downloads excluded; internal GPU validation, allocation, and synchronization included.")
println("CPU baseline is simple & allocating; benchmark is NOT a full-epoch comparison.")

results = NamedTuple[]
for (V, D, B) in configs
    W = randn(rng, Float32, V, D)
    G = randn(rng, Float32, V, B)
    ids = Int32.(rand(rng, 0:(V - 1), B))
    ids[1:min(B, 4)] .= Int32(0)
    gW, gG, gIds = CuArray(W), CuArray(G), CuArray(ids)

    expected = cpu_embedding_grads_005(W, G, ids)
    actual = Array(gpu_embedding_grads_005_synced(gW, gG, gIds))
    @test isapprox(actual, expected; atol=2e-5, rtol=2e-5)

    # Warm up both function-specializations before timing.
    cpu_embedding_grads_005(W, G, ids)
    gpu_embedding_grads_005_synced(gW, gG, gIds)

    cpu_trial = @benchmark cpu_embedding_grads_005(
        $W, $G, $ids
    ) samples=12 evals=1

    gpu_trial = @benchmark gpu_embedding_grads_005_synced(
        $gW, $gG, $gIds
    ) samples=12 evals=1

    cpu_ms = median(cpu_trial).time / 1e6
    gpu_ms = median(gpu_trial).time / 1e6
    speedup = cpu_ms / gpu_ms
    maximum_error = maximum(abs.(actual .- expected))

    push!(results, (V=V, D=D, B=B, cpu_ms=cpu_ms, gpu_ms=gpu_ms,
                    speedup=speedup, max_error=maximum_error))
    @printf(
        "V=%5d D=%4d B=%4d | CPU=%9.5f ms | GPU=%9.5f ms | GPU speedup=%8.3fx | max |Δ|=%.6g\n",
        V, D, B, cpu_ms, gpu_ms, speedup, maximum_error
    )
end

println("\nAll benchmark parity checks passed. 🦇💜⚡")
