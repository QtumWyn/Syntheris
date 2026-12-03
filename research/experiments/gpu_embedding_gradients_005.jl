# Syntheris · Experiment 005 · GPU embedding-gradient correctness demonstration
# All experiment infrastructure is complete; model implementation lives in
# core/SyntherisML/src/ and is written by the model author.

using SyntherisML
using CUDA
using LinearAlgebra
using Random
using Test
using Printf

CUDA.functional() || error("CUDA is unavailable on this system")
CUDA.allowscalar(false)

isdefined(SyntherisML, :gpu_embedding_gradients) || error(
    "Define SyntherisML.gpu_embedding_gradients in core/SyntherisML/src/ " *
    "and include its source file from src/SyntherisML.jl before running Experiment 005."
)

# Independent baseline: an explicitly accumulated CPU gradient for a mean loss.
function experiment_005_cpu_reference(
    W::AbstractMatrix{T}, G::AbstractMatrix{T}, ids::AbstractVector{<:Integer}
)::Matrix{T} where {T<:AbstractFloat}
    V, D = size(W)
    B = size(G, 2)
    B > 0 || throw(ArgumentError("Batch must be nonempty"))
    size(G, 1) == V || throw(DimensionMismatch("W and G vocabulary sizes differ"))
    length(ids) == B || throw(DimensionMismatch("Input ID count must match batch"))
    all(t -> 0 <= t < V, ids) || throw(ArgumentError("IDs must be zero-based and in vocabulary"))

    # A = (Wᵀ G)/B contains the per-example embedding gradients.
    A = (W' * G) ./ T(B)
    dE = zeros(T, V, D)
    for j in eachindex(ids)
        @views dE[Int(ids[j]) + 1, :] .+= A[:, j]
    end
    return dE
end

println("=== SYNTHERIS GPU EMBEDDING GRADIENTS · EXPERIMENT 005 ===")
println("Julia: ", VERSION)
println("GPU:   ", CUDA.device())
println("Float32, input IDs are zero-based, G is NOT batch-averaged")

@testset "GPU embedding-gradient experiment 005" begin
    # Fully worked by hand; deliberately repeats token IDs 0 and 2.
    W = Float32.([
        1  0
        0  1
        2 -1
    ])
    G = Float32.([
         1  2 -1  4
        -2  1  0  3
         1 -3  2 -1
    ])
    ids = Int32.([0, 2, 0, 2])
    expected = Float32.([
         1.5 -1.25
         0.0  0.00
        -0.5  2.00
    ])
    @test experiment_005_cpu_reference(W, G, ids) == expected

    W_gpu, G_gpu, ids_gpu = CuArray(W), CuArray(G), CuArray(ids)
    dE_gpu = SyntherisML.gpu_embedding_gradients(W_gpu, G_gpu, ids_gpu)
    CUDA.synchronize()
    dE = Array(dE_gpu)
    @test dE_gpu isa CuArray
    @test size(dE) == (3, 2)
    @test isapprox(dE, expected; atol=1e-6, rtol=1e-6)
    @test all(dE[2, :] .== 0f0)
    @test Array(W_gpu) == W  # no mutations of model inputs
    @test Array(G_gpu) == G
    @test Array(ids_gpu) == ids

    # Realistic vocabulary and repeated-token batch.
    rng = MersenneTwister(42)
    V, D, B = 65, 16, 256
    W2 = randn(rng, Float32, V, D)
    G2 = randn(rng, Float32, V, B)
    ids2 = Int32.(rand(rng, 0:(V - 1), B))
    ids2[1:8] .= Int32(0)

    expected2 = experiment_005_cpu_reference(W2, G2, ids2)
    result2 = SyntherisML.gpu_embedding_gradients(
        CuArray(W2), CuArray(G2), CuArray(ids2)
    )
    @test size(result2) == (V, D)
    @test eltype(result2) == Float32
    @test isapprox(Array(result2), expected2; atol=2e-5, rtol=2e-5)
    @printf("Realistic batch parity: V=%d D=%d B=%d ✓\n", V, D, B)
end

println("Experiment 005 complete. For full validation, run: test/runtests.jl cuda")
