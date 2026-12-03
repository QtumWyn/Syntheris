# SyntherisML CUDA evaluation · Lesson 25.6
#
# Standalone (from repository root):
#   julia --project=core/SyntherisML core/SyntherisML/test/evaluation/cuda_embedding_005.jl
#
# To run along with existing CUDA group, append to test/evaluation/cuda.jl:
#   include(joinpath(@__DIR__, "cuda_embedding_005.jl"))
# Then (from core/SyntherisML):
#   julia --project=. test/runtests.jl cuda

using Test
using CUDA
using Random
using LinearAlgebra
using SyntherisML

if !isdefined(@__MODULE__, :gpu_embedding_gradients)
    include(joinpath(
        @__DIR__, "..", "..", "..", "..",
        "research", "experiments", "gpu_embedding_gradients_005.jl"
    ))
end

CUDA.functional() || error("CUDA is not functional on this system")
CUDA.allowscalar(false)

@testset "Syntheris GPU embedding gradients · 005" begin

    @testset "Hand-calculated repeated-token example" begin
        # Dimensions: W = 3×2, G = 3×4, inputs = 4, ∇E = 3×2.
        # Each column in G is a per-example (unaveraged) gradient.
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

        # A = W'G/4 has columns:
        # [0.75, -0.75], [-1, 1], [0.75, -0.5], [0.5, 1].
        # Token 0 gets columns 1 + 3; token 2 gets columns 2 + 4;
        # token 1 is unused and must have exactly zero gradients.
        expected = Float32.([
             1.5 -1.25
             0.0  0.00
            -0.5  2.00
        ])

        gW, gG, gIds = CuArray(W), CuArray(G), CuArray(ids)
        result_gpu = gpu_embedding_gradients(gW, gG, gIds)
        actual = Array(result_gpu)

        @test result_gpu isa CuArray
        @test size(actual) == (3, 2)
        @test eltype(actual) == Float32
        @test isapprox(actual, expected; atol=1e-6, rtol=1e-6)
        @test all(actual[2, :] .== 0f0)
        @test all(isfinite, actual)
        @test Array(gW) == W
        @test Array(gG) == G
        @test Array(gIds) == ids
    end

    @testset "Parity with SyntherisML CPU analytical reference" begin
        embeddings = Float32.([
             0.2 -0.5
            -0.3  0.8
             0.6  0.1
             0.4 -0.2
        ])
        W = Float32.([
             0.2  0.3
            -0.4  0.1
             0.7 -0.5
            -0.2  0.9
        ])
        bias = Float32.([0.1, -0.1, 0.2, 0.05])
        ids = Int32.([0, 2, 0, 3])
        targets = [1, 2, 3, 0]

        cpu_sparse = SyntherisML.vectorized_embedding_gradients(
            embeddings, W, bias, ids, targets
        )
        expected = zeros(Float32, size(embeddings))
        for (row_index, gradient) in cpu_sparse
            expected[row_index, :] .= gradient
        end

        H = permutedims(embeddings[Int.(ids) .+ 1, :])
        Z = W * H .+ reshape(bias, :, 1)
        G = SyntherisML.batch_logit_gradients(Z, targets)

        result_gpu = gpu_embedding_gradients(CuArray(W), CuArray(G), CuArray(ids))
        actual = Array(result_gpu)

        @test result_gpu isa CuArray
        @test size(actual) == size(expected)
        @test isapprox(actual, expected; atol=1e-5, rtol=1e-5)
        @test all(actual[2, :] .== 0f0)  # Input token 1 was not selected.
        @test all(isfinite, actual)
    end

    @testset "Single-example batch (no unintended averaging)" begin
        W = Float32.([
            1  2
            3 -1
            0  4
        ])
        G = reshape(Float32.([2, -1, 3]), 3, 1)
        ids = Int32.([1])

        expected = zeros(Float32, 3, 2)
        expected[2, :] .= vec(W' * G)
        actual = Array(gpu_embedding_gradients(CuArray(W), CuArray(G), CuArray(ids)))

        @test isapprox(actual, expected; atol=1e-6, rtol=1e-6)
        @test all(actual[1, :] .== 0f0)
        @test all(actual[3, :] .== 0f0)
    end

    @testset "Seeded random inputs and permutation invariance" begin
        rng = MersenneTwister(42)
        V, D, B = 65, 16, 32
        W = randn(rng, Float32, V, D)
        G = randn(rng, Float32, V, B)
        ids = Int32.(rand(rng, 0:(V - 1), B))
        ids[1:4] .= Int32(3)  # Force repeated ID.

        # Independent CPU reference: sum contributions in selected rows.
        A = (W' * G) ./ Float32(B)
        expected = zeros(Float32, V, D)
        for j in 1:B
            @views expected[Int(ids[j]) + 1, :] .+= A[:, j]
        end

        first_gpu = gpu_embedding_gradients(CuArray(W), CuArray(G), CuArray(ids))
        first_result = Array(first_gpu)
        @test size(first_result) == (V, D)
        @test isapprox(first_result, expected; atol=2e-5, rtol=2e-5)

        # Reorder examples and matching input IDs together; result must
        # be mathematically identical (within FP32 rounding tolerance).
        order = randperm(rng, B)
        reordered_gpu = gpu_embedding_gradients(
            CuArray(W), CuArray(G[:, order]), CuArray(ids[order])
        )
        @test isapprox(Array(reordered_gpu), first_result; atol=2e-5, rtol=2e-5)
    end

    @testset "Input validation" begin
        W = CUDA.zeros(Float32, 4, 2)
        G = CUDA.zeros(Float32, 4, 3)
        valid_ids = CuArray(Int32.([0, 1, 2]))

        @test_throws DimensionMismatch gpu_embedding_gradients(
            W, CUDA.zeros(Float32, 3, 3), valid_ids
        )
        @test_throws DimensionMismatch gpu_embedding_gradients(
            W, G, CuArray(Int32.([0, 1]))
        )
        @test_throws ArgumentError gpu_embedding_gradients(
            W, CUDA.zeros(Float32, 4, 0), CuArray(Int32[])
        )
        @test_throws ArgumentError gpu_embedding_gradients(
            CUDA.zeros(Float32, 0, 2), CUDA.zeros(Float32, 0, 1), CuArray(Int32.([0]))
        )
        @test_throws ArgumentError gpu_embedding_gradients(
            CUDA.zeros(Float32, 4, 0), CUDA.zeros(Float32, 4, 1), CuArray(Int32.([0]))
        )
        @test_throws ArgumentError gpu_embedding_gradients(
            W, G, CuArray(Int32.([-1, 0, 1]))
        )
        @test_throws ArgumentError gpu_embedding_gradients(
            W, G, CuArray(Int32.([0, 4, 1]))
        )
    end
end

println("GPU embedding-gradient checks complete! 🦇💜⚡")
