# Syntheris GPU Lesson 25.7: in-place SGD parameter updates.
# This file belongs in the `cuda` test group. Do not include it from cuda.jl
# when runtests.jl already lists it.
using Test
using CUDA
using Random
using SyntherisML

CUDA.functional() || error("Lesson 25.7 requires a functional CUDA device")
CUDA.allowscalar(false)

isdefined(SyntherisML, :gpu_sgd_model_step!) || error(
    "Lesson 25.7: define gpu_sgd_model_step! in SyntherisML/src/ " *
    "and include that source file from src/SyntherisML.jl before running these tests."
)

@testset "GPU in-place SGD updates · 006" begin
    @testset "Hand-calculated parameter update, including unused embedding" begin
        E0 = Float32.([
             0.2 -0.4
             0.1  0.3
            -0.6  0.9
        ])
        W0 = Float32.([
             1.0  0.0
            -0.5  1.0
             0.4 -0.2
        ])
        b0 = Float32.([0.05, -0.10, 0.20])

        # dE is the verified, B-averaged embedding gradient from Lesson 005.
        # It already includes repeated-token accumulation.
        dE0 = Float32.([
             1.5 -1.25
             0.0  0.00
            -0.5  2.00
        ])
        dW0 = Float32.([
             0.50 -0.25
            -1.00  0.50
             0.25  1.50
        ])
        db0 = Float32.([0.10, -0.20, 0.30])
        eta = 0.1f0

        E, W, b = CuArray(E0), CuArray(W0), CuArray(b0)
        dE, dW, db = CuArray(dE0), CuArray(dW0), CuArray(db0)

        # Independently calculated: theta_new = theta_old - eta * gradient.
        expected_E = Float32.([
             0.05 -0.275
             0.10  0.300
            -0.55  0.700
        ])
        expected_W = Float32.([
             0.950  0.025
            -0.400  0.950
             0.375 -0.350
        ])
        expected_b = Float32.([0.04, -0.08, 0.17])

        ret = SyntherisML.gpu_sgd_model_step!(E, W, b, dE, dW, db, eta)
        CUDA.synchronize()

        @test ret === nothing
        @test E isa CuArray
        @test W isa CuArray
        @test b isa CuArray
        @test size(E) == size(E0)
        @test size(W) == size(W0)
        @test size(b) == size(b0)
        @test eltype(E) == Float32
        @test isapprox(Array(E), expected_E; atol=1e-6, rtol=1e-6)
        @test isapprox(Array(W), expected_W; atol=1e-6, rtol=1e-6)
        @test isapprox(Array(b), expected_b; atol=1e-6, rtol=1e-6)
        @test Array(E)[2, :] == E0[2, :] # Unused embedding remains untouched.
        @test Array(dE) == dE0
        @test Array(dW) == dW0
        @test Array(db) == db0
    end

    @testset "Zero learning rate and zero gradients are no-ops" begin
        E0 = Float32.([1 2; 3 4; 5 6])
        W0 = Float32.([7 8; 9 10; 11 12])
        b0 = Float32.([1, -1, 2])
        grads_E = CUDA.ones(Float32, 3, 2)
        grads_W = CUDA.ones(Float32, 3, 2)
        grads_b = CUDA.ones(Float32, 3)

        E, W, b = CuArray(E0), CuArray(W0), CuArray(b0)
        SyntherisML.gpu_sgd_model_step!(E, W, b, grads_E, grads_W, grads_b, 0f0)
        CUDA.synchronize()
        @test Array(E) == E0
        @test Array(W) == W0
        @test Array(b) == b0

        SyntherisML.gpu_sgd_model_step!(
            E, W, b,
            CUDA.zeros(Float32, 3, 2),
            CUDA.zeros(Float32, 3, 2),
            CUDA.zeros(Float32, 3),
            0.25f0,
        )
        CUDA.synchronize()
        @test Array(E) == E0
        @test Array(W) == W0
        @test Array(b) == b0
    end

    @testset "Seeded randomized parity over consecutive steps" begin
        rng = MersenneTwister(42)
        V, D, steps = 65, 16, 3
        E0 = randn(rng, Float32, V, D)
        W0 = randn(rng, Float32, V, D)
        b0 = randn(rng, Float32, V)
        dE0 = 0.1f0 .* randn(rng, Float32, V, D)
        dW0 = 0.1f0 .* randn(rng, Float32, V, D)
        db0 = 0.1f0 .* randn(rng, Float32, V)
        eta = 0.025f0

        E, W, b = CuArray(E0), CuArray(W0), CuArray(b0)
        dE, dW, db = CuArray(dE0), CuArray(dW0), CuArray(db0)
        reference_E, reference_W, reference_b = copy(E0), copy(W0), copy(b0)

        for step in 1:steps
            # CPU oracle intentionally independent of the model's SGD function.
            reference_E .-= eta .* dE0
            reference_W .-= eta .* dW0
            reference_b .-= eta .* db0

            SyntherisML.gpu_sgd_model_step!(E, W, b, dE, dW, db, eta)
            CUDA.synchronize()
            @test isapprox(Array(E), reference_E; atol=2e-6, rtol=2e-6)
            @test isapprox(Array(W), reference_W; atol=2e-6, rtol=2e-6)
            @test isapprox(Array(b), reference_b; atol=2e-6, rtol=2e-6)
        end
        @test Array(dE) == dE0
        @test Array(dW) == dW0
        @test Array(db) == db0
    end

    @testset "Supports Float64 parameters without changing their type" begin
        E = CuArray(Float64.([1 2; 3 4]))
        W = CuArray(Float64.([5 6; 7 8]))
        b = CuArray(Float64.([0.5, -0.5]))
        dE = CUDA.ones(Float64, 2, 2)
        dW = CUDA.ones(Float64, 2, 2)
        db = CUDA.ones(Float64, 2)
        SyntherisML.gpu_sgd_model_step!(E, W, b, dE, dW, db, 0.25)
        CUDA.synchronize()
        @test eltype(E) == Float64
        @test Array(E) == Float64.([0.75 1.75; 2.75 3.75])
        @test Array(W) == Float64.([4.75 5.75; 6.75 7.75])
        @test Array(b) == Float64.([0.25, -0.75])
    end

    @testset "Rejects invalid dimensions and learning rates" begin
        E = CUDA.ones(Float32, 4, 2)
        W = CUDA.ones(Float32, 4, 2)
        b = CUDA.ones(Float32, 4)
        dE = CUDA.ones(Float32, 4, 2)
        dW = CUDA.ones(Float32, 4, 2)
        db = CUDA.ones(Float32, 4)

        @test_throws DimensionMismatch SyntherisML.gpu_sgd_model_step!(E, CUDA.ones(Float32, 3, 2), b, dE, dW, db, 0.1f0)
        @test_throws DimensionMismatch SyntherisML.gpu_sgd_model_step!(E, W, CUDA.ones(Float32, 3), dE, dW, db, 0.1f0)
        @test_throws DimensionMismatch SyntherisML.gpu_sgd_model_step!(E, W, b, CUDA.ones(Float32, 4, 3), dW, db, 0.1f0)
        @test_throws DimensionMismatch SyntherisML.gpu_sgd_model_step!(E, W, b, dE, CUDA.ones(Float32, 3, 2), db, 0.1f0)
        @test_throws DimensionMismatch SyntherisML.gpu_sgd_model_step!(E, W, b, dE, dW, CUDA.ones(Float32, 5), 0.1f0)
        @test_throws ArgumentError SyntherisML.gpu_sgd_model_step!(CUDA.zeros(Float32, 0, 2), CUDA.zeros(Float32, 0, 2), CUDA.zeros(Float32, 0), CUDA.zeros(Float32, 0, 2), CUDA.zeros(Float32, 0, 2), CUDA.zeros(Float32, 0), 0.1f0)
        @test_throws ArgumentError SyntherisML.gpu_sgd_model_step!(CUDA.zeros(Float32, 4, 0), CUDA.zeros(Float32, 4, 0), b, CUDA.zeros(Float32, 4, 0), CUDA.zeros(Float32, 4, 0), db, 0.1f0)
        @test_throws ArgumentError SyntherisML.gpu_sgd_model_step!(E, W, b, dE, dW, db, -0.1f0)
        @test_throws ArgumentError SyntherisML.gpu_sgd_model_step!(E, W, b, dE, dW, db, Float32(NaN))
        @test_throws ArgumentError SyntherisML.gpu_sgd_model_step!(E, W, b, dE, dW, db, Float32(Inf))

        # Validation must precede *all* parameter mutation.
        @test Array(E) == ones(Float32, 4, 2)
        @test Array(W) == ones(Float32, 4, 2)
        @test Array(b) == ones(Float32, 4)
    end
end
