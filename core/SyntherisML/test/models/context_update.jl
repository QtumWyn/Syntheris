
using Test
using SyntherisML
using Random
using LinearAlgebra

@testset "Context parameter updates · 26.11" begin

    function fixture(T=Float64)
        E = ones(T, 5, 3)
        W1 = ones(T, 4, 6)
        b1 = ones(T, 4)
        W2 = ones(T, 5, 4)
        b2 = ones(T, 5)

        grads = (
        embedding_grads = fill(T(0.5), size(E)),
        hidden_weight_grads = fill(T(-0.5), size(W1)),
        hidden_bias_grads = fill(T(0.25), size(b1)),
        output_weight_grads = fill(T(-0.25), size(W2)),
        output_bias_grads = zeros(T, size(b2))
        )

        return (E, W1, b1, W2, b2), grads
    end

    f = SyntherisML.context_update!

    @testset "Numerical correctness" begin
        params, grads = fixture()
        E, W1, b1, W2, b2 = params

        result = f(params..., grads, 0.1)

        @test isnothing(result)
        @test all(x -> x ≈ 0.95, E)
        @test all(x -> x ≈ 1.05, W1)
        @test all(x -> x ≈ 0.975, b1)
        @test all(x -> x ≈ 1.025, W2)
        @test all(isone, b2)
    end

    @testset "In-place mutation" begin
        params, grads = fixture()

        aliases = params
        pointers = map(pointer, params)

        f(params..., grads, 0.1)

        @test map(pointer, params) == pointers

        @test all(x -> x ≈ 0.95, aliases[1])

        @test all(
            params[i] === aliases[i]
            for i in eachindex(params)
        )
    end

    @testset "Gradient immutability" begin
        params, grads = fixture()

        original = deepcopy(grads)

        f(params..., grads, 0.1)

        @test grads == original
    end

    @testset "Repeated updates" begin
        params, grads = fixture()
        E, W1, b1, W2, b2 = params

        for _ in 1:10
            f(params..., grads, 0.1)
        end

        @test all(x -> x ≈ 0.5, E)
        @test all(x -> x ≈ 1.5, W1)
        @test all(x -> x ≈ 0.75, b1)
        @test all(x -> x ≈ 1.25, W2)
        @test all(isone, b2)
    end

    @testset "Float32 compatibility" begin
        params, grads = fixture(Float32)

        f(params..., grads, 0.1)

        @test all(
            p -> eltype(p) == Float32,
            params
        )

        @test all(
            x -> x ≈ 0.95f0,
            params[1]
        )
    end

    @testset "Invalid learning rates" begin
        params, grads = fixture()
        originals = deepcopy(params)

        for η in (0.0, -0.1, Inf, -Inf, NaN)
            @test_throws ArgumentError f(
                params..., grads, η
            )
        end

        @test params == originals
    end

    @testset "Invalid gradient dimensions" begin
        params, grads = fixture()
        originals = deepcopy(params)

        bad_grads = merge(
            grads,
            (output_bias_grads=zeros(6),)
        )

        @test_throws DimensionMismatch f(
            params..., bad_grads, 0.1
        )

        @test params == originals
    end

    @testset "Missing gradient fields" begin
        params, grads = fixture()
        originals = deepcopy(params)

        incomplete = (
        embedding_grads=grads.embedding_grads,
        )

        @test_throws ArgumentError f(
            params..., incomplete, 0.1
        )

        @test params == originals
    end

    @testset "Invalid gradient values" begin
        params, grads = fixture()
        originals = deepcopy(params)

        for invalid in (NaN, Inf, -Inf)
            bad_grads = merge(
                grads,
                (output_bias_grads=fill(invalid, 5),)
            )

            @test_throws ArgumentError f(
                params..., bad_grads, 0.1
            )
        end

        @test params == originals
    end

    @testset "Invalid gradient type" begin
        params, grads = fixture()
        originals = deepcopy(params)

        bad_grads = merge(
            grads,
            (output_bias_grads=zeros(Float32, 5),)
        )

        @test_throws ArgumentError f(
            params..., bad_grads, 0.1
        )

        @test params == originals
    end

    @testset "Real gradient descent" begin
        rng = MersenneTwister(42)

        V, D, C, F = 5, 3, 2, 4

        E = 0.1 .* randn(rng, Float64, V, D)
        W1 = 0.1 .* randn(rng, Float64, F, C * D)
        b1 = zeros(Float64, F)
        W2 = 0.1 .* randn(rng, Float64, V, F)
        b2 = zeros(Float64, V)

        X = Int32.([
            0  1  2
            1  0  3
        ])

        y = Int32.([2, 3, 4])

        params = (E, W1, b1, W2, b2)
        originals = deepcopy(params)

        before = SyntherisML.context_backward(
            params..., X, y
        )

        f(params..., before, 0.1)

        after = SyntherisML.context_backward(
            params..., X, y
        )

        @test isfinite(after.loss)
        @test after.loss < before.loss

        @test all(
            params[i] != originals[i]
            for i in eachindex(params)
        )

        # Token 4 was absent from the contexts.
        @test E[5, :] == originals[1][5, :]
    end
end
