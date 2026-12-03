
using Test
using Random
using SyntherisML

@testset "Syntheris-0.2 context forward pass" begin

    @testset "Hand-calculated forward pass" begin
        E = Float32.([
            1 2
            3 4
            5 6
        ])

        X = Int32.([
            0 1
            2 0
        ])

        W = Float32.([
            1  0  1  0
            0  1  0  1
            1 -1  2 -2
        ])

        b = Float32.([0.5, -1, 2])

        expected = Float32.([
            6.5 4.5
            7.0 5.0
            -1.0 -1.0
        ])

        E_before = copy(E)
        W_before = copy(W)
        b_before = copy(b)
        X_before = copy(X)

        Z = SyntherisML.forward_context_logits(
            E, W, b, X
        )

        @test Z isa Matrix{Float32}
        @test size(Z) == (3, 2)
        @test Z == expected

        @test E == E_before
        @test W == W_before
        @test b == b_before
        @test X == X_before
    end

    @testset "Single-context bigram equivalence" begin
        rng = MersenneTwister(42)

        V, D, B = 5, 3, 8

        E = randn(rng, Float32, V, D)
        W = randn(rng, Float32, V, D)
        b = randn(rng, Float32, V)

        ids = Int32.(rand(rng, 0:(V-1), B))

        # One context token per training example.
        X = reshape(ids, 1, :)

        expected = SyntherisML.batch_forward_logits(
            E, W, b, ids
        )

        actual = SyntherisML.forward_context_logits(
            E, W, b, X
        )

        @test size(actual) == (V, B)
        @test isapprox(
            actual, expected;
                atol=1e-5, rtol=1e-5
        )
    end

    @testset "Multiple context positions" begin
        rng = MersenneTwister(2026)

        V, D, C, B = 7, 4, 3, 6

        E = randn(rng, Float32, V, D)
        X = Int32.(rand(rng, 0:(V-1), C, B))

        W = randn(rng, Float32, V, C * D)
        b = randn(rng, Float32, V)

        H = SyntherisML.gather_context_embeddings(
            E, X
        )

        expected = W * H .+ reshape(b, :, 1)

        actual = SyntherisML.forward_context_logits(
            E, W, b, X
        )

        @test size(actual) == (V, B)
        @test isapprox(
            actual, expected;
                atol=1e-5, rtol=1e-5
        )

        @test all(isfinite, actual)
    end

    @testset "Argument validation" begin
        E = zeros(Float32, 3, 2)
        W = zeros(Float32, 3, 4)
        b = zeros(Float32, 3)

        X = Int32.([
            0 1
            1 2
        ])

        @test_throws ArgumentError SyntherisML.forward_context_logits(
            zeros(Float32, 0, 2),
            zeros(Float32, 0, 4),
            Float32[],
            X
        )

        @test_throws ArgumentError SyntherisML.forward_context_logits(
            zeros(Float32, 3, 0),
            zeros(Float32, 3, 0),
            b, X
        )

        @test_throws DimensionMismatch SyntherisML.forward_context_logits(
            E, zeros(Float32, 3, 5), b, X
        )

        @test_throws DimensionMismatch SyntherisML.forward_context_logits(
            E, W, zeros(Float32, 2), X
        )

        @test_throws ArgumentError SyntherisML.forward_context_logits(
            E, W, b,
            Int32.([-1 1; 1 2])
        )

        @test_throws ArgumentError SyntherisML.forward_context_logits(
            E, W, b,
            Int32.([0 3; 1 2])
        )

        @test_throws ArgumentError SyntherisML.forward_context_logits(
            E, zeros(Float32, 3, 0), b,
            zeros(Int32, 0, 2)
        )

        @test_throws ArgumentError SyntherisML.forward_context_logits(
            E, zeros(Float32, 3, 0), b,
            zeros(Int32, 2, 0)
        )
    end
end
