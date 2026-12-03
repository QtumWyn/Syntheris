
using Test
using Random
using SyntherisML

@testset "Context output logits · 26.5" begin

    @testset "Hand-calculated output projection" begin
        Q = Float32.([
            1 2
            3 4
            -1 0
        ])

        W2 = Float32.([
            1  0  1
            0  1 -1
            2 -1  0
            -1  0  2
        ])

        b2 = Float32.([0.5, -1, 2, 0])

        expected = Float32.([
            0.5  2.5
            3.0  3.0
            1.0  2.0
            -3.0 -2.0
        ])

        Q_before = copy(Q)
        W_before = copy(W2)
        b_before = copy(b2)

        Z = SyntherisML.context_output_logits(
            Q, W2, b2
        )

        @test Z isa Matrix{Float32}
        @test size(Z) == (4, 2)
        @test Z == expected

        @test Q == Q_before
        @test W2 == W_before
        @test b2 == b_before
    end

    @testset "Bias broadcasting" begin
        Q = zeros(Float32, 3, 4)
        W2 = zeros(Float32, 5, 3)
        b2 = Float32.([1, 2, 3, 4, 5])

        Z = SyntherisML.context_output_logits(
            Q, W2, b2
        )

        expected = repeat(
            reshape(b2, :, 1), 1, 4
        )

        @test size(Z) == (5, 4)
        @test Z == expected
    end

    @testset "Complete context-MLP composition" begin
        rng = MersenneTwister(2026)

        V, D, C, B, F = 7, 4, 3, 6, 8

        E = 0.05f0 .* randn(rng, Float32, V, D)
        X = Int32.(rand(rng, 0:(V-1), C, B))

        W1 = randn(rng, Float32, F, C * D)
        b1 = zeros(Float32, F)

        W2 = randn(rng, Float32, V, F)
        b2 = zeros(Float32, V)

        H = SyntherisML.gather_context_embeddings(
            E, X
        )

        Q = SyntherisML.context_hidden_activations(
            H, W1, b1
        )

        Z = SyntherisML.context_output_logits(
            Q, W2, b2
        )

        expected = W2 * tanh.(
            W1 * H .+ reshape(b1, :, 1)
        ) .+ reshape(b2, :, 1)

        @test size(H) == (C * D, B)
        @test size(Q) == (F, B)
        @test size(Z) == (V, B)

        @test isapprox(
            Z, expected;
                atol=1e-5, rtol=1e-5
        )

        @test all(isfinite, Z)
    end

    @testset "Float64 precision" begin
        Q = Float64.([
            0.1 0.2
            0.3 0.4
        ])

        W2 = Float64.([
            1 2
            3 4
        ])

        b2 = Float64.([0.5, -0.5])

        Z = SyntherisML.context_output_logits(
            Q, W2, b2
        )

        expected = W2 * Q .+ reshape(b2, :, 1)

        @test Z isa Matrix{Float64}
        @test isapprox(Z, expected; atol=1e-12)
    end

    @testset "Argument validation" begin
        Q = zeros(Float32, 3, 4)
        W2 = zeros(Float32, 5, 3)
        b2 = zeros(Float32, 5)

        @test_throws ArgumentError SyntherisML.context_output_logits(
            zeros(Float32, 0, 4),
            zeros(Float32, 5, 0),
            b2
        )

        @test_throws ArgumentError SyntherisML.context_output_logits(
            zeros(Float32, 3, 0),
            W2, b2
        )

        @test_throws ArgumentError SyntherisML.context_output_logits(
            Q,
            zeros(Float32, 0, 3),
            Float32[]
        )

        @test_throws DimensionMismatch SyntherisML.context_output_logits(
            Q,
            zeros(Float32, 5, 2),
            b2
        )

        @test_throws DimensionMismatch SyntherisML.context_output_logits(
            Q, W2,
            zeros(Float32, 4)
        )
    end
end
@testset "In-place output logits · 27.2D" begin

    f = SyntherisML.context_output_logits!

    @testset "Hand-calculated projection" begin

        for T in (Float32, Float64)

            Q = T.([
                1  2;
                3  4;
                -1 0
            ])

            W = T.([
                1  0  1;
                0  1 -1;
                2 -1  0;
                -1 0  2
            ])

            bias = T.([0.5, -1, 2, 0])

            expected = T.([
                0.5  2.5;
                3.0  3.0;
                1.0  2.0;
                -3.0 -2.0
            ])

            destination = fill(T(NaN), 4, 2)

            originals = deepcopy((Q, W, bias))
            original_pointer = pointer(destination)

            @test f(destination, Q, W, bias) === nothing
            @test destination == expected
            @test pointer(destination) == original_pointer

            @test Q == originals[1]
            @test W == originals[2]
            @test bias == originals[3]

            # Logits must not be restricted to [-1, 1].

            @test maximum(destination) > one(T)
            @test minimum(destination) < -one(T)

        end

    end

    @testset "Reference parity and partial batches" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(2704)

            V, F, capacity = 65, 32, 32

            W = randn(rng, T, V, F)
            bias = randn(rng, T, V)

            storage = zeros(T, V, capacity)

            tolerance = T === Float32 ? 1e-5 : 1e-12

            for B in (32, 7, 1)

                Q = tanh.(randn(rng, T, F, B))

                fill!(storage, T(-999))

                destination = @view storage[:, 1:B]

                expected = SyntherisML.context_output_logits(
                    Q, W, bias
                )

                @test f(destination, Q, W, bias) === nothing

                @test isapprox(
                    destination, expected;
                        atol=tolerance, rtol=tolerance
                )

                unused = @view storage[:, (B + 1):capacity]

                @test all(==(T(-999)), unused)

            end

        end

    end

    @testset "Bias broadcasting and stale data" begin

        Q = zeros(Float32, 3, 4)
        W = zeros(Float32, 5, 3)

        bias = Float32.([1, 2, 3, 4, 5])

        destination = fill(42.0f0, 5, 4)

        f(destination, Q, W, bias)

        expected = repeat(
            reshape(bias, :, 1), 1, 4
        )

        @test destination == expected

        fill!(bias, 0.0f0)

        f(destination, Q, W, bias)

        @test all(iszero, destination)

    end

    @testset "Dimension validation" begin

        Q = zeros(Float32, 3, 4)
        W = zeros(Float32, 5, 3)
        bias = zeros(Float32, 5)

        destination = fill(42.0f0, 5, 4)

        @test_throws DimensionMismatch f(
            zeros(Float32, 4, 4), Q, W, bias
        )

        @test_throws DimensionMismatch f(
            zeros(Float32, 5, 3), Q, W, bias
        )

        @test_throws DimensionMismatch f(
            destination,
            Q,
            zeros(Float32, 5, 2),
            bias
        )

        @test_throws DimensionMismatch f(
            destination,
            Q,
            W,
            zeros(Float32, 4)
        )

        @test_throws ArgumentError f(
            zeros(Float32, 5, 0),
            zeros(Float32, 3, 0),
            W,
            bias
        )

        @test all(==(42.0f0), destination)

    end

    @testset "Alias protection" begin

        Q = ones(Float32, 3, 3)
        W = ones(Float32, 3, 3)
        bias = zeros(Float32, 3)

        @test_throws ArgumentError f(Q, Q, W, bias)
        @test_throws ArgumentError f(W, Q, W, bias)

        destination = ones(Float32, 3, 3)
        aliased_bias = @view destination[:, 1]

        @test_throws ArgumentError f(
            destination, Q, W, aliased_bias
        )

        @test all(isone, Q)
        @test all(isone, W)
        @test all(isone, destination)

    end

end
