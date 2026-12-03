
using Test
using Random
using SyntherisML

@testset "Context hidden gradients · 26.6" begin

    @testset "Hand-calculated chain rule" begin
        Q = Float32.([
            0.0  0.5
            -0.5  0.0
        ])

        W2 = Float32.([
            1  2
            0 -1
            -2  1
        ])

        # Unaveraged logit gradients.
        G = Float32.([
            1 -2
            2  1
            -1  0
        ])

        # W2' * G / 2 =
        # [ 1.5  -1.0]
        # [-0.5  -2.5]
        #
        # 1 - Q.^2 =
        # [1.00  0.75]
        # [0.75  1.00]

        expected = Float32.([
            1.5   -0.75
            -0.375 -2.50
        ])

        Q_before = copy(Q)
        W_before = copy(W2)
        G_before = copy(G)

        actual = SyntherisML.context_hidden_gradients(
            Q, W2, G
        )

        @test actual isa Matrix{Float32}
        @test size(actual) == (2, 2)
        @test isapprox(actual, expected; atol=1e-6)

        @test Q == Q_before
        @test W2 == W_before
        @test G == G_before
    end

    @testset "Single-example batch" begin
        Q = reshape(Float32.([0, 0.5]), 2, 1)

        W2 = Float32.([
            1  2
            3 -1
        ])

        G = reshape(Float32.([2, -1]), 2, 1)

        expected = reshape(
            Float32.([-1, 3.75]), 2, 1
        )

        actual = SyntherisML.context_hidden_gradients(
            Q, W2, G
        )

        @test size(actual) == (2, 1)
        @test isapprox(actual, expected; atol=1e-6)
    end

    @testset "Zero gradients and saturation" begin
        Q = Float32.([
            1 -1
            0  0.5
        ])

        W2 = Float32.([
            1 2
            3 4
        ])

        G = Float32.([
            1 2
            -1 0
        ])

        actual = SyntherisML.context_hidden_gradients(
            Q, W2, G
        )

        # tanh derivative is zero at ±1.
        @test all(actual[1, :] .== 0f0)

        zero_result = SyntherisML.context_hidden_gradients(
            Q, W2, zeros(Float32, 2, 2)
        )

        @test all(zero_result .== 0f0)
    end

    @testset "Finite-difference gradient check" begin
        rng = MersenneTwister(2606)

        V, F, B = 4, 3, 3

        A = 0.2 .* randn(rng, Float64, F, B)
        W2 = 0.3 .* randn(rng, Float64, V, F)
        b2 = randn(rng, Float64, V)

        targets = Int32.([0, 2, 1])

        Q = tanh.(A)
        Z = W2 * Q .+ reshape(b2, :, 1)

        G = SyntherisML.batch_logit_gradients(
            Z, targets
        )

        analytical = SyntherisML.context_hidden_gradients(
            Q, W2, G
        )

        function loss_at(candidate_A)
            candidate_Q = tanh.(candidate_A)

            candidate_Z =
            W2 * candidate_Q .+
            reshape(b2, :, 1)

            return SyntherisML.batch_cross_entropy_loss(
                candidate_Z, targets
            )
        end

        # Numerical approximation:
        #
        # dL/dA ≈ [L(A+h) - L(A-h)] / (2h)

        h = 1e-6
        numerical = similar(A)

        for j in 1:B
            for f in 1:F
                plus_A = copy(A)
                minus_A = copy(A)

                plus_A[f, j] += h
                minus_A[f, j] -= h

                numerical[f, j] = (
                loss_at(plus_A) -
                loss_at(minus_A)
                ) / (2h)
            end
        end

        @test analytical isa Matrix{Float64}

        @test isapprox(
            analytical, numerical;
                atol=2e-6, rtol=2e-5
        )

        @test all(isfinite, analytical)
    end

    @testset "Dimension validation" begin
        Q = zeros(Float32, 3, 2)
        W2 = zeros(Float32, 4, 3)
        G = zeros(Float32, 4, 2)

        @test_throws ArgumentError SyntherisML.context_hidden_gradients(
            zeros(Float32, 0, 2),
            zeros(Float32, 4, 0), G
        )

        @test_throws ArgumentError SyntherisML.context_hidden_gradients(
            zeros(Float32, 3, 0),
            W2, zeros(Float32, 4, 0)
        )

        @test_throws ArgumentError SyntherisML.context_hidden_gradients(
            Q, zeros(Float32, 0, 3),
            zeros(Float32, 0, 2)
        )

        @test_throws DimensionMismatch SyntherisML.context_hidden_gradients(
            Q, zeros(Float32, 4, 2), G
        )

        @test_throws DimensionMismatch SyntherisML.context_hidden_gradients(
            Q, W2, zeros(Float32, 5, 2)
        )

        @test_throws DimensionMismatch SyntherisML.context_hidden_gradients(
            Q, W2, zeros(Float32, 4, 3)
        )
    end
end
@testset "In-place hidden gradients · 27.2E.1" begin

    f = SyntherisML.context_hidden_gradients!

    @testset "Hand-calculated chain rule" begin

        for T in (Float32, Float64)

            Q = T.([
                0.0  0.5;
                -0.5 0.0
            ])

            W = T.([
                1  2;
                0 -1;
                -2 1
            ])

            G = T.([
                1 -2;
                2  1;
                -1 0
            ])

            expected = T.([
                1.5   -0.75;
                -0.375 -2.5
            ])

            destination = fill(T(NaN), 2, 2)

            originals = deepcopy((Q, W, G))
            original_pointer = pointer(destination)

            tolerance = T === Float32 ? 1e-6 : 1e-12

            @test f(destination, Q, W, G) === nothing

            @test isapprox(
                destination, expected;
                    atol=tolerance, rtol=tolerance
            )

            @test pointer(destination) == original_pointer

            @test Q == originals[1]
            @test W == originals[2]
            @test G == originals[3]

        end

    end

    @testset "Reference parity and partial batches" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(2705)

            V, F, capacity = 17, 8, 32

            W = randn(rng, T, V, F)

            storage = zeros(T, F, capacity)

            tolerance = T === Float32 ? 1e-5 : 1e-12

            for B in (32, 7, 1)

                Q = tanh.(randn(rng, T, F, B))
                G = randn(rng, T, V, B)

                fill!(storage, T(-999))

                destination = @view storage[:, 1:B]

                expected =
                SyntherisML.context_hidden_gradients(
                    Q, W, G
                )

                @test f(destination, Q, W, G) === nothing

                @test isapprox(
                    destination, expected;
                        atol=tolerance, rtol=tolerance
                )

                unused = @view storage[:, (B + 1):capacity]

                @test all(==(T(-999)), unused)

            end

        end

    end

    @testset "Batch normalization invariant" begin

        Q = Float64.([
            0.0;
            0.5
        ])

        Q = reshape(Q, 2, 1)

        W = Float64.([
            1 2;
            3 4
        ])

        G = reshape(Float64.([1, -1]), 2, 1)

        single = zeros(Float64, 2, 1)

        f(single, Q, W, G)

        # Repeat the same example eight times.

        repeated_Q = repeat(Q, 1, 8)
        repeated_G = repeat(G, 1, 8)

        repeated = zeros(Float64, 2, 8)

        f(repeated, repeated_Q, W, repeated_G)

        @test repeated ≈ repeat(single ./ 8, 1, 8)

        @test vec(sum(repeated; dims=2)) ≈ vec(single)

    end

    @testset "Saturation and stale gradients" begin

        Q = Float32.([
            1 -1;
            0 0.5
        ])

        W = Float32.([
            1 2;
            3 4
        ])

        G = ones(Float32, 2, 2)

        destination = fill(42.0f0, 2, 2)

        f(destination, Q, W, G)

        @test all(iszero, destination[1, :])
        @test any(x -> !iszero(x), destination[2, :])

        fill!(G, 0.0f0)

        f(destination, Q, W, G)

        @test all(iszero, destination)

    end

    @testset "Independent finite differences" begin

        rng = MersenneTwister(2706)

        V, F, B = 5, 3, 4

        A = 0.2 .* randn(rng, Float64, F, B)
        W = 0.3 .* randn(rng, Float64, V, F)
        bias = randn(rng, Float64, V)

        y = Int32.([0, 2, 1, 4])

        Q = tanh.(A)

        Z = W * Q .+ reshape(bias, :, 1)

        G = SyntherisML.batch_logit_gradients(Z, y)

        analytical = zeros(Float64, F, B)

        f(analytical, Q, W, G)

        function loss_at(candidate_A)

            candidate_Q = tanh.(candidate_A)

            candidate_Z =
            W * candidate_Q .+ reshape(bias, :, 1)

            return SyntherisML.batch_cross_entropy_loss(
                candidate_Z, y
            )

        end

        h = 1e-6

        numerical = similar(A)

        for index in eachindex(A)

            plus = copy(A)
            minus = copy(A)

            plus[index] += h
            minus[index] -= h

            numerical[index] = (
            loss_at(plus) -
            loss_at(minus)
            ) / (2h)

        end

        @test isapprox(
            analytical, numerical;
                atol=2e-6, rtol=2e-5
        )

        @test all(isfinite, analytical)

    end

    @testset "Dimension validation" begin

        Q = zeros(Float32, 3, 2)
        W = zeros(Float32, 4, 3)
        G = zeros(Float32, 4, 2)

        destination = fill(42.0f0, 3, 2)

        @test_throws DimensionMismatch f(
            zeros(Float32, 4, 2), Q, W, G
        )

        @test_throws DimensionMismatch f(
            destination,
            Q,
            zeros(Float32, 4, 2),
            G
        )

        @test_throws DimensionMismatch f(
            destination,
            Q,
            W,
            zeros(Float32, 5, 2)
        )

        @test_throws DimensionMismatch f(
            destination,
            Q,
            W,
            zeros(Float32, 4, 3)
        )

        @test_throws ArgumentError f(
            zeros(Float32, 3, 0),
            zeros(Float32, 3, 0),
            W,
            zeros(Float32, 4, 0)
        )

        @test all(==(42.0f0), destination)

    end

    @testset "Alias protection" begin

        Q = ones(Float32, 3, 3)
        W = ones(Float32, 3, 3)
        G = ones(Float32, 3, 3)

        @test_throws ArgumentError f(Q, Q, W, G)
        @test_throws ArgumentError f(W, Q, W, G)
        @test_throws ArgumentError f(G, Q, W, G)

        @test all(isone, Q)
        @test all(isone, W)
        @test all(isone, G)

    end

end