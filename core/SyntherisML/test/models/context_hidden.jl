
using Test
using Random
using SyntherisML

@testset "Context hidden activations · 26.4" begin

    @testset "Hand-calculated activations" begin
        H = Float32.([
            1 2
            2 0
            3 4
            0 1
        ])

        W = Float32.([
            1  0  0  0
            0  1  1  0
            1 -1  0  1
        ])

        b = Float32.([0, -2, 1])

        # Manually calculated:
        #
        # A = W * H + b
        #
        # A = [1 2]
        #     [3 2]
        #     [0 4]

        expected = tanh.(Float32.([
            1 2
            3 2
            0 4
        ]))

        H_before = copy(H)
        W_before = copy(W)
        b_before = copy(b)

        actual = SyntherisML.context_hidden_activations(
            H, W, b
        )

        @test actual isa Matrix{Float32}
        @test size(actual) == (3, 2)
        @test isapprox(actual, expected; atol=1e-6)

        @test H == H_before
        @test W == W_before
        @test b == b_before

        @test all(isfinite, actual)
        @test all(abs.(actual) .<= 1f0)
    end

    @testset "Bias broadcasting" begin
        H = Float32.([
            1 2 3
            4 5 6
        ])

        W = zeros(Float32, 2, 2)
        b = Float32.([1, -1])

        actual = SyntherisML.context_hidden_activations(
            H, W, b
        )

        expected = Float32.([
            tanh(1f0)  tanh(1f0)  tanh(1f0)
            tanh(-1f0) tanh(-1f0) tanh(-1f0)
        ])

        @test size(actual) == (2, 3)
        @test isapprox(actual, expected; atol=1e-6)
    end

    @testset "Numerical saturation" begin
        H = Float32.([0 100 -100])
        W = ones(Float32, 1, 1)
        b = zeros(Float32, 1)

        actual = SyntherisML.context_hidden_activations(
            H, W, b
        )

        @test actual[1, 1] == 0f0
        @test isapprox(actual[1, 2], 1f0; atol=1e-6)
        @test isapprox(actual[1, 3], -1f0; atol=1e-6)
        @test all(isfinite, actual)
    end

    @testset "Real context embedding integration" begin
        rng = MersenneTwister(2026)

        V, D, C, B, F = 7, 4, 3, 6, 8

        E = randn(rng, Float32, V, D)
        X = Int32.(rand(rng, 0:(V - 1), C, B))

        H = SyntherisML.gather_context_embeddings(
            E, X
        )

        W = randn(rng, Float32, F, C * D)
        b = randn(rng, Float32, F)

        expected = tanh.(W * H .+ reshape(b, :, 1))

        actual = SyntherisML.context_hidden_activations(
            H, W, b
        )

        @test size(H) == (C * D, B)
        @test size(actual) == (F, B)

        @test isapprox(
            actual, expected;
                atol=1e-5, rtol=1e-5
        )

        @test all(isfinite, actual)
    end

    @testset "Float64 precision" begin
        H = Float64.([
            1 2
            3 4
        ])

        W = Float64.([0.1 -0.2])
        b = Float64.([0.5])

        actual = SyntherisML.context_hidden_activations(
            H, W, b
        )

        expected = tanh.(W * H .+ reshape(b, :, 1))

        @test actual isa Matrix{Float64}
        @test isapprox(actual, expected; atol=1e-12)
    end

    @testset "Argument validation" begin
        H = zeros(Float32, 2, 3)
        W = zeros(Float32, 4, 2)
        b = zeros(Float32, 4)

        @test_throws ArgumentError SyntherisML.context_hidden_activations(
            zeros(Float32, 0, 3),
            zeros(Float32, 4, 0),
            b
        )

        @test_throws ArgumentError SyntherisML.context_hidden_activations(
            zeros(Float32, 2, 0),
            W, b
        )

        @test_throws ArgumentError SyntherisML.context_hidden_activations(
            H,
            zeros(Float32, 0, 2),
            Float32[]
        )

        @test_throws DimensionMismatch SyntherisML.context_hidden_activations(
            H,
            zeros(Float32, 4, 3),
            b
        )

        @test_throws DimensionMismatch SyntherisML.context_hidden_activations(
            H,
            W,
            zeros(Float32, 3)
        )
    end
end

@testset "In-place hidden activations · 27.2C" begin

    f = SyntherisML.context_hidden_activations!

    @testset "Hand-calculated activations" begin

        for T in (Float32, Float64)

            H = T.([
                1 2;
                2 0;
                3 4;
                0 1
            ])

            W = T.([
                1  0 0 0;
                0  1 1 0;
                1 -1 0 1
            ])

            b = T.([0, -2, 1])

            expected = tanh.(T.([
                1 2;
                3 2;
                0 4
            ]))

            destination = fill(T(NaN), 3, 2)

            originals = deepcopy((H, W, b))
            original_pointer = pointer(destination)

            tolerance = T === Float32 ? 1e-6 : 1e-12

            @test f(destination, H, W, b) === nothing

            @test isapprox(
                destination, expected;
                    atol=tolerance, rtol=tolerance
            )

            @test pointer(destination) == original_pointer
            @test all(isfinite, destination)
            @test all(x -> abs(x) <= one(T), destination)

            @test H == originals[1]
            @test W == originals[2]
            @test b == originals[3]

        end

    end

    @testset "Reference parity and partial batches" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(2703)

            U, F, capacity = 32, 17, 32

            W = T(0.1) .* randn(rng, T, F, U)
            bias = randn(rng, T, F)

            storage = zeros(T, F, capacity)

            tolerance = T === Float32 ? 1e-5 : 1e-12

            for B in (32, 7, 1)

                H = randn(rng, T, U, B)

                fill!(storage, T(-999))

                destination = @view storage[:, 1:B]

                expected =
                SyntherisML.context_hidden_activations(
                    H, W, bias
                )

                @test f(destination, H, W, bias) === nothing

                @test isapprox(
                    destination, expected;
                        atol=tolerance, rtol=tolerance
                )

                unused = @view storage[:, (B + 1):capacity]

                @test all(==(T(-999)), unused)

            end

        end

    end

    @testset "Bias broadcasting and repeated reuse" begin

        H = ones(Float32, 2, 4)
        W = zeros(Float32, 3, 2)

        bias = Float32.([1, -1, 0])

        destination = fill(42.0f0, 3, 4)

        f(destination, H, W, bias)

        expected = repeat(
            reshape(tanh.(bias), :, 1), 1, 4
        )

        @test destination ≈ expected

        fill!(bias, 0.0f0)

        f(destination, H, W, bias)

        @test all(iszero, destination)

    end

    @testset "Activation saturation" begin

        H = Float64.([0 100 -100])
        W = ones(Float64, 1, 1)
        bias = zeros(Float64, 1)

        destination = fill(NaN, 1, 3)

        f(destination, H, W, bias)

        @test destination[1, 1] == 0.0
        @test destination[1, 2] ≈ 1.0
        @test destination[1, 3] ≈ -1.0
        @test all(isfinite, destination)

    end

    @testset "Dimension validation" begin

        H = zeros(Float32, 3, 4)
        W = zeros(Float32, 5, 3)
        bias = zeros(Float32, 5)

        destination = fill(42.0f0, 5, 4)

        @test_throws DimensionMismatch f(
            zeros(Float32, 4, 4), H, W, bias
        )

        @test_throws DimensionMismatch f(
            zeros(Float32, 5, 3), H, W, bias
        )

        @test_throws DimensionMismatch f(
            destination,
            H,
            zeros(Float32, 5, 2),
            bias
        )

        @test_throws DimensionMismatch f(
            destination,
            H,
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

        H = ones(Float32, 3, 3)
        W = ones(Float32, 3, 3)
        bias = zeros(Float32, 3)

        original_H = copy(H)
        original_W = copy(W)

        @test_throws ArgumentError f(H, H, W, bias)
        @test_throws ArgumentError f(W, H, W, bias)

        destination = ones(Float32, 3, 3)
        aliased_bias = @view destination[:, 1]

        @test_throws ArgumentError f(
            destination, H, W, aliased_bias
        )

        @test H == original_H
        @test W == original_W
        @test all(isone, destination)

    end

end