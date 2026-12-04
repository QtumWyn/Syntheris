
using Test
using SyntherisML

@testset "Context embedding gradients" begin
    X = Int32.([
        0  1
        1  0
        0  3
    ])

    G = Float64.([
        1   7
        2   8
        3   9
        4  10
        5  11
        6  12
    ])

    V = 4

    grads = SyntherisML.context_embedding_gradients(G, X, V)

    @testset "Shape and numerical correctness" begin
        @test size(grads) == (4, 2)
        @test eltype(grads) == Float64

        @test grads == [
            15.0  18.0
            10.0  12.0
            0.0   0.0
            11.0  12.0
        ]

        @test grads[1, :] == [15.0, 18.0]
        @test all(iszero, grads[3, :])
        @test sum(grads) == sum(G)
    end

    @testset "Repeated tokens" begin
        repeated = SyntherisML.context_embedding_gradients(
        ones(Float64, 6, 2),
        zeros(Int32, 3, 2),
        V
        )

        @test repeated[1, :] == [6.0, 6.0]
        @test all(iszero, repeated[2:4, :])
    end

    @testset "Zero gradients" begin
        result = SyntherisML.context_embedding_gradients(
        zeros(Float64, 6, 2), X, V
        )

        @test size(result) == (4, 2)
        @test all(iszero, result)
    end

    @testset "Single token" begin
        result = SyntherisML.context_embedding_gradients(
        reshape(Float64[2, -3], 2, 1),
        reshape(Int32[1], 1, 1),
        3
        )

        @test result == [
            0.0   0.0
            2.0  -3.0
            0.0   0.0
        ]
    end

    @testset "Type preservation" begin
        result = SyntherisML.context_embedding_gradients(
        Float32.(G), X, V
        )

        @test result isa Matrix{Float32}
        @test result == Float32.(grads)
    end

    @testset "Gradient cancellation" begin
        result = SyntherisML.context_embedding_gradients(
            reshape(Float64[1, 2, -1, -2], 4, 1),
            zeros(Int32, 2, 1),
            2
        )

        @test all(iszero, result)
    end

    @testset "Argument validation" begin
        f = SyntherisML.context_embedding_gradients

        @test_throws ArgumentError f(G, X, 0)
        @test_throws ArgumentError f(G, X, -1)

        @test_throws DimensionMismatch f(
        zeros(Float64, 5, 2), X, V
        )

        @test_throws DimensionMismatch f(
        zeros(Float64, 6, 3), X, V
        )

        @test_throws ArgumentError f(
        G, fill(Int32(-1), 3, 2), V
        )

        @test_throws ArgumentError f(
        G, fill(Int32(V), 3, 2), V
        )

        @test_throws ArgumentError f(
        G, fill(Int32(V + 1), 3, 2), V
        )

        @test_throws ArgumentError f(
        zeros(Float64, 0, 2), X, V
        )

        @test_throws ArgumentError f(
        G, zeros(Int32, 0, 2), V
        )

        @test_throws ArgumentError f(
        zeros(Float64, 6, 0),
        zeros(Int32, 3, 0),
        V
        )
    end
end

@testset "In-place embedding gradients · 27.2E.3" begin

    f = SyntherisML.context_embedding_gradients!

    @testset "Hand-calculated scatter-add" begin

        for T in (Float32, Float64)

            X = Int32.([
                0 1;
                2 0
            ])

            dH = T.([
                1 5;
                2 6;
                3 7;
                4 8
            ])

            # Token 0 receives [1,2] + [7,8].
            # Token 1 receives [5,6].
            # Token 2 receives [3,4].
            # Token 3 is unused.

            expected = T.([
                8 10;
                5 6;
                3 4;
                0 0
            ])

            destination = fill(T(NaN), 4, 2)

            original_X = copy(X)
            original_dH = copy(dH)
            original_pointer = pointer(destination)

            @test f(destination, dH, X) === nothing

            @test destination == expected

            @test pointer(destination) == original_pointer

            @test X == original_X
            @test dH == original_dH

            # Unused embedding rows must be cleared.

            @test all(iszero, destination[4, :])

        end

    end

    @testset "Repeated token accumulation" begin

        X = zeros(Int32, 3, 4)

        dH = ones(Float32, 6, 4)

        destination = fill(42.0f0, 5, 2)

        f(destination, dH, X)

        @test destination[1, :] == Float32.([12, 12])

        @test all(iszero, destination[2:end, :])

        # Repeating the same call should produce the
        # same result, not double the gradient.

        f(destination, dH, X)

        @test destination[1, :] == Float32.([12, 12])

        @test all(iszero, destination[2:end, :])

        # Switch to another token.

        fill!(X, Int32(4))

        f(destination, dH, X)

        @test all(iszero, destination[1:4, :])

        @test destination[5, :] == Float32.([12, 12])

    end

    @testset "Reference parity and partial batches" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(2708)

            V, C, D, capacity = 17, 4, 8, 32

            storage = randn(rng, T, C * D, capacity)

            destination = zeros(T, V, D)

            tolerance = T === Float32 ? 2e-5 : 1e-12

            for B in (32, 7, 1)

                X = Int32.(
                    rand(rng, 0:(V - 1), C, B)
                )

                dH = @view storage[:, 1:B]

                original_storage = copy(storage)

                fill!(destination, T(NaN))

                expected =
                SyntherisML.context_embedding_gradients(
                    dH, X, V
                )

                @test f(destination, dH, X) === nothing

                @test isapprox(
                    destination, expected;
                        atol=tolerance, rtol=tolerance
                )

                @test storage == original_storage

            end

        end

    end

    @testset "Gradient conservation" begin

        rng = MersenneTwister(2709)

        V, C, D, B = 17, 4, 8, 7

        X = Int32.(
            rand(rng, 0:(V - 1), C, B)
        )

        dH = randn(rng, Float64, C * D, B)

        destination = zeros(Float64, V, D)

        f(destination, dH, X)

        # Every context-feature gradient must contribute
        # exactly once to the embedding gradient matrix.

        for d in 1:D

            expected = 0.0

            for b in 1:B
                for c in 1:C

                    row = (c - 1) * D + d

                    expected += dH[row, b]

                end
            end

            @test isapprox(
                sum(destination[:, d]),
                expected;
                    atol=1e-12, rtol=1e-12
            )

        end

    end

    @testset "Zero gradients" begin

        X = zeros(Int32, 2, 3)

        dH = zeros(Float32, 4, 3)

        destination = fill(42.0f0, 5, 2)

        f(destination, dH, X)

        @test all(iszero, destination)

    end

    @testset "Validation before mutation" begin

        X = zeros(Int32, 2, 3)
        dH = ones(Float32, 4, 3)

        destination = fill(42.0f0, 5, 2)

        @test_throws DimensionMismatch f(
            destination,
            zeros(Float32, 5, 3),
            X
        )

        @test_throws DimensionMismatch f(
            destination,
            zeros(Float32, 4, 4),
            X
        )

        for invalid in (-1, 5)

            bad_X = copy(X)
            bad_X[end] = Int32(invalid)

            @test_throws ArgumentError f(
                destination, dH, bad_X
            )

            @test all(==(42.0f0), destination)

        end

        @test_throws ArgumentError f(
            destination,
            zeros(Float32, 4, 0),
            zeros(Int32, 2, 0)
        )

        # Valid dimensions, but aliased storage.

        square = ones(Float32, 2, 2)

        @test_throws ArgumentError f(
            square,
            square,
            zeros(Int32, 1, 2)
        )

        @test all(isone, square)

    end

end