
using Random
using Test

@testset "Embedding scatter-add layouts" begin

    scatter! = SyntherisML.scatter_context_embedding_gradients_layout!

    @testset "Known repeated-token gradients" begin

        for T in (Float32, Float64)

            X = Int32.([
                0 2;
                0 0
            ])

            G = T.([
                1 5;
                2 6;
                3 7;
                4 8
            ])

            expected = T.([
                11 14;
                0  0;
                5  6
            ])

            original_G = copy(G)
            original_X = copy(X)

            for df in (false, true)
                for simd in (false, true)

                    shape = df ? (2, 3) : (3, 2)

                    destination = fill(T(NaN), shape...)

                    reference = df ? permutedims(expected) : expected

                    @test scatter!(
                        destination,
                        G,
                        X,
                        Val(df),
                        Val(simd)
                    ) === nothing

                    @test destination == reference

                    # Verify that repeated calls clear
                    # previously accumulated gradients.
                    scatter!(
                        destination,
                        G,
                        X,
                        Val(df),
                        Val(simd)
                    )

                    @test destination == reference

                end
            end

            @test G == original_G
            @test X == original_X

        end

    end

    @testset "Randomized reference parity" begin

        rng = MersenneTwister(2734)

        for T in (Float32, Float64)

            for (V, D, C, B) in (
            (1, 1, 1, 1),
            (3, 7, 2, 5),
            (17, 13, 4, 7),
            (65, 32, 8, 32),
            (65, 32, 8, 256),
            (257, 33, 5, 19),
            (4096, 128, 8, 32)
            )

                X = Int32.(
                    rand(rng, 0:(V - 1), C, B)
                )

                G = randn(rng, T, C * D, B)

                expected = zeros(T, V, D)

                SyntherisML.context_embedding_gradients!(
                    expected, G, X
                )

                for df in (false, true)
                    for simd in (false, true)

                        shape = df ? (D, V) : (V, D)

                        actual = fill(T(NaN), shape...)

                        reference = df ? permutedims(expected) : expected

                        scatter!(
                            actual,
                            G,
                            X,
                            Val(df),
                            Val(simd)
                        )

                        @test actual == reference
                        @test all(isfinite, actual)

                        # An extreme repeated-token workload.
                        repeated_X = zeros(Int32, C, B)

                        SyntherisML.context_embedding_gradients!(
                            expected, G, repeated_X
                        )

                        repeated_reference = df ? permutedims(expected) : expected

                        scatter!(
                            actual,
                            G,
                            repeated_X,
                            Val(df),
                            Val(simd)
                        )

                        @test actual == repeated_reference

                        # Restore the reference for the next variant.
                        SyntherisML.context_embedding_gradients!(
                            expected, G, X
                        )

                    end
                end

            end

        end

    end

    @testset "Partial and shuffled contexts" begin

        rng = MersenneTwister(2735)

        for T in (Float32, Float64)

            V, D, C = 65, 32, 8

            X = Int32.(
                rand(rng, 0:(V - 1), C, 64)
            )

            G = randn(rng, T, C * D, 32)

            order = randperm(rng, 64)

            for B in (32, 7, 1, 19, 32)

                for indices in (
                1:B,
                @view(order[1:B])
                )

                    batch = @view X[:, indices]
                    gradients = @view G[:, 1:B]

                    expected = zeros(T, V, D)

                    SyntherisML.context_embedding_gradients!(
                        expected, gradients, batch
                    )

                    for df in (false, true)
                        for simd in (false, true)

                            shape = df ? (D, V) : (V, D)

                            destination = fill(T(NaN), shape...)

                            reference = df ? permutedims(expected) : expected

                            scatter!(
                                destination,
                                gradients,
                                batch,
                                Val(df),
                                Val(simd)
                            )

                            @test destination == reference

                        end
                    end

                end

            end

        end

    end

    @testset "Validation before mutation" begin

        for T in (Float32, Float64)

            G = ones(T, 4, 2)

            X = Int32.([
                0 2;
                1 0
            ])

            for df in (false, true)
                for simd in (false, true)

                    layout = Val(df)
                    mode = Val(simd)

                    shape = df ? (2, 3) : (3, 2)

                    destination = ones(T, shape...)
                    original = copy(destination)

                    invalid_X = copy(X)
                    invalid_X[end] = 3

                    @test_throws ArgumentError scatter!(
                        destination, G, invalid_X, layout, mode
                    )

                    @test destination == original

                    invalid_X[end] = -1

                    @test_throws ArgumentError scatter!(
                        destination, G, invalid_X, layout, mode
                    )

                    @test destination == original

                    @test_throws DimensionMismatch scatter!(
                        destination,
                        zeros(T, 3, 2),
                        X, layout, mode
                    )

                    @test_throws DimensionMismatch scatter!(
                        destination,
                        zeros(T, 4, 3),
                        X, layout, mode
                    )

                    @test_throws ArgumentError scatter!(
                        destination,
                        zeros(T, 0, 2),
                        zeros(Int32, 0, 2),
                        layout, mode
                    )

                    @test_throws ArgumentError scatter!(
                        destination,
                        zeros(T, 4, 0),
                        zeros(Int32, 2, 0),
                        layout, mode
                    )

                    alias_buffer = ones(T, 4, 4)
                    alias_X = zeros(Int32, 1, 4)

                    @test_throws ArgumentError scatter!(
                        alias_buffer,
                        alias_buffer,
                        alias_X,
                        layout,
                        mode
                    )

                    @test all(==(one(T)), alias_buffer)
                    @test destination == original

                end
            end
        end

    end

end
