
using Random

@testset "Embedding layout kernels" begin

    gather! = SyntherisML.gather_context_embeddings_layout!

    @testset "Known embedding values" begin

        for T in (Float32, Float64)

            E = T.([
                10 11;
                20 21;
                30 31
            ])

            ET = permutedims(E)

            X = Int32.([
                0 2;
                1 0
            ])

            expected = T.([
                10 30;
                11 31;
                20 10;
                21 11
            ])

            original_E = copy(E)
            original_ET = copy(ET)
            original_X = copy(X)

            for dimension_first in (false, true)
                for use_simd in (false, true)

                    source = dimension_first ? ET : E
                    H = fill(T(NaN), 4, 2)

                    @test gather!(
                        H,
                        source,
                        X,
                        Val(dimension_first),
                        Val(use_simd)
                    ) === nothing

                    @test H == expected
                    @test all(isfinite, H)

                end
            end

            @test E == original_E
            @test ET == original_ET
            @test X == original_X

        end

    end

    @testset "Randomized reference parity" begin

        rng = MersenneTwister(273)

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

                E = randn(rng, T, V, D)
                ET = permutedims(E)

                X = Int32.(
                    rand(rng, 0:(V - 1), C, B)
                )

                expected = zeros(T, C * D, B)

                SyntherisML.gather_context_embeddings!(
                    expected, E, X
                )

                for dimension_first in (false, true)
                    for use_simd in (false, true)

                        source = dimension_first ? ET : E

                        H = fill(T(NaN), C * D, B)

                        gather!(
                            H,
                            source,
                            X,
                            Val(dimension_first),
                            Val(use_simd)
                        )

                        @test H == expected
                        @test all(isfinite, H)

                    end
                end
            end

        end

    end

    @testset "Partial and shuffled batches" begin

        rng = MersenneTwister(274)

        for T in (Float32, Float64)

            V, D, C = 65, 32, 8

            E = randn(rng, T, V, D)
            ET = permutedims(E)

            X = Int32.(
                rand(rng, 0:(V - 1), C, 64)
            )

            indices = randperm(rng, 64)
            backing = fill(T(NaN), C * D, 32)

            for B in (32, 7, 1, 19, 32)

                for selected in (
                1:B,
                @view(indices[1:B])
                )

                    batch = @view X[:, selected]
                    destination = @view backing[:, 1:B]

                    expected = zeros(T, C * D, B)

                    SyntherisML.gather_context_embeddings!(
                        expected, E, batch
                    )

                    for dimension_first in (false, true)
                        for use_simd in (false, true)

                            fill!(backing, T(NaN))

                            source = dimension_first ? ET : E

                            gather!(
                                destination,
                                source,
                                batch,
                                Val(dimension_first),
                                Val(use_simd)
                            )

                            @test destination == expected

                            @test all(
                                isnan,
                                @view(backing[:, B + 1:32])
                            )

                        end
                    end

                end
            end

        end

    end

    @testset "Validation and mutation safety" begin

        for T in (Float32, Float64)

            E = ones(T, 3, 2)
            ET = permutedims(E)

            X = Int32.([
                0 2;
                1 0
            ])

            for dimension_first in (false, true)
                for use_simd in (false, true)

                    source = dimension_first ? ET : E

                    layout = Val(dimension_first)
                    mode = Val(use_simd)

                    H = zeros(T, 4, 2)
                    original = copy(H)

                    invalid_X = copy(X)
                    invalid_X[end] = 3

                    @test_throws ArgumentError gather!(
                        H, source, invalid_X, layout, mode
                    )

                    @test H == original

                    invalid_X[end] = -1

                    @test_throws ArgumentError gather!(
                        H, source, invalid_X, layout, mode
                    )

                    @test H == original

                    @test_throws DimensionMismatch gather!(
                        zeros(T, 3, 2),
                        source, X, layout, mode
                    )

                    @test_throws DimensionMismatch gather!(
                        zeros(T, 4, 3),
                        source, X, layout, mode
                    )

                    @test_throws ArgumentError gather!(
                        zeros(T, 0, 2),
                        source,
                        zeros(Int32, 0, 2),
                        layout, mode
                    )

                    @test_throws ArgumentError gather!(
                        zeros(T, 4, 0),
                        source,
                        zeros(Int32, 2, 0),
                        layout, mode
                    )

                    alias_source = ones(T, 4, 4)
                    alias_X = zeros(Int32, 1, 4)

                    @test_throws ArgumentError gather!(
                        alias_source,
                        alias_source,
                        alias_X,
                        layout, mode
                    )

                    @test all(==(one(T)), alias_source)

                end
            end

        end

    end

end
