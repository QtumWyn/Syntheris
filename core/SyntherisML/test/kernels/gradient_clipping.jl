
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Global gradient clipping" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-6 : 1e-12

            @testset "Known analytical result" begin

                gradients = (
                T.([3.0, 4.0]),
                T.([12.0])
                )

                original_norm =
                SyntherisML.clip_global_gradients!(
                    gradients, 6.5
                )

                @test original_norm ≈ 13.0

                @test gradients[1] == T.([1.5, 2.0])
                @test gradients[2] == T.([6.0])

                @test SyntherisML.global_gradient_norm(
                    gradients
                ) ≈ 6.5

            end

            @testset "Clipping unnecessary" begin

                gradients = (
                T.([3, 4]),
                T.([12])
                )

                originals = deepcopy(gradients)

                original_norm =
                SyntherisML.clip_global_gradients!(
                    gradients, 20.0
                )

                @test original_norm ≈ 13.0
                @test gradients == originals

            end

            @testset "Exact threshold" begin

                gradients = (T.([3, 4]),)

                originals = deepcopy(gradients)

                @test SyntherisML.clip_global_gradients!(
                    gradients, 5.0
                ) == 5.0

                @test gradients == originals

            end

            @testset "Zero and empty gradients" begin

                @test SyntherisML.clip_global_gradients!(
                    (), 1.0
                ) === 0.0

                gradients = (
                zeros(T, 8),
                zeros(T, 4, 4),
                T[]
                )

                @test SyntherisML.clip_global_gradients!(
                    gradients, 1.0
                ) === 0.0

                @test all(g -> all(iszero, g), gradients)

            end

            @testset "Direction and buffer preservation" begin

                rng = MersenneTwister(300)

                gradients = (
                randn(rng, T, 128, 32),
                randn(rng, T, 128, 128),
                randn(rng, T, 128)
                )

                originals = deepcopy(gradients)

                pointers = map(pointer, gradients)

                threshold = 5.0

                expected_norm =
                SyntherisML.global_gradient_norm(
                    gradients
                )

                expected_multiplier = threshold / expected_norm

                actual_norm =
                SyntherisML.clip_global_gradients!(
                    gradients, threshold
                )

                @test actual_norm ≈ expected_norm

                @test isapprox(
                    SyntherisML.global_gradient_norm(
                        gradients
                    ),
                    threshold;
                        rtol=tolerance,
                        atol=0.0
                )

                for i in eachindex(gradients)

                    expected = T.(
                        originals[i] .* expected_multiplier
                    )

                    @test isapprox(
                        gradients[i],
                        expected;
                            rtol=tolerance,
                            atol=0.0
                    )

                end

                @test map(pointer, gradients) == pointers

            end

            @testset "Invalid thresholds" begin

                gradients = (T.([3, 4]),)

                originals = deepcopy(gradients)

                for invalid in (
                0.0, -1.0, NaN, Inf, -Inf
                )

                    @test_throws ArgumentError SyntherisML.clip_global_gradients!(
                        gradients, invalid
                    )

                    @test gradients == originals

                end

            end

            @testset "Nonfinite gradients before mutation" begin

                for invalid in (T(NaN), T(Inf), T(-Inf))

                    gradients = (
                    T.([3, 4]),
                    T.([12, invalid])
                    )

                    originals = deepcopy(gradients)

                    @test_throws ArgumentError SyntherisML.clip_global_gradients!(
                        gradients, 1.0
                    )

                    @test isequal(gradients, originals)

                end

            end

            @testset "Aliasing protection" begin

                shared = T.([3, 4])

                original = copy(shared)

                @test_throws ArgumentError SyntherisML.clip_global_gradients!(
                    (shared, shared), 1.0
                )

                @test shared == original

            end

        end

    end

    @testset "FP64 norm overflow" begin

        gradients = (
        [floatmax(Float64)],
        [floatmax(Float64)]
        )

        original_norm =
        SyntherisML.clip_global_gradients!(
            gradients, 1.0
        )

        @test original_norm == Inf

        @test all(g -> all(isfinite, g), gradients)

        @test isapprox(
            SyntherisML.global_gradient_norm(gradients),
            1.0;
                rtol=1e-12,
                atol=0.0
        )

        @test gradients[1][1] ≈ inv(sqrt(2.0))
        @test gradients[2][1] ≈ inv(sqrt(2.0))

    end

    @testset "Clipping multiplier underflow" begin

        gradients = (
        [1e200],
        [-1e200]
        )

        threshold = 1e-200

        SyntherisML.clip_global_gradients!(
            gradients, threshold
        )

        expected = threshold / sqrt(2.0)

        @test isapprox(
            gradients[1][1],
            expected;
                rtol=1e-12,
                atol=0.0
        )

        @test isapprox(
            gradients[2][1],
            -expected;
                rtol=1e-12,
                atol=0.0
        )

        @test isapprox(
            SyntherisML.global_gradient_norm(gradients),
            threshold;
                rtol=1e-12,
                atol=0.0
        )

    end

end
