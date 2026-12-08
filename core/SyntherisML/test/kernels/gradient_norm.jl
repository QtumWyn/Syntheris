
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Global gradient norm" begin

    @testset "Known analytical results" begin

        for T in (Float32, Float64)

            gradients = (
            T.([3.0, 4.0]),
            T.([12.0])
            )

            result = SyntherisML.global_gradient_norm(
                gradients
            )

            @test result ≈ 13.0
            @test result isa Float64

            gradients = (
            T.([-3.0, -4.0]),
            T.([-12.0])
            )

            @test SyntherisML.global_gradient_norm(
                gradients
            ) ≈ 13.0

        end

    end

    @testset "Mixed buffer dimensions" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(299)

            gradients = (
            randn(rng, T, 128, 32),
            randn(rng, T, 128, 128),
            randn(rng, T, 128)
            )

            originals = deepcopy(gradients)

            flattened = vcat(
                vec(gradients[1]),
                vec(gradients[2]),
                gradients[3]
            )

            expected = norm(Float64.(flattened))

            actual = SyntherisML.global_gradient_norm(
                gradients
            )

            @test isapprox(
                actual,
                expected;
                    rtol=1e-12,
                    atol=0.0
            )

            @test gradients == originals

            @test isapprox(
                SyntherisML.global_gradient_norm(
                    reverse(gradients)
                ),
                expected;
                    rtol=1e-12,
                    atol=0.0
            )

        end

    end

    @testset "Zero and empty gradients" begin

        @test SyntherisML.global_gradient_norm(
            ()
        ) === 0.0

        for T in (Float32, Float64)

            @test SyntherisML.global_gradient_norm(
                (zeros(T, 10), zeros(T, 4, 4))
            ) === 0.0

            @test SyntherisML.global_gradient_norm(
                (T[], zeros(T, 3, 0))
            ) === 0.0

            @test SyntherisML.global_gradient_norm(
                (T[], T.([3, 4]), T[])
            ) ≈ 5.0

        end

    end

    @testset "Overflow-resistant accumulation" begin

        gradients = (
        [1e200],
        [1e200]
        )

        expected = sqrt(2.0) * 1e200

        actual = SyntherisML.global_gradient_norm(
            gradients
        )

        @test isfinite(actual)

        @test isapprox(
            actual,
            expected;
                rtol=1e-12,
                atol=0.0
        )

    end

    @testset "Underflow-resistant accumulation" begin

        gradients = (
        [1e-200],
        [1e-200]
        )

        expected = sqrt(2.0) * 1e-200

        actual = SyntherisML.global_gradient_norm(
            gradients
        )

        @test actual > 0.0

        @test isapprox(
            actual,
            expected;
                rtol=1e-12,
                atol=0.0
        )

    end

    @testset "Large dynamic range" begin

        gradients = (
        [1e-200, 1e200],
        [3.0, -1e200]
        )

        expected = sqrt(2.0) * 1e200

        @test isapprox(
            SyntherisML.global_gradient_norm(
                gradients
            ),
            expected;
                rtol=1e-12,
                atol=0.0
        )

    end

    @testset "Invalid gradient values" begin

        for T in (Float32, Float64)

            for invalid in (T(NaN), T(Inf), T(-Inf))

                gradients = (
                T.([3, 4]),
                [invalid]
                )

                @test_throws ArgumentError SyntherisML.global_gradient_norm(
                    gradients
                )

            end

        end

        @test_throws ArgumentError SyntherisML.global_gradient_norm(
            (ones(Float16, 4),)
        )

    end

end



@testset "Precision-specialized gradient norm" begin

    @testset "Extreme FP32 magnitudes" begin

        for value in (
        floatmax(Float32),
        floatmin(Float32),
        nextfloat(0.0f0)
        )

            gradients = (
            [value],
            [-value]
            )

            expected = sqrt(2.0) * Float64(value)

            actual = SyntherisML.global_gradient_norm(
                gradients
            )

            @test isfinite(actual)
            @test actual > 0.0

            @test isapprox(
                actual,
                expected;
                    rtol=1e-12,
                    atol=0.0
            )

        end

    end

    @testset "Scaled reference equivalence" begin

        rng = MersenneTwister(301)

        gradients = (
        randn(rng, Float32, 128, 32),
        randn(rng, Float32, 128, 128),
        randn(rng, Float32, 128)
        )

        originals = deepcopy(gradients)

        scale, sumsq = SyntherisML._gradient_lassq(
            gradients,
            0.0,
            1.0
        )

        expected = scale * sqrt(sumsq)

        actual = SyntherisML.global_gradient_norm(
            gradients
        )

        @test isapprox(
            actual,
            expected;
                rtol=1e-12,
                atol=0.0
        )

        @test gradients == originals

    end

    @testset "Mixed precision fallback" begin

        gradients = (
        Float32[3, 4],
        Float64[12]
        )

        @test SyntherisML.global_gradient_norm(
            gradients
        ) ≈ 13.0

        for gradients in (
        ([1e200], Float32[3, 4]),
        (Float32[3, 4], [1e200])
        )

            @test isapprox(
                SyntherisML.global_gradient_norm(
                    gradients
                ),
                1e200;
                    rtol=1e-12,
                    atol=0.0
            )

        end

    end

    @testset "Nonfinite FP32 values" begin

        for invalid in (NaN32, Inf32, -Inf32)

            gradients = (
            Float32[3, 4],
            [invalid]
            )

            @test_throws ArgumentError SyntherisML.global_gradient_norm(
                gradients
            )

        end

    end

    @testset "Noncontiguous views" begin

        rng = MersenneTwister(302)

        A = randn(rng, Float32, 32, 32)

        gradient = @view A[:, 1:2:32]

        expected = norm(Float64.(gradient))

        actual = SyntherisML.global_gradient_norm(
            (gradient,)
        )

        @test isapprox(
            actual,
            expected;
                rtol=1e-12,
                atol=0.0
        )

    end

end
