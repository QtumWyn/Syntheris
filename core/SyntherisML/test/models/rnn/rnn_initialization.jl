
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Orthogonal recurrent initialization" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-5 : 1e-12

            @testset "Shape, precision and orthogonality" begin

                for H in (1, 2, 8, 32, 128)

                    for gain in (T(0.5), one(T), T(1.5))

                        rng = MersenneTwister(289)

                        W = SyntherisML.rnn_orthogonal_weights(
                            rng, T, H;
                                gain=gain
                        )

                        identity = Matrix{T}(I, H, H)

                        expected = gain^2 .* identity

                        @test size(W) == (H, H)
                        @test eltype(W) === T
                        @test all(isfinite, W)

                        @test isapprox(
                            W' * W,
                            expected;
                                rtol=tolerance,
                                atol=tolerance
                        )

                        @test isapprox(
                            W * W',
                            expected;
                                rtol=tolerance,
                                atol=tolerance
                        )

                        singular_values = svdvals(W)

                        @test isapprox(
                            singular_values,
                            fill(gain, H);
                                rtol=tolerance,
                                atol=tolerance
                        )

                    end

                end

            end

            @testset "Gradient norm transformation" begin

                H = 32

                for gain in (T(0.5), one(T), T(1.5))

                    rng = MersenneTwister(290)

                    W = SyntherisML.rnn_orthogonal_weights(
                        rng, T, H;
                            gain=gain
                    )

                    gradient = randn(rng, T, H)

                    expected = gain * norm(gradient)

                    actual = norm(W' * gradient)

                    @test isapprox(
                        actual,
                        expected;
                            rtol=tolerance,
                            atol=tolerance
                    )

                end

            end

            @testset "Reproducibility" begin

                H = 16

                A = SyntherisML.rnn_orthogonal_weights(
                    MersenneTwister(291), T, H
                )

                B = SyntherisML.rnn_orthogonal_weights(
                    MersenneTwister(291), T, H
                )

                C = SyntherisML.rnn_orthogonal_weights(
                    MersenneTwister(292), T, H
                )

                @test A == B
                @test A != C
                @test A !== B

            end

            @testset "Gain scaling" begin

                H = 16

                reference = SyntherisML.rnn_orthogonal_weights(
                    MersenneTwister(293), T, H
                )

                for gain in (T(0.5), T(1.5), T(2))

                    scaled = SyntherisML.rnn_orthogonal_weights(
                        MersenneTwister(293), T, H;
                            gain=gain
                    )

                    @test isapprox(
                        scaled,
                        gain .* reference;
                            rtol=tolerance,
                            atol=tolerance
                    )

                end

            end

            @testset "QR sign correction" begin

                H = 16

                rng = MersenneTwister(294)

                A = randn(rng, T, H, H)

                factorization = qr(A)

                Q = Matrix(factorization.Q)
                R = factorization.R

                signs = map(diag(R)) do value
                    return value < zero(T) ? -one(T) : one(T)
                end

                expected = Q * Diagonal(signs)

                actual = SyntherisML.rnn_orthogonal_weights(
                    MersenneTwister(294), T, H
                )

                @test isapprox(
                    actual,
                    expected;
                        rtol=tolerance,
                        atol=tolerance
                )

            end

            @testset "Invalid arguments" begin

                rng = MersenneTwister(295)

                for H in (0, -1)

                    @test_throws ArgumentError SyntherisML.rnn_orthogonal_weights(
                        rng, T, H
                    )

                end

                for gain in (
                zero(T),
                T(-1),
                T(NaN),
                T(Inf),
                T(-Inf)
                )

                    @test_throws ArgumentError SyntherisML.rnn_orthogonal_weights(
                        rng, T, 8;
                            gain=gain
                    )

                end

            end

        end

    end

    @test_throws ArgumentError SyntherisML.rnn_orthogonal_weights(
        MersenneTwister(296), Float16, 8
    )

end
