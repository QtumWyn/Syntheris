
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Recurrent language-model loss" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-6 : 1e-12

            @testset "Uniform predictions" begin

                logits = zeros(T, 4, 2)

                targets = UInt8.([0, 3])

                gradients = fill(T(NaN), 4, 2)

                expected_grads = T.([
                    -0.375   0.125
                    0.125   0.125
                    0.125   0.125
                    0.125  -0.375
                ])

                expected_loss = log(4.0)

                @test SyntherisML.rnn_language_loss(
                    logits, targets
                ) ≈ expected_loss

                actual_loss =
                SyntherisML.rnn_language_loss!(
                    gradients, logits, targets
                )

                @test actual_loss ≈ expected_loss

                @test gradients == expected_grads

                @test all(iszero, logits)

            end

            @testset "Known probabilities" begin

                probabilities = [
                    0.2  0.6
                    0.3  0.1
                    0.5  0.3
                ]

                logits = T.(log.(probabilities))

                targets = UInt8.([2, 0])

                gradients = Matrix{T}(undef, 3, 2)

                expected_loss = -(
                log(0.5) + log(0.6)
                ) / 2

                expected_grads = T.([
                    0.10  -0.20
                    0.15   0.05
                    -0.25   0.15
                ])

                actual_loss =
                SyntherisML.rnn_language_loss!(
                    gradients, logits, targets
                )

                @test isapprox(
                    actual_loss,
                    expected_loss;
                        rtol=tolerance,
                        atol=tolerance
                )

                @test isapprox(
                    gradients,
                    expected_grads;
                        rtol=tolerance,
                        atol=tolerance
                )

            end

            @testset "Byte-token boundaries" begin

                logits = zeros(T, 256, 4)

                targets = UInt8.([0, 127, 128, 255])

                gradients = Matrix{T}(undef, 256, 4)

                actual_loss =
                SyntherisML.rnn_language_loss!(
                    gradients, logits, targets
                )

                @test actual_loss ≈ log(256.0)

                @test gradients[1, 1] == T(-255 / 1024)

                @test gradients[256, 4] == T(-255 / 1024)

                @test gradients[255, 4] == T(1 / 1024)

                @test all(iszero, sum(gradients; dims=1))

            end

            @testset "Stable large logits" begin

                logits = T.([
                    1000  -1000
                    1001   -999
                    1002   -998
                ])

                shifted = T.([
                    0  0
                    1  1
                    2  2
                ])

                targets = [2, 0]

                gradients = Matrix{T}(undef, 3, 2)

                loss = SyntherisML.rnn_language_loss!(
                    gradients, logits, targets
                )

                expected = SyntherisML.rnn_language_loss(
                    shifted, targets
                )

                @test isfinite(loss)

                @test isapprox(
                    loss, expected;
                        rtol=tolerance,
                        atol=tolerance
                )

                @test all(isfinite, gradients)

            end

            @testset "Single vocabulary token" begin

                logits = T.([10 -20 30])

                targets = UInt8.([0, 0, 0])

                gradients = fill(T(NaN), 1, 3)

                @test SyntherisML.rnn_language_loss(
                    logits, targets
                ) == 0.0

                @test SyntherisML.rnn_language_loss!(
                    gradients, logits, targets
                ) == 0.0

                @test all(iszero, gradients)

            end

            @testset "Reference parity and workspace reuse" begin

                rng = MersenneTwister(326)

                V, L = 256, 128

                gradients = Matrix{T}(undef, V, L)

                original_pointer = pointer(gradients)

                for _ in 1:5

                    logits = randn(rng, T, V, L)

                    targets = rand(rng, UInt8, L)

                    original_logits = copy(logits)
                    original_targets = copy(targets)

                    fill!(gradients, T(NaN))

                    expected =
                    SyntherisML.rnn_language_loss(
                        logits, targets
                    )

                    actual =
                    SyntherisML.rnn_language_loss!(
                        gradients, logits, targets
                    )

                    @test isapprox(
                        actual, expected;
                            rtol=tolerance,
                            atol=tolerance
                    )

                    @test all(isfinite, gradients)

                    @test maximum(
                        abs, sum(gradients; dims=1)
                    ) <= tolerance

                    @test logits == original_logits

                    @test targets == original_targets

                    @test pointer(gradients) ==
                    original_pointer

                end

            end

            @testset "Invalid inputs before mutation" begin

                logits = zeros(T, 4, 2)

                gradients = fill(T(-42), 4, 2)

                for targets in ([0, -1], [0, 4])

                    @test_throws ArgumentError SyntherisML.rnn_language_loss!(
                        gradients, logits, targets
                    )

                    @test all(==(T(-42)), gradients)

                end

                @test_throws DimensionMismatch SyntherisML.rnn_language_loss!(
                    gradients, logits, [0]
                )

                @test all(==(T(-42)), gradients)

                @test_throws DimensionMismatch SyntherisML.rnn_language_loss!(
                    zeros(T, 3, 2), logits, [0, 1]
                )

                for invalid in (T(NaN), T(Inf), T(-Inf))

                    invalid_logits = copy(logits)
                    invalid_logits[end] = invalid

                    @test_throws ArgumentError SyntherisML.rnn_language_loss!(
                        gradients, invalid_logits, [0, 1]
                    )

                    @test all(==(T(-42)), gradients)

                end

                @test_throws ArgumentError SyntherisML.rnn_language_loss(
                    zeros(T, 4, 0), Int[]
                )

                @test_throws ArgumentError SyntherisML.rnn_language_loss!(
                    zeros(T, 4, 0),
                    zeros(T, 4, 0),
                    Int[]
                )

            end

            @testset "Aliasing protection" begin

                logits = ones(T, 4, 2)

                original = copy(logits)

                @test_throws ArgumentError SyntherisML.rnn_language_loss!(
                    logits, logits, [0, 1]
                )

                @test logits == original

            end

        end

    end

end
