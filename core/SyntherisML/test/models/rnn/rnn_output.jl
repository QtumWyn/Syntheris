
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Recurrent vocabulary projection" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-5 : 1e-12

            @testset "Known analytical result" begin

                history = T.([
                    99   1   3
                    -99   2  -4
                ])

                weights = T.([
                    1   0
                    0   1
                    1  -1
                ])

                bias = T.([0.5, -0.5, 2.0])

                expected = T.([
                    1.5   3.5
                    1.5  -4.5
                    1.0   9.0
                ])

                actual =
                SyntherisML.rnn_sequence_logits(
                    history, weights, bias
                )

                @test actual == expected
                @test eltype(actual) === T
                @test size(actual) == (3, 2)

                destination = fill(T(NaN), 3, 2)

                @test SyntherisML.rnn_sequence_logits!(
                    destination, history, weights, bias
                ) === nothing

                @test destination == expected

            end

            @testset "Initial hidden state exclusion" begin

                rng = MersenneTwister(316)

                V, H, L = 7, 5, 4

                history = randn(rng, T, H, L + 1)
                weights = randn(rng, T, V, H)
                bias = randn(rng, T, V)

                original =
                SyntherisML.rnn_sequence_logits(
                    history, weights, bias
                )

                history[:, 1] .= T(1000)

                modified =
                SyntherisML.rnn_sequence_logits(
                    history, weights, bias
                )

                @test original == modified

            end

            @testset "Reference equivalence and reuse" begin

                rng = MersenneTwister(317)

                V, H = 65, 128

                weights = randn(rng, T, V, H)
                bias = randn(rng, T, V)

                original_weights = copy(weights)
                original_bias = copy(bias)

                for L in (0, 1, 7, 128)

                    destination = Matrix{T}(undef, V, L)

                    original_pointer = pointer(destination)

                    for _ in 1:3

                        history = randn(rng, T, H, L + 1)

                        original_history = copy(history)

                        expected =
                        SyntherisML.rnn_sequence_logits(
                            history, weights, bias
                        )

                        fill!(destination, T(NaN))

                        SyntherisML.rnn_sequence_logits!(
                            destination,
                            history,
                            weights,
                            bias
                        )

                        @test size(destination) == (V, L)

                        @test isapprox(
                            destination, expected;
                                rtol=tolerance,
                                atol=tolerance
                        )

                        @test pointer(destination) ==
                        original_pointer

                        @test history == original_history
                        @test weights == original_weights
                        @test bias == original_bias

                    end

                end

            end

            @testset "Single vocabulary token" begin

                history = T.([
                    0  1  2
                    0  3  4
                ])

                weights = reshape(T.([2, 3]), 1, 2)

                bias = T.([1])

                expected = reshape(T.([12, 17]), 1, 2)

                @test SyntherisML.rnn_sequence_logits(
                    history, weights, bias
                ) == expected

            end

            @testset "Noncontiguous destination" begin

                rng = MersenneTwister(318)

                V, H, L = 7, 5, 4

                history = randn(rng, T, H, L + 1)
                weights = randn(rng, T, V, H)
                bias = randn(rng, T, V)

                backing = fill(T(-42), V, 2L)

                destination = @view backing[:, 1:2:(2L)]

                expected =
                SyntherisML.rnn_sequence_logits(
                    history, weights, bias
                )

                SyntherisML.rnn_sequence_logits!(
                    destination, history, weights, bias
                )

                @test isapprox(
                    destination, expected;
                        rtol=tolerance,
                        atol=tolerance
                )

                @test all(
                    ==(T(-42)),
                    @view backing[:, 2:2:(2L)]
                )

            end

            @testset "Invalid dimensions" begin

                history = zeros(T, 4, 6)
                weights = zeros(T, 3, 4)
                bias = zeros(T, 3)

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_logits(
                    history, zeros(T, 3, 5), bias
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_logits(
                    history, weights, zeros(T, 4)
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_logits(
                    zeros(T, 4, 0), weights, bias
                )

                destination = fill(T(-42), 3, 6)

                original = copy(destination)

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_logits!(
                    destination, history, weights, bias
                )

                @test destination == original

            end

            @testset "Nonfinite inputs before mutation" begin

                for invalid in (T(NaN), T(Inf), T(-Inf))

                    for invalid_buffer in 1:3

                        history = zeros(T, 4, 6)
                        weights = zeros(T, 3, 4)
                        bias = zeros(T, 3)

                        buffers = (history, weights, bias)

                        buffers[invalid_buffer][end] = invalid

                        destination = fill(T(-42), 3, 5)

                        original = copy(destination)

                        @test_throws ArgumentError SyntherisML.rnn_sequence_logits!(
                            destination,
                            history,
                            weights,
                            bias
                        )

                        @test destination == original

                    end

                end

            end

            @testset "Aliasing protection" begin

                history = ones(T, 4, 5)

                weights = Matrix{T}(I, 4, 4)
                bias = zeros(T, 4)

                destination = @view history[:, 2:end]

                original = copy(history)

                @test_throws ArgumentError SyntherisML.rnn_sequence_logits!(
                    destination, history, weights, bias
                )

                @test history == original

            end

        end

    end

end
