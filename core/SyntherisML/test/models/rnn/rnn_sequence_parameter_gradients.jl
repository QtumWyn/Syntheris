
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Recurrent sequence parameter gradients" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-5 : 1e-12

            @testset "Known parameter gradients" begin

                X = T.([
                    1.0   2.0;
                    3.0  -1.0;
                    -2.0   1.0
                ])

                history = T.([
                    0.5  -0.25   0.125;
                    -0.5   0.75  -0.125
                ])

                delta = T.([
                    1.0  2.0;
                    -3.0  4.0
                ])

                arguments = (X, history, delta)
                originals = deepcopy(arguments)

                grads = SyntherisML.rnn_sequence_parameter_gradients(
                    arguments...
                )

                @test grads.input_weight_grads == T.([
                    5.0    1.0   0.0;
                    5.0  -13.0  10.0
                ])

                @test grads.recurrent_weight_grads == T.([
                    0.0  1.0;
                    -2.5  4.5
                ])

                @test grads.hidden_bias_grads == T.([
                    3.0, 1.0
                ])

                @test grads.input_weight_grads isa Matrix{T}
                @test grads.recurrent_weight_grads isa Matrix{T}
                @test grads.hidden_bias_grads isa Vector{T}

                @test arguments == originals

            end

            @testset "Explicit accumulation equivalence" begin

                rng = MersenneTwister(285)

                for L in (0, 1, 7, 128)

                    D, H = 3, 5

                    X = randn(rng, T, D, L)

                    history = tanh.(
                        randn(rng, T, H, L + 1)
                    )

                    # Initial state need not be a tanh output.
                    history[:, 1] .= T(2)

                    delta = randn(rng, T, H, L)

                    arguments = (X, history, delta)
                    originals = deepcopy(arguments)

                    expected_Wx = zeros(T, H, D)
                    expected_Wh = zeros(T, H, H)
                    expected_bias = zeros(T, H)

                    # Independent scalar reference.

                    for t in 1:L

                        for i in 1:H

                            expected_bias[i] += delta[i, t]

                            for j in 1:D

                                expected_Wx[i, j] +=
                                delta[i, t] * X[j, t]

                            end

                            for j in 1:H

                                expected_Wh[i, j] +=
                                delta[i, t] * history[j, t]

                            end

                        end

                    end

                    grads = SyntherisML.rnn_sequence_parameter_gradients(
                        arguments...
                    )

                    @test isapprox(
                        grads.input_weight_grads,
                        expected_Wx;
                            rtol=tolerance,
                            atol=tolerance
                    )

                    @test isapprox(
                        grads.recurrent_weight_grads,
                        expected_Wh;
                            rtol=tolerance,
                            atol=tolerance
                    )

                    @test isapprox(
                        grads.hidden_bias_grads,
                        expected_bias;
                            rtol=tolerance,
                            atol=tolerance
                    )

                    @test size(grads.input_weight_grads) == (H, D)
                    @test size(grads.recurrent_weight_grads) == (H, H)
                    @test length(grads.hidden_bias_grads) == H

                    @test arguments == originals

                end

            end

            @testset "Final hidden state independence" begin

                rng = MersenneTwister(285)

                D, H, L = 3, 5, 7

                X = randn(rng, T, D, L)

                history = tanh.(
                    randn(rng, T, H, L + 1)
                )

                delta = randn(rng, T, H, L)

                expected = SyntherisML.rnn_sequence_parameter_gradients(
                    X, history, delta
                )

                modified = copy(history)
                modified[:, end] .= T(-0.75)

                candidate = SyntherisML.rnn_sequence_parameter_gradients(
                    X, modified, delta
                )

                @test candidate == expected

            end

            @testset "Zero preactivation gradients" begin

                D, H, L = 3, 5, 7

                X = ones(T, D, L)
                history = ones(T, H, L + 1)
                delta = zeros(T, H, L)

                grads = SyntherisML.rnn_sequence_parameter_gradients(
                    X, history, delta
                )

                @test all(iszero, grads.input_weight_grads)
                @test all(iszero, grads.recurrent_weight_grads)
                @test all(iszero, grads.hidden_bias_grads)

            end

            @testset "Validation" begin

                D, H, L = 3, 5, 7

                X = ones(T, D, L)
                history = zeros(T, H, L + 1)
                delta = ones(T, H, L)

                arguments = (X, history, delta)

                @test_throws ArgumentError SyntherisML.rnn_sequence_parameter_gradients(
                    zeros(T, 0, L),
                    history,
                    delta
                )

                @test_throws ArgumentError SyntherisML.rnn_sequence_parameter_gradients(
                    X,
                    zeros(T, 0, L + 1),
                    zeros(T, 0, L)
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_parameter_gradients(
                    X,
                    zeros(T, H, L),
                    delta
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_parameter_gradients(
                    X,
                    history,
                    zeros(T, H, L + 1)
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_parameter_gradients(
                    X,
                    history,
                    zeros(T, H + 1, L)
                )

                for i in eachindex(arguments)

                    for invalid in (T(NaN), T(Inf), T(-Inf))

                        corrupted = deepcopy(arguments)
                        corrupted[i][1] = invalid

                        @test_throws ArgumentError SyntherisML.rnn_sequence_parameter_gradients(
                            corrupted...
                        )

                    end

                end

            end

        end

    end

end
