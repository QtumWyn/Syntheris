
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Complete recurrent sequence backward propagation" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-5 : 1e-12

            @testset "Known sequence gradients" begin

                X = T.([
                    1.0  -2.0;
                    3.0   0.5
                ])

                history = reshape(
                    T.([0.25, 0.5, -0.5]), 1, 3
                )

                Wx = reshape(
                    T.([0.5, -0.25]), 1, 2
                )

                Wh = fill(T(0.5), 1, 1)

                upstream = reshape(
                    T.([3.0, 2.0, 4.0]), 1, 3
                )

                grads = SyntherisML.rnn_sequence_backward(
                    X, history, Wx, Wh, upstream
                )

                @test grads.delta_history == reshape(
                    T.([2.625, 3.0]), 1, 2
                )

                @test grads.input_grads == T.([
                    1.3125    1.5;
                    -0.65625  -0.75
                ])

                @test grads.input_weight_grads == reshape(
                    T.([-3.375, 9.375]), 1, 2
                )

                @test grads.recurrent_weight_grads ==
                fill(T(2.15625), 1, 1)

                @test grads.hidden_bias_grads == T.([
                    5.625
                ])

                @test grads.initial_hidden_grads == T.([
                    4.3125
                ])

            end

            @testset "Independent cell-by-cell equivalence" begin

                rng = MersenneTwister(286)

                for L in (0, 1, 7, 128)

                    D, H = 3, 5

                    X = randn(rng, T, D, L)
                    h0 = randn(rng, T, H)

                    Wx = T(0.05) .* randn(rng, T, H, D)
                    Wh = T(0.05) .* randn(rng, T, H, H)

                    bias = randn(rng, T, H)

                    history = SyntherisML.rnn_sequence_forward(
                        X, h0, Wx, Wh, bias
                    )

                    upstream = randn(rng, T, H, L + 1)

                    arguments = (
                    X, history, Wx, Wh, upstream
                    )

                    originals = deepcopy(arguments)

                    expected_inputs = zeros(T, D, L)
                    expected_Wx = zeros(T, H, D)
                    expected_Wh = zeros(T, H, H)
                    expected_bias = zeros(T, H)
                    expected_delta = zeros(T, H, L)

                    grad_carry = zeros(T, H)

                    # Independent reference using the
                    # existing single-cell backward pass.

                    for t in L:-1:1

                        total = upstream[:, t + 1] + grad_carry

                        cell = SyntherisML.rnn_cell_backward(
                            X[:, t],
                            history[:, t],
                            history[:, t + 1],
                            Wx,
                            Wh,
                            total
                        )

                        expected_inputs[:, t] = cell.input_grads

                        expected_Wx .+= cell.input_weight_grads
                        expected_Wh .+= cell.recurrent_weight_grads
                        expected_bias .+= cell.hidden_bias_grads

                        expected_delta[:, t] = cell.hidden_bias_grads

                        grad_carry = cell.previous_hidden_grads

                    end

                    expected_initial = upstream[:, 1] + grad_carry

                    grads = SyntherisML.rnn_sequence_backward(
                        arguments...
                    )

                    expected = (
                    input_grads=expected_inputs,
                    initial_hidden_grads=expected_initial,
                    input_weight_grads=expected_Wx,
                    recurrent_weight_grads=expected_Wh,
                    hidden_bias_grads=expected_bias,
                    delta_history=expected_delta
                    )

                    for name in keys(expected)

                        actual_value = getproperty(grads, name)
                        expected_value = getproperty(expected, name)

                        @test isapprox(
                            actual_value,
                            expected_value;
                                rtol=tolerance,
                                atol=tolerance
                        )

                        @test size(actual_value) ==
                        size(expected_value)

                        @test eltype(actual_value) === T

                        @test all(isfinite, actual_value)

                    end

                    @test arguments == originals

                end

            end

            @testset "Validation" begin

                D, H, L = 3, 5, 7

                X = ones(T, D, L)
                history = zeros(T, H, L + 1)

                Wx = ones(T, H, D)
                Wh = ones(T, H, H)

                upstream = ones(T, H, L + 1)

                arguments = (
                X, history, Wx, Wh, upstream
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_backward(
                    X, history, zeros(T, H, D + 1),
                    Wh, upstream
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_backward(
                    X, history, Wx,
                    zeros(T, H, H + 1), upstream
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_backward(
                    X, history[:, 1:L], Wx, Wh, upstream
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_backward(
                    X, history, Wx, Wh, zeros(T, H, L)
                )

                for i in eachindex(arguments)

                    for invalid in (T(NaN), T(Inf), T(-Inf))

                        corrupted = deepcopy(arguments)
                        corrupted[i][1] = invalid

                        @test_throws ArgumentError SyntherisML.rnn_sequence_backward(
                            corrupted...
                        )

                    end

                end

            end

        end

    end

end
