
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Preallocated recurrent parameter gradients" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-5 : 1e-12

            @testset "Reference equivalence and reuse" begin

                rng = MersenneTwister(288)

                for L in (0, 1, 7, 128)

                    D, H = 3, 5

                    X = randn(rng, T, D, L)

                    history = tanh.(
                        randn(rng, T, H, L + 1)
                    )

                    history[:, 1] .= T(2)

                    delta = randn(rng, T, H, L)

                    workspace = SyntherisML.RNNBackwardWorkspace(
                        T, D, H, L
                    )

                    copyto!(
                        workspace.delta_history,
                        delta
                    )

                    expected = SyntherisML.rnn_sequence_parameter_gradients(
                        X, history, delta
                    )

                    arguments = (X, history, delta)
                    originals = deepcopy(arguments)

                    names = (
                    :input_weight_grads,
                    :recurrent_weight_grads,
                    :hidden_bias_grads
                    )

                    destinations = (
                    workspace.input_weight_grads,
                    workspace.recurrent_weight_grads,
                    workspace.hidden_bias_grads
                    )

                    pointers = map(pointer, destinations)

                    fill!(workspace.input_grads, T(42))
                    fill!(workspace.initial_hidden_grads, T(42))

                    for initial in (T(NaN), T(-42))

                        for destination in destinations
                            fill!(destination, initial)
                        end

                        result = SyntherisML.rnn_sequence_parameter_gradients!(
                            workspace, X, history
                        )

                        @test result === nothing

                        for name in names

                            actual = getproperty(
                                workspace, name
                            )

                            reference = getproperty(
                                expected, name
                            )

                            @test isapprox(
                                actual,
                                reference;
                                    rtol=tolerance,
                                    atol=tolerance
                            )

                            @test all(isfinite, actual)

                        end

                        @test map(pointer, destinations) ==
                        pointers

                        @test arguments == originals

                        @test workspace.delta_history == delta

                        @test all(
                            ==(T(42)),
                            workspace.input_grads
                        )

                        @test all(
                            ==(T(42)),
                            workspace.initial_hidden_grads
                        )

                        if L == 0

                            for destination in destinations
                                @test all(iszero, destination)
                            end

                        end

                    end

                end

            end

            @testset "Known bias reduction" begin

                D, H, L = 2, 3, 4

                workspace = SyntherisML.RNNBackwardWorkspace(
                    T, D, H, L
                )

                workspace.delta_history .= T.([
                    1   2   3   4;
                    -2   4   1  -1;
                    3  -1   2   5
                ])

                X = zeros(T, D, L)
                history = zeros(T, H, L + 1)

                fill!(workspace.hidden_bias_grads, T(NaN))

                SyntherisML.rnn_sequence_parameter_gradients!(
                    workspace, X, history
                )

                @test workspace.hidden_bias_grads ==
                T.([10, 2, 9])

                @test all(
                    iszero,
                    workspace.input_weight_grads
                )

                @test all(
                    iszero,
                    workspace.recurrent_weight_grads
                )

            end

            @testset "Validation before mutation" begin

                D, H, L = 3, 5, 7

                workspace = SyntherisML.RNNBackwardWorkspace(
                    T, D, H, L
                )

                X = ones(T, D, L)
                history = zeros(T, H, L + 1)

                fill!(workspace.delta_history, one(T))

                destinations = (
                workspace.input_weight_grads,
                workspace.recurrent_weight_grads,
                workspace.hidden_bias_grads
                )

                for destination in destinations
                    fill!(destination, T(42))
                end

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_parameter_gradients!(
                    workspace,
                    zeros(T, D + 1, L),
                    history
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_parameter_gradients!(
                    workspace,
                    X,
                    zeros(T, H, L)
                )

                for destination in destinations
                    @test all(==(T(42)), destination)
                end

                arguments = (
                X,
                history,
                workspace.delta_history
                )

                for argument in arguments

                    original = argument[1]

                    for invalid in (T(NaN), T(Inf), T(-Inf))

                        argument[1] = invalid

                        @test_throws ArgumentError SyntherisML.rnn_sequence_parameter_gradients!(
                            workspace, X, history
                        )

                        for destination in destinations

                            @test all(
                                ==(T(42)),
                                destination
                            )

                        end

                    end

                    argument[1] = original

                end

                resize!(workspace.hidden_bias_grads, H - 1)

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_parameter_gradients!(
                    workspace, X, history
                )

                for destination in destinations
                    @test all(==(T(42)), destination)
                end

            end

            @testset "External aliasing protection" begin

                D, H, L = 3, 3, 3

                workspace = SyntherisML.RNNBackwardWorkspace(
                    T, D, H, L
                )

                fill!(workspace.delta_history, one(T))
                fill!(workspace.input_weight_grads, T(42))
                fill!(workspace.recurrent_weight_grads, T(42))
                fill!(workspace.hidden_bias_grads, T(42))

                history = zeros(T, H, L + 1)

                aliased_inputs = workspace.input_weight_grads

                @test_throws ArgumentError SyntherisML.rnn_sequence_parameter_gradients!(
                    workspace,
                    aliased_inputs,
                    history
                )

                @test all(
                    ==(T(42)),
                    workspace.input_weight_grads
                )

                @test all(
                    ==(T(42)),
                    workspace.recurrent_weight_grads
                )

                @test all(
                    ==(T(42)),
                    workspace.hidden_bias_grads
                )

            end

            @testset "Internal aliasing protection" begin

                D, H, L = 3, 3, 3

                shared_weights = fill(T(42), H, H)

                workspace = SyntherisML.RNNBackwardWorkspace{T}(
                    D,
                    H,
                    L,
                    ones(T, H, L),
                    zeros(T, D, L),
                    zeros(T, H),
                    shared_weights,
                    shared_weights,
                    fill(T(42), H)
                )

                X = ones(T, D, L)
                history = zeros(T, H, L + 1)

                @test_throws ArgumentError SyntherisML.rnn_sequence_parameter_gradients!(
                    workspace, X, history
                )

                @test all(==(T(42)), shared_weights)

                @test all(
                    ==(T(42)),
                    workspace.hidden_bias_grads
                )

            end

        end

    end

end
