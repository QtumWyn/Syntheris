
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Preallocated recurrent hidden gradients" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-5 : 1e-12

            @testset "Reference equivalence and reuse" begin

                rng = MersenneTwister(288)

                for L in (0, 1, 7, 128)

                    D, H = 3, 5

                    X = randn(rng, T, D, L)
                    h0 = fill(T(2), H)

                    Wx = T(0.05) .* randn(rng, T, H, D)
                    Wh = T(0.05) .* randn(rng, T, H, H)

                    bias = randn(rng, T, H)

                    history = SyntherisML.rnn_sequence_forward(
                        X, h0, Wx, Wh, bias
                    )

                    upstream = randn(rng, T, H, L + 1)

                    workspace = SyntherisML.RNNBackwardWorkspace(
                        T, D, H, L
                    )

                    arguments = (history, Wh, upstream)
                    originals = deepcopy(arguments)

                    expected = SyntherisML.rnn_sequence_hidden_gradients(
                        arguments...
                    )

                    delta_pointer = pointer(
                        workspace.delta_history
                    )

                    carry_pointer = pointer(
                        workspace.initial_hidden_grads
                    )

                    unused_buffers = (
                    workspace.input_grads,
                    workspace.input_weight_grads,
                    workspace.recurrent_weight_grads,
                    workspace.hidden_bias_grads
                    )

                    for buffer in unused_buffers
                        fill!(buffer, T(42))
                    end

                    for initial in (T(NaN), T(-42))

                        fill!(
                            workspace.delta_history,
                            initial
                        )

                        fill!(
                            workspace.initial_hidden_grads,
                            initial
                        )

                        result = SyntherisML.rnn_sequence_hidden_gradients!(
                            workspace, arguments...
                        )

                        @test result === nothing

                        @test isapprox(
                            workspace.delta_history,
                            expected.delta_history;
                                rtol=tolerance,
                                atol=tolerance
                        )

                        @test isapprox(
                            workspace.initial_hidden_grads,
                            expected.initial_hidden_grads;
                                rtol=tolerance,
                                atol=tolerance
                        )

                        @test all(
                            isfinite,
                            workspace.delta_history
                        )

                        @test all(
                            isfinite,
                            workspace.initial_hidden_grads
                        )

                        @test pointer(workspace.delta_history) ==
                        delta_pointer

                        @test pointer(workspace.initial_hidden_grads) ==
                        carry_pointer

                        @test arguments == originals

                        for buffer in unused_buffers

                            @test all(==(T(42)), buffer)

                        end

                    end

                end

            end

            @testset "Final-state supervision" begin

                history = reshape(
                    T.([0.0, 0.5, -0.5]), 1, 3
                )

                Wh = fill(T(0.5), 1, 1)

                upstream = reshape(
                    T.([0.0, 0.0, 4.0]), 1, 3
                )

                workspace = SyntherisML.RNNBackwardWorkspace(
                    T, 1, 1, 2
                )

                SyntherisML.rnn_sequence_hidden_gradients!(
                    workspace, history, Wh, upstream
                )

                @test workspace.delta_history == reshape(
                    T.([1.125, 3.0]), 1, 2
                )

                @test workspace.initial_hidden_grads == T.([
                    0.5625
                ])

            end

            @testset "Validation before mutation" begin

                D, H, L = 3, 5, 7

                workspace = SyntherisML.RNNBackwardWorkspace(
                    T, D, H, L
                )

                history = zeros(T, H, L + 1)
                Wh = ones(T, H, H)
                upstream = ones(T, H, L + 1)

                fill!(workspace.delta_history, T(42))
                fill!(workspace.initial_hidden_grads, T(42))

                arguments = (history, Wh, upstream)

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_hidden_gradients!(
                    workspace,
                    zeros(T, H, L),
                    Wh,
                    upstream
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_hidden_gradients!(
                    workspace,
                    history,
                    zeros(T, H, H + 1),
                    upstream
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_hidden_gradients!(
                    workspace,
                    history,
                    Wh,
                    zeros(T, H, L)
                )

                for i in eachindex(arguments)

                    for invalid in (T(NaN), T(Inf), T(-Inf))

                        corrupted = deepcopy(arguments)

                        corrupted[i][1] = invalid

                        @test_throws ArgumentError SyntherisML.rnn_sequence_hidden_gradients!(
                            workspace, corrupted...
                        )

                        @test all(
                            ==(T(42)),
                            workspace.delta_history
                        )

                        @test all(
                            ==(T(42)),
                            workspace.initial_hidden_grads
                        )

                    end

                end

                for invalid in (T(1.1), T(-1.1))

                    corrupted = copy(history)
                    corrupted[1, 2] = invalid

                    @test_throws ArgumentError SyntherisML.rnn_sequence_hidden_gradients!(
                        workspace, corrupted, Wh, upstream
                    )

                    @test all(
                        ==(T(42)),
                        workspace.delta_history
                    )

                    @test all(
                        ==(T(42)),
                        workspace.initial_hidden_grads
                    )

                end

                # A workspace vector can be resized,
                # despite the workspace struct being immutable.

                resize!(workspace.initial_hidden_grads, H - 1)

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_hidden_gradients!(
                    workspace, arguments...
                )

                @test all(
                    ==(T(42)),
                    workspace.delta_history
                )

                @test all(
                    ==(T(42)),
                    workspace.initial_hidden_grads
                )

            end

            @testset "External aliasing protection" begin

                D, H, L = 3, 3, 3

                workspace = SyntherisML.RNNBackwardWorkspace(
                    T, D, H, L
                )

                history = zeros(T, H, L + 1)
                upstream = ones(T, H, L + 1)

                fill!(workspace.delta_history, T(42))
                fill!(workspace.initial_hidden_grads, T(42))

                # H == L, so the delta buffer has the
                # same shape as the recurrent weight matrix.

                aliased_weights = workspace.delta_history

                @test_throws ArgumentError SyntherisML.rnn_sequence_hidden_gradients!(
                    workspace,
                    history,
                    aliased_weights,
                    upstream
                )

                @test all(
                    ==(T(42)),
                    workspace.delta_history
                )

                @test all(
                    ==(T(42)),
                    workspace.initial_hidden_grads
                )

            end

        end

    end

end
