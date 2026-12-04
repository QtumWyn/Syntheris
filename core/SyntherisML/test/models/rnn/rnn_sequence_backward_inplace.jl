
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Preallocated recurrent sequence backward propagation" begin

    names = (
    :delta_history,
    :input_grads,
    :initial_hidden_grads,
    :input_weight_grads,
    :recurrent_weight_grads,
    :hidden_bias_grads
    )

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-5 : 1e-12

            @testset "Complete reference equivalence and reuse" begin

                rng = MersenneTwister(288)

                for (D, H, L) in (
                (3, 5, 0),
                (3, 5, 1),
                (3, 5, 7),
                (3, 5, 128),
                (32, 128, 128)
                )

                    @testset "D=$D H=$H L=$L" begin

                        X = randn(rng, T, D, L)
                        h0 = randn(rng, T, H)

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

                        arguments = (
                        X, history, Wx, Wh, upstream
                        )

                        originals = deepcopy(arguments)

                        expected = SyntherisML.rnn_sequence_backward(
                            arguments...
                        )

                        buffers = map(
                            name -> getproperty(workspace, name),
                            names
                        )

                        pointers = map(pointer, buffers)

                        for initial in (T(NaN), T(-42))

                            for buffer in buffers
                                fill!(buffer, initial)
                            end

                            result = SyntherisML.rnn_sequence_backward!(
                                workspace, arguments...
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

                                @test size(actual) ==
                                size(reference)

                                @test eltype(actual) === T

                                @test all(isfinite, actual)

                            end

                            @test map(pointer, buffers) ==
                            pointers

                            @test arguments == originals

                        end

                    end

                end

            end

            @testset "Validation before mutation" begin

                D, H, L = 3, 5, 7

                workspace = SyntherisML.RNNBackwardWorkspace(
                    T, D, H, L
                )

                X = ones(T, D, L)
                history = zeros(T, H, L + 1)

                Wx = ones(T, H, D)
                Wh = ones(T, H, H)

                upstream = ones(T, H, L + 1)

                arguments = (
                X, history, Wx, Wh, upstream
                )

                buffers = map(
                    name -> getproperty(workspace, name),
                    names
                )

                for buffer in buffers
                    fill!(buffer, T(42))
                end

                invalid_shapes = (
                (
                zeros(T, D + 1, L),
                history, Wx, Wh, upstream
                ),
                (
                X, zeros(T, H, L),
                Wx, Wh, upstream
                ),
                (
                X, history, zeros(T, H, D + 1),
                Wh, upstream
                ),
                (
                X, history, Wx,
                zeros(T, H, H + 1), upstream
                ),
                (
                X, history, Wx, Wh,
                zeros(T, H, L)
                )
                )

                for invalid in invalid_shapes

                    @test_throws DimensionMismatch SyntherisML.rnn_sequence_backward!(
                        workspace, invalid...
                    )

                    for buffer in buffers
                        @test all(==(T(42)), buffer)
                    end

                end

                for i in eachindex(arguments)

                    for invalid in (T(NaN), T(Inf), T(-Inf))

                        corrupted = deepcopy(arguments)

                        corrupted[i][1] = invalid

                        @test_throws ArgumentError SyntherisML.rnn_sequence_backward!(
                            workspace, corrupted...
                        )

                        for buffer in buffers
                            @test all(==(T(42)), buffer)
                        end

                    end

                end

                invalid_history = copy(history)
                invalid_history[1, 2] = T(1.1)

                @test_throws ArgumentError SyntherisML.rnn_sequence_backward!(
                    workspace,
                    X, invalid_history, Wx, Wh, upstream
                )

                for buffer in buffers
                    @test all(==(T(42)), buffer)
                end

                resize!(workspace.hidden_bias_grads, H - 1)

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_backward!(
                    workspace, arguments...
                )

                for buffer in buffers
                    @test all(==(T(42)), buffer)
                end

            end

            @testset "External aliasing protection" begin

                D, H, L = 3, 3, 3

                workspace = SyntherisML.RNNBackwardWorkspace(
                    T, D, H, L
                )

                buffers = map(
                    name -> getproperty(workspace, name),
                    names
                )

                for buffer in buffers
                    fill!(buffer, T(42))
                end

                history = zeros(T, H, L + 1)

                Wx = ones(T, H, D)
                Wh = ones(T, H, H)

                upstream = ones(T, H, L + 1)

                # The input matrix must not alias
                # any workspace destination.

                aliased_inputs = workspace.input_grads

                @test_throws ArgumentError SyntherisML.rnn_sequence_backward!(
                    workspace,
                    aliased_inputs,
                    history,
                    Wx,
                    Wh,
                    upstream
                )

                for buffer in buffers
                    @test all(==(T(42)), buffer)
                end

            end

            @testset "Cross-kernel buffer aliasing protection" begin

                D, H, L = 3, 3, 3

                shared = fill(T(42), H, L)

                # Deliberately malformed workspace:
                # delta_history and input_grads
                # share the same storage.

                workspace = SyntherisML.RNNBackwardWorkspace{T}(
                    D,
                    H,
                    L,
                    shared,
                    shared,
                    fill(T(42), H),
                    fill(T(42), H, D),
                    fill(T(42), H, H),
                    fill(T(42), H)
                )

                X = ones(T, D, L)
                history = zeros(T, H, L + 1)

                Wx = ones(T, H, D)
                Wh = ones(T, H, H)

                upstream = ones(T, H, L + 1)

                @test_throws ArgumentError SyntherisML.rnn_sequence_backward!(
                    workspace,
                    X,
                    history,
                    Wx,
                    Wh,
                    upstream
                )

                for name in names

                    @test all(
                        ==(T(42)),
                        getproperty(workspace, name)
                    )

                end

            end

        end

    end

end
