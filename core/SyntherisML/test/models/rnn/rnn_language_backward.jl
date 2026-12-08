
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Complete recurrent language backward" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-5 : 1e-12

            rng = MersenneTwister(333)

            V, D, H = 256, 3, 5

            parameters =
            SyntherisML.rnn_initialize_parameters(
                rng, T, V, D, H
            )

            originals = deepcopy(parameters)

            initial_hidden = zeros(T, H)

            for L in (0, 1, 5)

                workspace = SyntherisML.RNNBackwardWorkspace(
                    T, D, H, L
                )

                dE = Matrix{T}(undef, D, V)
                dWy = Matrix{T}(undef, V, H)
                dby = Vector{T}(undef, V)
                dH = Matrix{T}(undef, H, L + 1)

                buffers = (
                dE,
                dWy,
                dby,
                dH,
                workspace.delta_history,
                workspace.input_grads,
                workspace.initial_hidden_grads,
                workspace.input_weight_grads,
                workspace.recurrent_weight_grads,
                workspace.hidden_bias_grads
                )

                pointers = map(pointer, buffers)

                @testset "Sequence length $L" begin

                    for _ in 1:2

                        tokens = UInt8.(
                            [0, 255, 0, 1, 255][1:L]
                        )

                        forward =
                        SyntherisML.rnn_language_forward(
                            parameters,
                            tokens,
                            initial_hidden
                        )

                        G = Matrix{T}(undef, V, L)

                        if L > 0

                            targets = rand(rng, UInt8, L)

                            SyntherisML.rnn_language_loss!(
                                G,
                                forward.logits,
                                targets
                            )

                        end

                        original_tokens = copy(tokens)
                        original_inputs = copy(forward.inputs)
                        original_history = copy(
                            forward.hidden_state_history
                        )
                        original_G = copy(G)

                        # Reference backward pass.

                        expected =
                        SyntherisML.rnn_language_backward(
                            parameters,
                            tokens,
                            forward.inputs,
                            forward.hidden_state_history,
                            G
                        )

                        # Ensure every destination gets overwritten.

                        for buffer in buffers
                            fill!(buffer, T(NaN))
                        end

                        @test SyntherisML.rnn_language_backward!(
                            workspace,
                            dE,
                            dWy,
                            dby,
                            dH,
                            parameters,
                            tokens,
                            forward.inputs,
                            forward.hidden_state_history,
                            G
                        ) === nothing

                        actual = (;
                        embedding_grads=dE,
                        input_weight_grads=
                        workspace.input_weight_grads,
                        recurrent_weight_grads=
                        workspace.recurrent_weight_grads,
                        hidden_bias_grads=
                        workspace.hidden_bias_grads,
                        output_weight_grads=dWy,
                        output_bias_grads=dby,
                        initial_hidden_grads=
                        workspace.initial_hidden_grads
                        )

                        @test keys(actual) == keys(expected)

                        for name in keys(expected)

                            reference = getproperty(expected, name)
                            result = getproperty(actual, name)

                            @test isapprox(
                                result,
                                reference;
                                    rtol=tolerance,
                                    atol=tolerance
                            )

                            @test all(isfinite, result)

                            if L == 0
                                @test all(iszero, result)
                            end

                        end

                        @test all(isfinite, dH)
                        @test all(isfinite, workspace.delta_history)
                        @test all(isfinite, workspace.input_grads)

                        @test all(iszero, @view(dH[:, 1]))

                        @test map(pointer, buffers) == pointers

                        @test parameters == originals
                        @test tokens == original_tokens
                        @test forward.inputs == original_inputs

                        @test forward.hidden_state_history ==
                        original_history

                        @test G == original_G

                    end

                end

            end

        end

    end

end
