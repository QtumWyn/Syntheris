
using Test
using Random
using SyntherisML

@testset "RNN training workspace" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            V, D, H, L = 7, 3, 5, 4

            workspace = SyntherisML.RNNTrainingWorkspace(
                T, V, D, H, L
            )

            backward = workspace.backward_workspace

            @test workspace.vocab_size == V
            @test workspace.embedding_dim == D
            @test workspace.hidden_dim == H
            @test workspace.sequence_length == L

            @test size(workspace.inputs) == (D, L)

            @test size(workspace.hidden_state_history) ==
            (H, L + 1)

            @test size(workspace.logits) == (V, L)

            @test size(workspace.logit_grads) == (V, L)

            @test size(workspace.embedding_grads) == (D, V)

            @test size(workspace.output_weight_grads) ==
            (V, H)

            @test size(workspace.output_bias_grads) == (V,)

            @test size(workspace.hidden_gradients) ==
            (H, L + 1)

            @test backward isa SyntherisML.RNNBackwardWorkspace{T}

            @test backward.input_dim == D
            @test backward.hidden_dim == H
            @test backward.sequence_length == L

            buffers = (
            workspace.inputs,
            workspace.hidden_state_history,
            workspace.logits,
            workspace.logit_grads,
            workspace.embedding_grads,
            workspace.output_weight_grads,
            workspace.output_bias_grads,
            workspace.hidden_gradients,
            backward.delta_history,
            backward.input_grads,
            backward.initial_hidden_grads,
            backward.input_weight_grads,
            backward.recurrent_weight_grads,
            backward.hidden_bias_grads
            )

            @testset "Precision and independent storage" begin

                @test all(
                    buffer -> eltype(buffer) === T,
                    buffers
                )

                @test length(buffers) == 14

                independent = true

                for i in eachindex(buffers)
                    for j in (i + 1):length(buffers)

                        independent &= !Base.mightalias(
                            buffers[i],
                            buffers[j]
                        )

                    end
                end

                @test independent

            end

            @testset "Parameter gradient accessor" begin

                gradients =
                SyntherisML.rnn_parameter_gradients(
                    workspace
                )

                @test keys(gradients) == (
                :embeddings,
                :input_weights,
                :recurrent_weights,
                :hidden_bias,
                :output_weights,
                :output_bias
                )

                @test gradients.embeddings ===
                workspace.embedding_grads

                @test gradients.input_weights ===
                backward.input_weight_grads

                @test gradients.recurrent_weights ===
                backward.recurrent_weight_grads

                @test gradients.hidden_bias ===
                backward.hidden_bias_grads

                @test gradients.output_weights ===
                workspace.output_weight_grads

                @test gradients.output_bias ===
                workspace.output_bias_grads

            end

            @testset "Complete engine compatibility" begin

                rng = MersenneTwister(336)

                parameters =
                SyntherisML.rnn_initialize_parameters(
                    rng, T, V, D, H
                )

                original_parameters = deepcopy(parameters)

                initial_hidden = zeros(T, H)

                pointers = map(pointer, buffers)

                for _ in 1:2

                    tokens = rand(rng, 0:(V - 1), L)

                    targets = rand(rng, 0:(V - 1), L)

                    for buffer in buffers
                        fill!(buffer, T(NaN))
                    end

                    SyntherisML.rnn_language_forward!(
                        workspace.inputs,
                        workspace.hidden_state_history,
                        workspace.logits,
                        parameters,
                        tokens,
                        initial_hidden
                    )

                    loss = SyntherisML.rnn_language_loss!(
                        workspace.logit_grads,
                        workspace.logits,
                        targets
                    )

                    SyntherisML.rnn_language_backward!(
                        backward,
                        workspace.embedding_grads,
                        workspace.output_weight_grads,
                        workspace.output_bias_grads,
                        workspace.hidden_gradients,
                        parameters,
                        tokens,
                        workspace.inputs,
                        workspace.hidden_state_history,
                        workspace.logit_grads
                    )

                    @test isfinite(loss)

                    @test all(
                        buffer -> all(isfinite, buffer),
                        buffers
                    )

                    @test map(pointer, buffers) == pointers

                    gradients =
                    SyntherisML.rnn_parameter_gradients(
                        workspace
                    )

                    @test keys(gradients) == keys(parameters)

                    @test map(size, values(gradients)) ==
                    map(size, values(parameters))

                    @test parameters == original_parameters

                end

            end

        end

    end

    @testset "Syntheris-0.3 memory budget" begin

        workspace = SyntherisML.RNNTrainingWorkspace(
            Float32, 256, 32, 128, 128
        )

        backward = workspace.backward_workspace

        buffers = (
        workspace.inputs,
        workspace.hidden_state_history,
        workspace.logits,
        workspace.logit_grads,
        workspace.embedding_grads,
        workspace.output_weight_grads,
        workspace.output_bias_grads,
        workspace.hidden_gradients,
        backward.delta_history,
        backward.input_grads,
        backward.initial_hidden_grads,
        backward.input_weight_grads,
        backward.recurrent_weight_grads,
        backward.hidden_bias_grads
        )

        @test sum(sizeof, buffers) == 740_352

        gradients =
        SyntherisML.rnn_parameter_gradients(workspace)

        @test sum(length, values(gradients)) == 61_824

        @test sum(sizeof, values(gradients)) == 247_296

    end

    @testset "Invalid constructor arguments" begin

        for dimensions in (
        (0, 32, 128, 128),
        (256, 0, 128, 128),
        (256, 32, 0, 128),
        (256, 32, 128, 0),
        (-1, 32, 128, 128),
        (256, -1, 128, 128),
        (256, 32, -1, 128),
        (256, 32, 128, -1)
        )

            @test_throws ArgumentError SyntherisML.RNNTrainingWorkspace(
                Float32, dimensions...
            )

        end

        @test_throws ArgumentError SyntherisML.RNNTrainingWorkspace(
            Float16, 256, 32, 128, 128
        )

    end

end
