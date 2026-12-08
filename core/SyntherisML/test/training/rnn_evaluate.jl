
using Test
using Random
using SyntherisML

@testset "Recurrent corpus evaluation" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 1e-5 : 1e-12

            V, D, H, L = 7, 3, 5, 4

            rng = MersenneTwister(344)

            parameters =
            SyntherisML.rnn_initialize_parameters(
                rng, T, V, D, H
            )

            workspace = SyntherisML.RNNTrainingWorkspace(
                T, V, D, H, L
            )

            initial_hidden = T(0.1) .* randn(rng, T, H)

            original_hidden = copy(initial_hidden)
            original_parameters = deepcopy(parameters)

            @testset "Independent reference equivalence" begin

                # Single pair, short sequences, exact
                # boundaries and incomplete tails.

                for N in (2, 4, 5, 6, 9, 10, 15, 37)

                    corpus = rand(rng, UInt8(0):UInt8(V - 1), N)

                    original_corpus = copy(corpus)

                    expected_loss_sum = 0.0
                    expected_correct = 0

                    for start_index in 1:L:(N - 1)

                        end_index = min(
                            start_index + L - 1,
                            N - 1
                        )

                        tokens = corpus[
                            start_index:end_index
                        ]

                        targets = corpus[
                            (start_index + 1):(end_index + 1)
                        ]

                        forward =
                        SyntherisML.rnn_language_forward(
                            parameters,
                            tokens,
                            initial_hidden
                        )

                        loss = SyntherisML.rnn_language_loss(
                            forward.logits,
                            targets
                        )

                        expected_loss_sum +=
                        loss * length(tokens)

                        for timestep in eachindex(targets)

                            column = @view forward.logits[
                                :, timestep
                            ]

                            prediction = argmax(column) - 1

                            expected_correct +=
                            (prediction == targets[timestep])

                        end

                    end

                    expected_mean = expected_loss_sum / (N - 1)

                    result = SyntherisML.rnn_evaluate_corpus!(
                        workspace,
                        parameters,
                        corpus,
                        initial_hidden
                    )

                    @test isapprox(
                        result.mean_loss,
                        expected_mean;
                            rtol=tolerance,
                            atol=tolerance
                    )

                    @test isapprox(
                        result.perplexity,
                        exp(expected_mean);
                            rtol=tolerance,
                            atol=tolerance
                    )

                    @test isapprox(
                        result.bits_per_byte,
                        expected_mean / log(2.0);
                            rtol=tolerance,
                            atol=tolerance
                    )

                    @test result.correct_predictions ==
                    expected_correct

                    @test result.accuracy ==
                    expected_correct / (N - 1)

                    @test result.processed_pairs == N - 1

                    @test result.sequence_count ==
                    cld(N - 1, L)

                    @test 0.0 <= result.accuracy <= 1.0

                    @test parameters == original_parameters
                    @test initial_hidden == original_hidden
                    @test corpus == original_corpus

                end

            end

            @testset "Uniform predictions and ties" begin

                tied_parameters = deepcopy(parameters)

                for parameter in values(tied_parameters)
                    fill!(parameter, zero(T))
                end

                # Targets: 0, 1, 0, 2, 0
                #
                # Every logit is zero.
                # The predicted token must always be 0.

                corpus = UInt8.([6, 0, 1, 0, 2, 0])

                result = SyntherisML.rnn_evaluate_corpus!(
                    workspace,
                    tied_parameters,
                    corpus,
                    initial_hidden
                )

                @test result.mean_loss ≈ log(Float64(V))

                @test result.perplexity ≈ Float64(V)

                @test result.bits_per_byte ≈ log2(Float64(V))

                @test result.correct_predictions == 3
                @test result.accuracy == 0.6
                @test result.processed_pairs == 5
                @test result.sequence_count == 2

            end

            @testset "Backward buffers remain untouched" begin

                backward = workspace.backward_workspace

                buffers = (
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

                for buffer in buffers
                    fill!(buffer, T(42))
                end

                corpus = UInt8.([0, 1, 2, 3, 4, 5, 6])

                SyntherisML.rnn_evaluate_corpus!(
                    workspace,
                    parameters,
                    corpus,
                    initial_hidden
                )

                for buffer in buffers
                    @test all(==(T(42)), buffer)
                end

                @test parameters == original_parameters

            end

            @testset "Deterministic evaluation" begin

                corpus = UInt8.([
                    0, 6, 2, 3, 1, 0, 4, 5, 6, 0
                ])

                first = SyntherisML.rnn_evaluate_corpus!(
                    workspace,
                    parameters,
                    corpus,
                    initial_hidden
                )

                second = SyntherisML.rnn_evaluate_corpus!(
                    workspace,
                    parameters,
                    corpus,
                    initial_hidden
                )

                @test first == second
                @test parameters == original_parameters

            end

            @testset "Invalid arguments" begin

                for corpus in (
                UInt8[],
                UInt8.([0]),
                UInt8.([0, 1, 2, 3, 4, 255])
                )

                    @test_throws ArgumentError SyntherisML.rnn_evaluate_corpus!(
                        workspace,
                        parameters,
                        corpus,
                        initial_hidden
                    )

                    @test parameters == original_parameters

                end

                corpus = UInt8.([0, 1, 2, 3, 4])

                incompatible_workspace =
                SyntherisML.RNNTrainingWorkspace(
                    T, V + 1, D, H, L
                )

                @test_throws DimensionMismatch SyntherisML.rnn_evaluate_corpus!(
                    incompatible_workspace,
                    parameters,
                    corpus,
                    initial_hidden
                )

                @test parameters == original_parameters

                aliased_hidden = @view workspace.hidden_state_history[:, 1]

                aliased_hidden .= initial_hidden

                @test_throws ArgumentError SyntherisML.rnn_evaluate_corpus!(
                    workspace,
                    parameters,
                    corpus,
                    aliased_hidden
                )

                @test parameters == original_parameters

            end

        end

    end

end
