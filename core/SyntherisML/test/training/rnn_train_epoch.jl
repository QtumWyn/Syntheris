
using Test
using Random
using Statistics
using LinearAlgebra
using SyntherisML

@testset "Recurrent corpus training epoch" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            V, D, H, L = 7, 3, 5, 4

            corpus = UInt8.([
                0, 6, 0, 2, 6, 1, 4,
                3, 5, 0, 6, 2, 4, 5, 6
            ])

            original_corpus = copy(corpus)

            initial_hidden = zeros(T, H)

            workspace = SyntherisML.RNNTrainingWorkspace(
                T, V, D, H, L
            )

            @testset "Epoch equivalence" begin

                for threshold in (1e6, 0.001)

                    initial =
                    SyntherisML.rnn_initialize_parameters(
                        MersenneTwister(340),
                        T, V, D, H
                    )

                    reference = deepcopy(initial)
                    optimized = deepcopy(initial)

                    reference_workspace =
                    SyntherisML.RNNTrainingWorkspace(
                        T, V, D, H, L
                    )

                    expected_losses = Float64[]
                    expected_norms = Float64[]

                    # Independent reference traversal.

                    for start_index in (1, 5, 9)

                        end_index = start_index + L - 1

                        tokens = @view corpus[
                            start_index:end_index
                        ]

                        targets = @view corpus[
                            (start_index + 1):(end_index + 1)
                        ]

                        result =
                        SyntherisML.rnn_train_step!(
                            reference_workspace,
                            reference,
                            tokens,
                            targets,
                            initial_hidden;
                            learning_rate=0.1,
                            max_norm=threshold
                        )

                        push!(
                            expected_losses,
                            result.loss
                        )

                        push!(
                            expected_norms,
                            result.gradient_norm
                        )

                    end

                    pointers = map(
                        pointer,
                        values(optimized)
                    )

                    result = SyntherisML.rnn_train_epoch!(
                        workspace,
                        optimized,
                        corpus,
                        initial_hidden;
                            learning_rate=0.1,
                            max_norm=threshold
                    )

                    @test result.mean_loss ≈
                    mean(expected_losses)

                    @test result.mean_gradient_norm ≈
                    mean(expected_norms)

                    @test result.maximum_gradient_norm ≈
                    maximum(expected_norms)

                    @test result.clipped_steps == count(
                        norm -> norm > threshold,
                        expected_norms
                    )

                    @test result.clipped_steps ==
                    (threshold == 0.001 ? 3 : 0)

                    @test result.sequence_count == 3
                    @test result.processed_pairs == 12
                    @test result.remaining_pairs == 2

                    for (a, b) in zip(
                        values(reference),
                        values(optimized)
                    )

                        @test a ≈ b
                        @test all(isfinite, b)

                    end

                    @test map(
                        pointer,
                        values(optimized)
                    ) == pointers

                    @test corpus == original_corpus
                    @test all(iszero, initial_hidden)

                end

            end

            @testset "Repeated corpus learning" begin

                parameters =
                SyntherisML.rnn_initialize_parameters(
                    MersenneTwister(341),
                    T, V, D, H
                )

                losses = Vector{Float64}(undef, 20)

                for epoch in eachindex(losses)

                    result =
                    SyntherisML.rnn_train_epoch!(
                        workspace,
                        parameters,
                        corpus,
                        initial_hidden;
                        learning_rate=0.1,
                        max_norm=5.0
                    )

                    losses[epoch] = result.mean_loss

                    @test isfinite(result.mean_loss)

                    @test isfinite(
                        result.mean_gradient_norm
                    )

                    @test isfinite(
                        result.maximum_gradient_norm
                    )

                    @test 0 <= result.clipped_steps <= 3

                end

                @test losses[end] < losses[1]

                println(
                    "$T epoch learning: ",
                    losses[1], " → ", losses[end]
                )

            end

            @testset "Unused tail" begin

                initial =
                SyntherisML.rnn_initialize_parameters(
                    MersenneTwister(342),
                    T, V, D, H
                )

                reference = deepcopy(initial)
                optimized = deepcopy(initial)

                modified_corpus = copy(corpus)

                # These bytes are outside the training pairs.

                modified_corpus[14] = UInt8(255)
                modified_corpus[15] = UInt8(255)

                expected = SyntherisML.rnn_train_epoch!(
                    workspace,
                    reference,
                    corpus,
                    initial_hidden
                )

                actual = SyntherisML.rnn_train_epoch!(
                    workspace,
                    optimized,
                    modified_corpus,
                    initial_hidden
                )

                @test actual == expected
                @test optimized == reference
                @test actual.remaining_pairs == 2

            end

            @testset "Invalid arguments before mutation" begin

                parameters =
                SyntherisML.rnn_initialize_parameters(
                    MersenneTwister(343),
                    T, V, D, H
                )

                original = deepcopy(parameters)

                for invalid in (0.0, -1.0, Inf, NaN)

                    @test_throws ArgumentError SyntherisML.rnn_train_epoch!(
                        workspace,
                        parameters,
                        corpus,
                        initial_hidden;
                            learning_rate=invalid
                    )

                    @test parameters == original

                    @test_throws ArgumentError SyntherisML.rnn_train_epoch!(
                        workspace,
                        parameters,
                        corpus,
                        initial_hidden;
                            max_norm=invalid
                    )

                    @test parameters == original

                end

                # Invalid token in the final training sequence.
                # No earlier sequences should update parameters.

                invalid_corpus = copy(corpus)

                invalid_corpus[13] = UInt8(V)

                @test_throws ArgumentError SyntherisML.rnn_train_epoch!(
                    workspace,
                    parameters,
                    invalid_corpus,
                    initial_hidden
                )

                @test parameters == original

                for short_corpus in (
                UInt8[],
                UInt8.([0]),
                UInt8.([0, 1, 2, 3])
                )

                    @test_throws ArgumentError SyntherisML.rnn_train_epoch!(
                        workspace,
                        parameters,
                        short_corpus,
                        initial_hidden
                    )

                    @test parameters == original

                end

                @test_throws ArgumentError SyntherisML.rnn_train_epoch!(
                    workspace,
                    parameters,
                    corpus,
                    parameters.hidden_bias
                )

                @test parameters == original

            end

        end

    end

end
