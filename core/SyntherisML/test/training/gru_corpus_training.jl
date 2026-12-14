using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "GRU corpus training and evaluation" begin

    # =============================================
    # EPOCH ACCOUNTING AND INDEPENDENT UPDATE PARITY
    # =============================================

    @testset "GRU epoch parity" begin

        for T in (Float32, Float64)

            V, D, H, L = 7, 3, 5, 4

            for threshold in (5.0, 0.001)

                parameters =
                SyntherisML.initialize_gru_language_model(
                    T, V, D, H;
                    rng=MersenneTwister(481)
                )

                reference_parameters = deepcopy(parameters)

                workspace =
                SyntherisML.GRUTrainingWorkspace(
                    T, V, D, H, L
                )

                reference_workspace =
                SyntherisML.GRUTrainingWorkspace(
                    T, V, D, H, L
                )

                corpus = UInt8.([
                    0, 1, 2, 3,
                    4, 5, 6, 0,
                    1, 2, 3
                ])

                initial_hidden = zeros(T, H)

                original_corpus = copy(corpus)
                original_hidden = copy(initial_hidden)

                count = 2

                loss_sum = 0.0
                norm_sum = 0.0
                max_gradient = 0.0
                clipped_steps = 0

                for k in 1:count

                    start_index = (k - 1) * L + 1
                    end_index = start_index + L - 1

                    tokens = @view corpus[
                        start_index:end_index
                    ]

                    targets = @view corpus[
                        (start_index+1):(end_index+1)
                    ]

                    result = SyntherisML.gru_train_step!(
                        reference_workspace,
                        reference_parameters,
                        tokens,
                        targets,
                        initial_hidden;
                            learning_rate=0.05,
                            max_norm=threshold
                    )

                    loss_sum += result.loss
                    norm_sum += result.gradient_norm

                    max_gradient = max(
                        max_gradient,
                        result.gradient_norm
                    )

                    clipped_steps += (
                    result.gradient_norm > threshold
                    )

                end

                actual = SyntherisML.gru_train_epoch!(
                    workspace,
                    parameters,
                    corpus,
                    initial_hidden;
                        learning_rate=0.05,
                        max_norm=threshold
                )

                @test actual.sequence_count == 2
                @test actual.processed_pairs == 8
                @test actual.remaining_pairs == 2

                @test actual.mean_loss ≈ loss_sum / count
                @test actual.mean_gradient_norm ≈ norm_sum / count
                @test actual.maximum_gradient_norm ≈ max_gradient
                @test actual.clipped_steps == clipped_steps

                actual_arrays =
                SyntherisML._gru_language_parameter_arrays(
                    parameters
                )

                expected_arrays =
                SyntherisML._gru_language_parameter_arrays(
                    reference_parameters
                )

                for (a, b) in zip(
                    actual_arrays,
                    expected_arrays
                )
                    @test a ≈ b
                end

                @test corpus == original_corpus
                @test initial_hidden == original_hidden

            end
        end
    end


    # =============================================
    # COMPLETE AND PARTIAL EVALUATION
    # =============================================

    @testset "GRU evaluation parity" begin

        for T in (Float32, Float64)

            V, D, H, L = 7, 3, 5, 4

            rng = MersenneTwister(482)

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=rng
            )

            original_parameters = deepcopy(parameters)

            initial_hidden = T.([
                0.1, -0.2, 0.3, -0.1, 0.2
            ])

            workspace =
            SyntherisML.GRULanguageForwardWorkspace(
                T, V, D, H, L
            )

            tolerance = T === Float32 ? 3e-5 : 1e-12

            for N in (2, 4, 5, 6, 9, 10, 17, 34)

                @testset "$T N=$N" begin

                    corpus = rand(
                        rng,
                        UInt8(0):UInt8(V-1),
                        N
                    )

                    original_corpus = copy(corpus)
                    original_hidden = copy(initial_hidden)

                    pair_count = N - 1
                    remaining = pair_count % L

                    tail_workspace = if remaining == 0

                        nothing

                    else

                        SyntherisML.GRULanguageForwardWorkspace(
                            T, V, D, H, remaining
                        )

                    end

                    expected_loss_sum = 0.0
                    expected_correct = 0

                    for start_index in 1:L:pair_count

                        active_length = min(
                            L,
                            pair_count - start_index + 1
                        )

                        end_index =
                        start_index + active_length - 1

                        tokens = @view corpus[
                            start_index:end_index
                        ]

                        targets = @view corpus[
                            (start_index+1):(end_index+1)
                        ]

                        forward =
                        SyntherisML.gru_language_forward(
                            parameters,
                            tokens,
                            initial_hidden
                        )

                        loss =
                        SyntherisML.rnn_language_loss(
                            forward.logits,
                            targets
                        )

                        expected_loss_sum +=
                        active_length * loss

                        for t in eachindex(targets)

                            prediction = argmax(
                                @view forward.logits[:, t]
                            ) - 1

                            expected_correct += (
                            prediction == targets[t]
                            )

                        end
                    end

                    expected_mean =
                    expected_loss_sum / pair_count

                    actual =
                    SyntherisML.gru_evaluate_corpus!(
                        workspace,
                        parameters,
                        corpus,
                        initial_hidden;
                        tail_workspace=tail_workspace
                    )

                    @test isapprox(
                        actual.mean_loss,
                        expected_mean;
                            atol=tolerance,
                            rtol=tolerance
                    )

                    @test isapprox(
                        actual.perplexity,
                        exp(expected_mean);
                            atol=tolerance,
                            rtol=tolerance
                    )

                    @test isapprox(
                        actual.bits_per_byte,
                        expected_mean / log(2.0);
                            atol=tolerance,
                            rtol=tolerance
                    )

                    @test actual.correct_predictions ==
                    expected_correct

                    @test actual.accuracy ==
                    expected_correct / pair_count

                    @test actual.processed_pairs == pair_count

                    @test actual.sequence_count ==
                    cld(pair_count, L)

                    @test parameters == original_parameters
                    @test corpus == original_corpus
                    @test initial_hidden == original_hidden

                end
            end
        end
    end


    # =============================================
    # KNOWN UNIFORM LOSS AND ACCURACY
    # =============================================

    @testset "Uniform GRU predictions" begin

        for T in (Float32, Float64)

            V, D, H, L = 8, 3, 5, 4

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=MersenneTwister(483)
            )

            fill!(parameters.output_weights, zero(T))
            fill!(parameters.output_bias, zero(T))

            workspace =
            SyntherisML.GRULanguageForwardWorkspace(
                T, V, D, H, L
            )

            tail_workspace =
            SyntherisML.GRULanguageForwardWorkspace(
                T, V, D, H, 1
            )

            corpus = UInt8.([6, 0, 1, 0, 2, 0])

            result =
            SyntherisML.gru_evaluate_corpus!(
                workspace,
                parameters,
                corpus,
                zeros(T, H);
                tail_workspace=tail_workspace
            )

            @test result.mean_loss ≈ log(Float64(V))
            @test result.perplexity ≈ Float64(V)
            @test result.bits_per_byte ≈ log2(Float64(V))

            @test result.correct_predictions == 3
            @test result.accuracy == 0.6

            @test result.processed_pairs == 5
            @test result.sequence_count == 2

        end
    end


    # =============================================
    # REPEATED CORPUS LEARNING
    # =============================================

    @testset "Repeated corpus learning" begin

        for T in (Float32, Float64)

            V, D, H, L = 4, 4, 8, 8

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=MersenneTwister(484)
            )

            workspace =
            SyntherisML.GRUTrainingWorkspace(
                T, V, D, H, L
            )

            initial_hidden = zeros(T, H)

            corpus = UInt8.([
                mod(i, V) for i in 0:64
            ])

            before =
            SyntherisML.gru_evaluate_corpus!(
                workspace.forward_workspace,
                parameters,
                corpus,
                initial_hidden
            )

            for epoch in 1:25

                result = SyntherisML.gru_train_epoch!(
                    workspace,
                    parameters,
                    corpus,
                    initial_hidden;
                        learning_rate=0.1,
                        max_norm=5.0
                )

                @test isfinite(result.mean_loss)
                @test isfinite(result.mean_gradient_norm)

                @test result.sequence_count == 8
                @test result.processed_pairs == 64
                @test result.remaining_pairs == 0

            end

            after =
            SyntherisML.gru_evaluate_corpus!(
                workspace.forward_workspace,
                parameters,
                corpus,
                initial_hidden
            )

            @test after.mean_loss < before.mean_loss

            println(
                "$T GRU corpus learning: ",
                before.mean_loss,
                " → ",
                after.mean_loss
            )

        end
    end


    # =============================================
    # VALIDATION BEFORE PARAMETER MUTATION
    # =============================================

    @testset "Invalid GRU corpus arguments" begin

        T = Float32

        V, D, H, L = 7, 3, 5, 4

        parameters =
        SyntherisML.initialize_gru_language_model(
            T, V, D, H;
            rng=MersenneTwister(485)
        )

        original_parameters = deepcopy(parameters)

        workspace =
        SyntherisML.GRUTrainingWorkspace(
            T, V, D, H, L
        )

        initial_hidden = zeros(T, H)

        # Invalid token in the second sequence.
        # The first sequence must not update parameters.

        invalid_corpus = UInt8.([
            0, 1, 2, 3, 4, 5, 6, 7, 0
        ])

        @test_throws ArgumentError SyntherisML.gru_train_epoch!(
            workspace,
            parameters,
            invalid_corpus,
            initial_hidden
        )

        @test parameters == original_parameters

        @test_throws ArgumentError SyntherisML.gru_train_epoch!(
            workspace,
            parameters,
            UInt8.([0, 1, 2]),
            initial_hidden
        )

        @test parameters == original_parameters

        corpus = UInt8.([0, 1, 2, 3, 4, 5])

        @test_throws ArgumentError SyntherisML.gru_evaluate_corpus!(
            workspace.forward_workspace,
            parameters,
            corpus,
            initial_hidden
        )

        wrong_tail =
        SyntherisML.GRULanguageForwardWorkspace(
            T, V, D, H, 2
        )

        @test_throws DimensionMismatch SyntherisML.gru_evaluate_corpus!(
            workspace.forward_workspace,
            parameters,
            corpus,
            initial_hidden;
                tail_workspace=wrong_tail
        )

        @test_throws ArgumentError SyntherisML.gru_evaluate_corpus!(
            workspace.forward_workspace,
            parameters,
            UInt8.([0]),
            initial_hidden
        )

        @test parameters == original_parameters

    end
end