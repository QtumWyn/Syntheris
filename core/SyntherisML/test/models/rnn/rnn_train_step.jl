
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Complete recurrent training step" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-5 : 1e-12

            V, D, H, L = 7, 3, 5, 5

            tokens = UInt8.([0, 6, 0, 2, 6])
            targets = UInt8.([6, 0, 2, 6, 1])

            initial_hidden = zeros(T, H)

            workspace = SyntherisML.RNNTrainingWorkspace(
                T, V, D, H, L
            )

            @testset "Correct SGD update" begin

                for threshold in (1e6, 0.001)

                    parameters =
                    SyntherisML.rnn_initialize_parameters(
                        MersenneTwister(337),
                        T, V, D, H
                    )

                    originals = deepcopy(parameters)

                    learning_rate = T(0.1)

                    forward =
                    SyntherisML.rnn_language_forward(
                        parameters,
                        tokens,
                        initial_hidden
                    )

                    G = Matrix{T}(undef, V, L)

                    expected_loss =
                    SyntherisML.rnn_language_loss!(
                        G, forward.logits, targets
                    )

                    backward =
                    SyntherisML.rnn_language_backward(
                        parameters,
                        tokens,
                        forward.inputs,
                        forward.hidden_state_history,
                        G
                    )

                    reference_gradients = (
                    backward.embedding_grads,
                    backward.input_weight_grads,
                    backward.recurrent_weight_grads,
                    backward.hidden_bias_grads,
                    backward.output_weight_grads,
                    backward.output_bias_grads
                    )

                    expected_norm =
                    SyntherisML.global_gradient_norm(
                        reference_gradients
                    )

                    multiplier = min(
                        1.0,
                        threshold / expected_norm
                    )

                    if threshold == 0.001
                        @test expected_norm > threshold
                    else
                        @test expected_norm <= threshold
                    end

                    pointers = map(
                        pointer, values(parameters)
                    )

                    result = SyntherisML.rnn_train_step!(
                        workspace,
                        parameters,
                        tokens,
                        targets,
                        initial_hidden;
                            learning_rate=learning_rate,
                            max_norm=threshold
                    )

                    @test isapprox(
                        result.loss,
                        expected_loss;
                            rtol=tolerance,
                            atol=tolerance
                    )

                    @test isapprox(
                        result.gradient_norm,
                        expected_norm;
                            rtol=tolerance,
                            atol=tolerance
                    )

                    actual_gradients =
                    SyntherisML.rnn_parameter_gradients(
                        workspace
                    )

                    for (original, gradient, actual) in zip(
                        values(originals),
                        reference_gradients,
                        values(parameters)
                    )

                        clipped = T.(gradient .* multiplier)

                        expected = original .-
                        learning_rate .* clipped

                        @test isapprox(
                            actual,
                            expected;
                                rtol=tolerance,
                                atol=tolerance
                        )

                        @test all(isfinite, actual)

                    end

                    @test isapprox(
                        SyntherisML.global_gradient_norm(
                            values(actual_gradients)
                        ),
                        min(expected_norm, threshold);
                            rtol=tolerance,
                            atol=tolerance
                    )

                    @test map(
                        pointer, values(parameters)
                    ) == pointers

                    @test all(iszero, initial_hidden)

                    @test tokens == UInt8.([0, 6, 0, 2, 6])
                    @test targets == UInt8.([6, 0, 2, 6, 1])

                end

            end

            @testset "Repeated learning" begin

                parameters =
                SyntherisML.rnn_initialize_parameters(
                    MersenneTwister(338),
                    T, V, D, H
                )

                originals = deepcopy(parameters)

                losses = Float64[]

                for _ in 1:25

                    result =
                    SyntherisML.rnn_train_step!(
                        workspace,
                        parameters,
                        tokens,
                        targets,
                        initial_hidden;
                        learning_rate=0.1,
                        max_norm=5.0
                    )

                    push!(losses, result.loss)

                    @test isfinite(result.loss)
                    @test isfinite(result.gradient_norm)

                end

                @test losses[end] < losses[1]

                @test parameters.embeddings !=
                originals.embeddings

                @test parameters.input_weights !=
                originals.input_weights

                @test parameters.recurrent_weights !=
                originals.recurrent_weights

                @test parameters.hidden_bias !=
                originals.hidden_bias

                @test parameters.output_weights !=
                originals.output_weights

                @test parameters.output_bias !=
                originals.output_bias

                @test all(iszero, initial_hidden)

                println(
                    "$T repeated learning: ",
                    losses[1], " → ", losses[end]
                )

            end

            @testset "Invalid inputs before parameter mutation" begin

                parameters =
                SyntherisML.rnn_initialize_parameters(
                    MersenneTwister(339),
                    T, V, D, H
                )

                originals = deepcopy(parameters)

                for invalid in (0.0, -1.0, NaN, Inf)

                    @test_throws ArgumentError SyntherisML.rnn_train_step!(
                        workspace,
                        parameters,
                        tokens,
                        targets,
                        initial_hidden;
                            learning_rate=invalid
                    )

                    @test parameters == originals

                    @test_throws ArgumentError SyntherisML.rnn_train_step!(
                        workspace,
                        parameters,
                        tokens,
                        targets,
                        initial_hidden;
                            max_norm=invalid
                    )

                    @test parameters == originals

                end

                invalid_targets = copy(targets)
                invalid_targets[end] = UInt8(V)

                @test_throws ArgumentError SyntherisML.rnn_train_step!(
                    workspace,
                    parameters,
                    tokens,
                    invalid_targets,
                    initial_hidden
                )

                @test parameters == originals

                @test_throws DimensionMismatch SyntherisML.rnn_train_step!(
                    workspace,
                    parameters,
                    tokens,
                    targets[1:end-1],
                    initial_hidden
                )

                @test parameters == originals

                @test_throws ArgumentError SyntherisML.rnn_train_step!(
                    workspace,
                    parameters,
                    tokens,
                    targets,
                    parameters.hidden_bias
                )

                @test parameters == originals

            end

        end

    end

    @testset "SGD arithmetic overflow protection" begin

        parameter = [floatmax(Float64)]
        gradient = [-floatmax(Float64)]

        original = copy(parameter)

        @test_throws ArgumentError SyntherisML._rnn_sgd_require_finite(
            (parameter,),
            (gradient,),
            1.0
        )

        @test parameter == original

    end

end
