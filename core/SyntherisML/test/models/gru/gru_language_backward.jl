using Test
using Random
using LinearAlgebra
using SyntherisML

function gru_language_gradient_arrays(parameters)
    return (
    parameters.embeddings,
    values(parameters.gru)...,
    parameters.output_weights,
    parameters.output_bias
    )
end

function gru_language_finite_difference!(
objective,
source,
index;
step=1e-6
)
    original = source[index]

    try
        source[index] = original + step
        positive = objective()

        source[index] = original - step
        negative = objective()

        return (positive - negative) / (2 * step)

    finally
        source[index] = original
    end
end


@testset "Complete GRU language differentiation" begin

    # =============================================
    # INDEPENDENT FINITE DIFFERENCES
    # =============================================

    @testset "Complete language finite differences" begin

        T = Float64
        V, D, H, L = 5, 2, 3, 4

        rng = MersenneTwister(461)

        parameters =
        SyntherisML.initialize_gru_language_model(
            T, V, D, H;
            rng=rng
        )

        # Repeated tokens intentionally exercise
        # embedding gradient accumulation.

        tokens = Int32.([0, 2, 0, 4])
        targets = Int32.([2, 0, 4, 1])

        initial_hidden = T.([0.1, -0.2, 0.3])

        result = SyntherisML.gru_language_forward(
            parameters,
            tokens,
            initial_hidden
        )

        reference = SyntherisML.gru_language_backward(
            parameters,
            tokens,
            targets,
            result.inputs,
            result.forward,
            result.logits
        )

        workspace =
        SyntherisML.GRULanguageBackwardWorkspace(
            T, V, D, H, L
        )

        optimized_loss =
        SyntherisML.gru_language_backward!(
            workspace,
            parameters,
            tokens,
            targets,
            result.inputs,
            result.forward,
            result.logits
        )

        optimized =
        SyntherisML.gru_language_parameter_grads(
            workspace
        )

        objective = () -> begin

            current = SyntherisML.gru_language_forward(
                parameters,
                tokens,
                initial_hidden
            )

            return SyntherisML.rnn_language_loss(
                current.logits,
                targets
            )
        end

        sources = (
        gru_language_gradient_arrays(parameters)...,
        initial_hidden
        )

        reference_gradients = (
        gru_language_gradient_arrays(
            reference.parameter_grads
        )...,
        reference.initial_hidden_grads
        )

        optimized_gradients = (
        gru_language_gradient_arrays(optimized)...,
        workspace.sequence_workspace.initial_hidden_grads
        )

        derivative_count = 0
        maximum_error = 0.0

        for (source, expected, actual) in zip(
            sources,
            reference_gradients,
            optimized_gradients
        )

            @test size(source) == size(expected)
            @test size(source) == size(actual)

            for i in eachindex(source)

                numerical =
                gru_language_finite_difference!(
                    objective, source, i
                )

                maximum_error = max(
                    maximum_error,
                    abs(expected[i] - numerical),
                    abs(actual[i] - numerical)
                )

                @test isapprox(
                    expected[i], numerical;
                        atol=2e-8, rtol=2e-6
                )

                @test isapprox(
                    actual[i], numerical;
                        atol=2e-8, rtol=2e-6
                )

                derivative_count += 1
            end
        end

        @test derivative_count == 87

        @test isapprox(
            reference.loss,
            objective();
                atol=1e-12, rtol=1e-12
        )

        @test isapprox(
            optimized_loss,
            objective();
                atol=1e-12, rtol=1e-12
        )

        # Tokens 1 and 3 were not present as inputs.
        # Their embedding gradients must be zero.

        @test all(iszero, optimized.embeddings[:, 2])
        @test all(iszero, optimized.embeddings[:, 4])

        println(
            "Complete GRU language derivatives checked: ",
            derivative_count
        )

        println(
            "Maximum complete-model numerical error: ",
            maximum_error
        )
    end


    # =============================================
    # REFERENCE PARITY AND WORKSPACE REUSE
    # =============================================

    @testset "Preallocated differentiation parity" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(462)

            tolerance = T === Float32 ? 3e-5 : 1e-12

            for (V, D, H, L) in (
            (1, 1, 1, 1),
            (7, 3, 5, 1),
            (7, 3, 5, 4),
            (17, 8, 16, 32),
            (256, 32, 128, 128)
            )

                @testset "$T V=$V D=$D H=$H L=$L" begin

                    parameters =
                    SyntherisML.initialize_gru_language_model(
                        T, V, D, H;
                        rng=rng
                    )

                    forward_workspace =
                    SyntherisML.GRULanguageForwardWorkspace(
                        T, V, D, H, L
                    )

                    backward_workspace =
                    SyntherisML.GRULanguageBackwardWorkspace(
                        T, V, D, H, L
                    )

                    buffers =
                    SyntherisML._gru_language_backward_buffers(
                        backward_workspace
                    )

                    pointers = map(pointer, buffers)

                    @test length(buffers) == 22

                    @test SyntherisML.workspace_buffer_bytes(
                        backward_workspace
                    ) == sum(sizeof, buffers)

                    expected_bytes = (
                    V * L +
                    H * (L + 1) +
                    D * V +
                    V * H +
                    V
                    ) * sizeof(T)

                    expected_bytes +=
                    SyntherisML.workspace_buffer_bytes(
                        backward_workspace.sequence_workspace
                    )

                    @test SyntherisML.workspace_buffer_bytes(
                        backward_workspace
                    ) == expected_bytes

                    for i in eachindex(buffers)
                        for j in (i+1):length(buffers)

                            @test !Base.mightalias(
                                buffers[i],
                                buffers[j]
                            )

                        end
                    end

                    for repetition in 1:3

                        tokens = rand(
                            rng,
                            Int32(0):Int32(V-1),
                            L
                        )

                        targets = rand(
                            rng,
                            Int32(0):Int32(V-1),
                            L
                        )

                        initial_hidden =
                        tanh.(randn(rng, T, H))

                        SyntherisML.gru_language_forward!(
                            forward_workspace,
                            parameters,
                            tokens,
                            initial_hidden
                        )

                        histories =
                        SyntherisML.gru_language_forward_histories(
                            forward_workspace
                        )

                        args = (
                        parameters,
                        tokens,
                        targets,
                        forward_workspace.inputs,
                        histories,
                        forward_workspace.logits
                        )

                        original_args = deepcopy(args)

                        reference =
                        SyntherisML.gru_language_backward(
                            args...
                        )

                        # Poison all destinations before reuse.

                        for buffer in buffers
                            fill!(buffer, T(NaN))
                        end

                        optimized_loss =
                        SyntherisML.gru_language_backward!(
                            backward_workspace,
                            args...
                        )

                        optimized =
                        SyntherisML.gru_language_parameter_grads(
                            backward_workspace
                        )

                        @test keys(optimized) ==
                        keys(parameters)

                        @test keys(optimized.gru) ==
                        keys(parameters.gru)

                        @test isapprox(
                            optimized_loss,
                            reference.loss;
                                atol=tolerance,
                                rtol=tolerance
                        )

                        @test isapprox(
                            optimized_loss,
                            SyntherisML.rnn_language_loss(
                                forward_workspace.logits,
                                targets
                            );
                                atol=tolerance,
                                rtol=tolerance
                        )

                        for (actual, expected) in zip(
                            gru_language_gradient_arrays(
                                optimized
                            ),
                            gru_language_gradient_arrays(
                                reference.parameter_grads
                            )
                        )

                            @test size(actual) ==
                            size(expected)

                            @test isapprox(
                                actual,
                                expected;
                                    atol=tolerance,
                                    rtol=tolerance
                            )

                        end

                        @test isapprox(
                            backward_workspace.sequence_workspace.initial_hidden_grads,
                            reference.initial_hidden_grads;
                                atol=tolerance,
                                rtol=tolerance
                        )

                        @test all(
                            iszero,
                            @view backward_workspace.hidden_gradients[:, 1]
                        )

                        @test all(
                            buffer -> all(isfinite, buffer),
                            buffers
                        )

                        @test map(pointer, buffers) == pointers
                        @test args == original_args

                        # Borrowed gradients must retain identity.

                        @test optimized.embeddings ===
                        backward_workspace.embedding_grads

                        @test optimized.output_weights ===
                        backward_workspace.output_weight_grads

                        @test optimized.output_bias ===
                        backward_workspace.output_bias_grads

                        for (actual, stored) in zip(
                            values(optimized.gru),
                            values(
                                backward_workspace.sequence_workspace.parameter_grads
                            )
                        )
                            @test actual === stored
                        end

                        # With a one-token vocabulary,
                        # cross-entropy gradients are zero.

                        if V == 1

                            @test iszero(optimized_loss)

                            for gradient in
                            gru_language_gradient_arrays(optimized)

                                @test all(iszero, gradient)

                            end

                            @test all(
                                iszero,
                                backward_workspace.sequence_workspace.initial_hidden_grads
                            )
                        end

                        # Change parameters between calls.

                        parameters.output_weights[1, 1] +=
                        T(0.01)

                    end
                end
            end
        end
    end


    # =============================================
    # VALIDATION BEFORE MUTATION
    # =============================================

    @testset "Language backward validation" begin

        T = Float32
        V, D, H, L = 7, 3, 5, 4

        parameters =
        SyntherisML.initialize_gru_language_model(
            T, V, D, H;
            rng=MersenneTwister(463)
        )

        tokens = Int32.([0, 2, 0, 6])
        targets = Int32.([2, 0, 6, 1])

        result = SyntherisML.gru_language_forward(
            parameters,
            tokens,
            zeros(T, H)
        )

        workspace =
        SyntherisML.GRULanguageBackwardWorkspace(
            T, V, D, H, L
        )

        buffers =
        SyntherisML._gru_language_backward_buffers(
            workspace
        )

        for buffer in buffers
            fill!(buffer, T(42))
        end

        @test_throws ArgumentError SyntherisML.gru_language_backward!(
            workspace,
            parameters,
            tokens,
            Int32.([2, 0, 6, 7]),
            result.inputs,
            result.forward,
            result.logits
        )

        @test_throws ArgumentError SyntherisML.gru_language_backward!(
            workspace,
            parameters,
            tokens,
            Int32.([2, -1, 6, 1]),
            result.inputs,
            result.forward,
            result.logits
        )

        @test_throws DimensionMismatch SyntherisML.gru_language_backward!(
            workspace,
            parameters,
            tokens,
            targets[1:3],
            result.inputs,
            result.forward,
            result.logits
        )

        @test_throws DimensionMismatch SyntherisML.gru_language_backward!(
            workspace,
            parameters,
            tokens,
            targets,
            result.inputs,
            result.forward,
            zeros(T, V, L+1)
        )

        @test_throws ArgumentError SyntherisML.gru_language_backward!(
            workspace,
            parameters,
            tokens,
            targets,
            result.inputs,
            result.forward,
            fill(T(NaN), V, L)
        )

        malformed_history = merge(
            result.forward,
            (; reset_gate_history=fill(T(2), H, L))
        )

        @test_throws ArgumentError SyntherisML.gru_language_backward!(
            workspace,
            parameters,
            tokens,
            targets,
            result.inputs,
            malformed_history,
            result.logits
        )

        # Source logits may not alias their destination.

        @test_throws ArgumentError SyntherisML.gru_language_backward!(
            workspace,
            parameters,
            tokens,
            targets,
            result.inputs,
            result.forward,
            workspace.logit_grads
        )

        for buffer in buffers
            @test all(==(T(42)), buffer)
        end

        for dimensions in (
        (0, D, H, L),
        (V, 0, H, L),
        (V, D, 0, L),
        (V, D, H, 0)
        )

            @test_throws ArgumentError SyntherisML.GRULanguageBackwardWorkspace(
                T, dimensions...
            )

        end

        @test_throws ArgumentError SyntherisML.GRULanguageBackwardWorkspace(
            Float16, V, D, H, L
        )
    end


    # =============================================
    # STANDARD CONFIGURATION MEMORY ACCOUNTING
    # =============================================

    @testset "Syntheris-0.4 backward memory" begin

        workspace32 =
        SyntherisML.GRULanguageBackwardWorkspace(
            Float32, 256, 32, 128, 128
        )

        workspace64 =
        SyntherisML.GRULanguageBackwardWorkspace(
            Float64, 256, 32, 128, 128
        )

        @test SyntherisML.workspace_buffer_bytes(
            workspace32
        ) == 889344

        @test SyntherisML.workspace_buffer_bytes(
            workspace64
        ) == 1778688

    end
end