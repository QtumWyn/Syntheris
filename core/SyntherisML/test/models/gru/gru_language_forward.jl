using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "GRU language-model forward propagation" begin

    # =============================================
    # KNOWN ANALYTICAL RESULT
    # =============================================

    @testset "Analytical language forward pass" begin

        for T in (Float32, Float64)

            V, D, H, L = 3, 2, 1, 3

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=MersenneTwister(451)
            )

            parameters.embeddings .= T.([
                1 2 3;
                4 5 6
            ])

            for buffer in values(parameters.gru)
                fill!(buffer, zero(T))
            end

            parameters.output_weights .= reshape(
                T.([1, 2, -1]), V, H
            )

            parameters.output_bias .= T.([
                0.5, -0.5, 1.0
            ])

            tokens = Int32.([0, 2, 1])
            initial_hidden = T.([0.8])

            expected_inputs = T.([
                1 3 2;
                4 6 5
            ])

            expected_history = T.([
                0.8 0.4 0.2 0.1
            ])

            expected_logits = T.([
                0.9  0.7  0.6;
                0.3 -0.1 -0.3;
                0.6  0.8  0.9
            ])

            reference = SyntherisML.gru_language_forward(
                parameters,
                tokens,
                initial_hidden
            )

            workspace =
            SyntherisML.GRULanguageForwardWorkspace(
                T, V, D, H, L
            )

            @test SyntherisML.gru_language_forward!(
                workspace,
                parameters,
                tokens,
                initial_hidden
            ) === nothing

            tolerance = T === Float32 ? 2e-6 : 1e-12

            @test reference.inputs == expected_inputs
            @test workspace.inputs == expected_inputs

            @test isapprox(
                reference.forward.hidden_state_history,
                expected_history;
                    atol=tolerance,
                    rtol=tolerance
            )

            @test isapprox(
                workspace.sequence_workspace.hidden_state_history,
                expected_history;
                    atol=tolerance,
                    rtol=tolerance
            )

            @test isapprox(
                reference.logits,
                expected_logits;
                    atol=tolerance,
                    rtol=tolerance
            )

            @test isapprox(
                workspace.logits,
                expected_logits;
                    atol=tolerance,
                    rtol=tolerance
            )

        end
    end


    # =============================================
    # REFERENCE PARITY AND WORKSPACE REUSE
    # =============================================

    @testset "Preallocated language-model parity" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(452)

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

                    workspace =
                    SyntherisML.GRULanguageForwardWorkspace(
                        T, V, D, H, L
                    )

                    buffers =
                    SyntherisML._gru_language_forward_buffers(
                        workspace
                    )

                    pointers = map(pointer, buffers)

                    @test length(buffers) == 11

                    @test SyntherisML.workspace_buffer_bytes(
                        workspace
                    ) == sum(sizeof, buffers)

                    expected_bytes = (
                    D * L +
                    V * L +
                    4 * H * L +
                    6 * H
                    ) * sizeof(T)

                    @test SyntherisML.workspace_buffer_bytes(
                        workspace
                    ) == expected_bytes

                    for i in eachindex(buffers)
                        for j in (i+1):length(buffers)

                            @test !Base.mightalias(
                                buffers[i],
                                buffers[j]
                            )

                        end
                    end

                    # Reuse the same workspace with different
                    # inputs and parameters.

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

                        initial_hidden = tanh.(
                            randn(rng, T, H)
                        )

                        original_parameters = deepcopy(parameters)
                        original_tokens = copy(tokens)
                        original_hidden = copy(initial_hidden)

                        reference =
                        SyntherisML.gru_language_forward(
                            parameters,
                            tokens,
                            initial_hidden
                        )

                        # Poison every destination buffer.
                        # Successful results must not depend
                        # on stale numerical contents.

                        for buffer in buffers
                            fill!(buffer, T(NaN))
                        end

                        @test SyntherisML.gru_language_forward!(
                            workspace,
                            parameters,
                            tokens,
                            initial_hidden
                        ) === nothing

                        histories =
                        SyntherisML.gru_language_forward_histories(
                            workspace
                        )

                        @test workspace.inputs == reference.inputs

                        @test keys(histories) ==
                        keys(reference.forward)

                        for (actual, expected) in zip(
                            values(histories),
                            values(reference.forward)
                        )

                            @test isapprox(
                                actual,
                                expected;
                                    atol=tolerance,
                                    rtol=tolerance
                            )

                        end

                        @test isapprox(
                            workspace.logits,
                            reference.logits;
                                atol=tolerance,
                                rtol=tolerance
                        )

                        reference_loss =
                        SyntherisML.rnn_language_loss(
                            reference.logits,
                            targets
                        )

                        optimized_loss =
                        SyntherisML.rnn_language_loss(
                            workspace.logits,
                            targets
                        )

                        @test isfinite(reference_loss)
                        @test isfinite(optimized_loss)

                        @test isapprox(
                            optimized_loss,
                            reference_loss;
                                atol=tolerance,
                                rtol=tolerance
                        )

                        @test map(pointer, buffers) == pointers

                        @test parameters == original_parameters
                        @test tokens == original_tokens
                        @test initial_hidden == original_hidden

                        @test all(
                            buffer -> all(isfinite, buffer),
                            (
                            workspace.inputs,
                            workspace.logits,
                            values(histories)...
                            )
                        )

                        # Borrowed histories must be the
                        # original arrays, not copies.

                        sequence = workspace.sequence_workspace

                        @test histories.reset_gate_history ===
                        sequence.reset_gate_history

                        @test histories.update_gate_history ===
                        sequence.update_gate_history

                        @test histories.candidate_hidden_history ===
                        sequence.candidate_hidden_history

                        @test histories.hidden_state_history ===
                        sequence.hidden_state_history

                        # Change a parameter between calls.
                        # This detects stale packed or cached
                        # parameter representations.

                        parameters.gru.reset_input_weights[1, 1] +=
                        T(0.01)

                    end
                end
            end
        end
    end


    # =============================================
    # ZERO LOGITS AND KNOWN CROSS-ENTROPY
    # =============================================

    @testset "Uniform vocabulary loss" begin

        for T in (Float32, Float64)

            V, D, H, L = 8, 3, 5, 4

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=MersenneTwister(453)
            )

            fill!(parameters.output_weights, zero(T))
            fill!(parameters.output_bias, zero(T))

            tokens = Int32.([0, 2, 4, 7])
            targets = Int32.([2, 4, 7, 1])

            initial_hidden = zeros(T, H)

            workspace =
            SyntherisML.GRULanguageForwardWorkspace(
                T, V, D, H, L
            )

            SyntherisML.gru_language_forward!(
                workspace,
                parameters,
                tokens,
                initial_hidden
            )

            @test all(iszero, workspace.logits)

            loss = SyntherisML.rnn_language_loss(
                workspace.logits,
                targets
            )

            @test isapprox(
                loss,
                log(Float64(V));
                    atol=1e-12,
                    rtol=1e-12
            )

        end
    end


    # =============================================
    # VALIDATION BEFORE MUTATION
    # =============================================

    @testset "Language forward validation" begin

        T = Float32
        V, D, H, L = 7, 3, 5, 4

        parameters =
        SyntherisML.initialize_gru_language_model(
            T, V, D, H;
            rng=MersenneTwister(454)
        )

        workspace =
        SyntherisML.GRULanguageForwardWorkspace(
            T, V, D, H, L
        )

        tokens = Int32.([0, 2, 4, 6])
        initial_hidden = zeros(T, H)

        buffers =
        SyntherisML._gru_language_forward_buffers(
            workspace
        )

        for buffer in buffers
            fill!(buffer, T(42))
        end

        @test_throws ArgumentError SyntherisML.gru_language_forward!(
            workspace,
            parameters,
            Int32.([0, 2, 4, 7]),
            initial_hidden
        )

        @test_throws ArgumentError SyntherisML.gru_language_forward!(
            workspace,
            parameters,
            Int32.([0, -1, 4, 6]),
            initial_hidden
        )

        @test_throws DimensionMismatch SyntherisML.gru_language_forward!(
            workspace,
            parameters,
            Int32.([0, 2, 4]),
            initial_hidden
        )

        @test_throws DimensionMismatch SyntherisML.gru_language_forward!(
            workspace,
            parameters,
            tokens,
            zeros(T, H+1)
        )

        @test_throws ArgumentError SyntherisML.gru_language_forward!(
            workspace,
            parameters,
            tokens,
            fill(T(NaN), H)
        )

        malformed = merge(
            parameters,
            (; output_weights=zeros(T, V, H+1))
        )

        @test_throws DimensionMismatch SyntherisML.gru_language_forward!(
            workspace,
            malformed,
            tokens,
            initial_hidden
        )

        aliased_hidden =
        @view workspace.sequence_workspace.hidden_state_history[:, 1]

        @test_throws ArgumentError SyntherisML.gru_language_forward!(
            workspace,
            parameters,
            tokens,
            aliased_hidden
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

            @test_throws ArgumentError SyntherisML.GRULanguageForwardWorkspace(
                T, dimensions...
            )

        end

        @test_throws ArgumentError SyntherisML.GRULanguageForwardWorkspace(
            Float16, V, D, H, L
        )

    end


    # =============================================
    # STANDARD CONFIGURATION MEMORY ACCOUNTING
    # =============================================

    @testset "Syntheris-0.4 forward memory" begin

        workspace =
        SyntherisML.GRULanguageForwardWorkspace(
            Float32, 256, 32, 128, 128
        )

        @test SyntherisML.workspace_buffer_bytes(
            workspace
        ) == 412672

        workspace64 =
        SyntherisML.GRULanguageForwardWorkspace(
            Float64, 256, 32, 128, 128
        )

        @test SyntherisML.workspace_buffer_bytes(
            workspace64
        ) == 825344

    end
end