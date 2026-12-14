using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "GRU language-model initialization" begin

    # =============================================
    # PARAMETER STRUCTURE AND DIMENSIONS
    # =============================================

    @testset "Parameter structure" begin

        for T in (Float32, Float64)

            for (V, D, H) in (
            (1, 1, 1),
            (7, 3, 5),
            (17, 8, 16),
            (256, 32, 128)
            )

                @testset "$T V=$V D=$D H=$H" begin

                    parameters =
                    SyntherisML.initialize_gru_language_model(
                        T, V, D, H;
                        rng=MersenneTwister(441)
                    )

                    @test keys(parameters) == (
                    :embeddings,
                    :gru,
                    :output_weights,
                    :output_bias
                    )

                    @test keys(parameters.gru) == (
                    :reset_input_weights,
                    :reset_recurrent_weights,
                    :reset_bias,

                    :update_input_weights,
                    :update_recurrent_weights,
                    :update_bias,

                    :candidate_input_weights,
                    :candidate_recurrent_weights,
                    :candidate_bias
                    )

                    @test size(parameters.embeddings) == (D, V)
                    @test size(parameters.output_weights) == (V, H)
                    @test size(parameters.output_bias) == (V,)

                    for gate in (:reset, :update, :candidate)

                        input_weights = getproperty(
                            parameters.gru,
                            Symbol(gate, "_input_weights")
                        )

                        recurrent_weights = getproperty(
                            parameters.gru,
                            Symbol(gate, "_recurrent_weights")
                        )

                        bias = getproperty(
                            parameters.gru,
                            Symbol(gate, "_bias")
                        )

                        @test size(input_weights) == (H, D)
                        @test size(recurrent_weights) == (H, H)
                        @test size(bias) == (H,)

                        @test all(iszero, bias)
                    end

                    @test all(iszero, parameters.output_bias)

                    buffers = (
                    parameters.embeddings,
                    values(parameters.gru)...,
                    parameters.output_weights,
                    parameters.output_bias
                    )

                    @test length(buffers) == 12

                    for buffer in buffers
                        @test eltype(buffer) === T
                        @test all(isfinite, buffer)
                    end

                    # Independent numerical storage.

                    for i in eachindex(buffers)
                        for j in (i+1):length(buffers)
                            @test !Base.mightalias(
                                buffers[i],
                                buffers[j]
                            )
                        end
                    end

                    # Verify parameter accounting against
                    # actual numerical array sizes.

                    @test SyntherisML.gru_language_model_parameter_count(
                        V, D, H
                    ) == sum(length, buffers)

                    @test SyntherisML.gru_language_model_parameter_bytes(
                        T, V, D, H
                    ) == sum(sizeof, buffers)

                end
            end
        end
    end


    # =============================================
    # GLOROT INITIALIZATION
    # =============================================

    @testset "Glorot initialization" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(442)

            for (output_dim, input_dim) in (
            (1, 1),
            (3, 5),
            (32, 128),
            (256, 128)
            )

                weights = SyntherisML._gru_glorot_uniform(
                    rng, T, output_dim, input_dim
                )

                bound = sqrt(
                    T(6) / T(output_dim + input_dim)
                )

                @test size(weights) == (
                output_dim, input_dim
                )

                @test eltype(weights) === T
                @test all(isfinite, weights)

                tolerance = T(8) * eps(T) * bound

                @test all(
                    x -> abs(x) <= bound + tolerance,
                    weights
                )

            end
        end
    end


    # =============================================
    # ORTHOGONAL RECURRENT MATRICES
    # =============================================

    @testset "Orthogonal recurrent initialization" begin

        for T in (Float32, Float64)

            tolerance = T === Float32 ? 2e-5 : 1e-12

            for H in (1, 5, 16, 128)

                parameters =
                SyntherisML.initialize_gru_language_model(
                    T, 17, 8, H;
                    rng=MersenneTwister(443)
                )

                identity = Matrix{T}(I, H, H)

                for weights in (
                parameters.gru.reset_recurrent_weights,
                parameters.gru.update_recurrent_weights,
                parameters.gru.candidate_recurrent_weights
                )

                    @test isapprox(
                        weights' * weights,
                        identity;
                            atol=tolerance,
                            rtol=tolerance
                    )

                end

                if H > 1

                    @test parameters.gru.reset_recurrent_weights !=
                    parameters.gru.update_recurrent_weights

                    @test parameters.gru.update_recurrent_weights !=
                    parameters.gru.candidate_recurrent_weights

                    @test parameters.gru.reset_recurrent_weights !=
                    parameters.gru.candidate_recurrent_weights

                end
            end
        end
    end


    # =============================================
    # REPRODUCIBILITY
    # =============================================

    @testset "Deterministic initialization" begin

        for T in (Float32, Float64)

            a = SyntherisML.initialize_gru_language_model(
                T, 17, 8, 16;
                    rng=MersenneTwister(444)
            )

            b = SyntherisML.initialize_gru_language_model(
                T, 17, 8, 16;
                    rng=MersenneTwister(444)
            )

            c = SyntherisML.initialize_gru_language_model(
                T, 17, 8, 16;
                    rng=MersenneTwister(445)
            )

            @test a == b
            @test a.embeddings != c.embeddings

            @test a.embeddings !== b.embeddings

            @test a.gru.reset_input_weights !==
            b.gru.reset_input_weights

            @test a.output_weights !== b.output_weights

        end
    end


    # =============================================
    # EXISTING GRU ENGINE COMPATIBILITY
    # =============================================

    @testset "GRU engine integration" begin

        for T in (Float32, Float64)

            V, D, H, L = 17, 8, 16, 4

            rng = MersenneTwister(446)

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=rng
            )

            tokens = Int32.([1, 5, 3, 17])

            inputs = parameters.embeddings[:, tokens]

            initial_hidden = zeros(T, H)

            forward = SyntherisML.gru_sequence_forward(
                inputs,
                initial_hidden,
                parameters.gru
            )

            @test size(forward.hidden_state_history) ==
            (H, L + 1)

            @test all(
                isfinite,
                forward.hidden_state_history
            )

            hidden_gradients = randn(rng, T, H, L)

            workspace =
            SyntherisML.GRUSequenceBackwardWorkspace(
                T, D, H, L
            )

            @test SyntherisML.gru_sequence_backward!(
                workspace,
                inputs,
                forward,
                hidden_gradients,
                parameters.gru
            ) === nothing

            @test all(isfinite, workspace.input_grads)

            for gradients in values(workspace.parameter_grads)
                @test all(isfinite, gradients)
            end

        end
    end


    # =============================================
    # STANDARD SYNTHERIS-0.4 CONFIGURATION
    # =============================================

    @testset "Syntheris-0.4 parameter accounting" begin

        @test SyntherisML.gru_language_model_parameter_count(
            256, 32, 128
        ) == 103040

        @test SyntherisML.gru_language_model_parameter_bytes(
            Float32, 256, 32, 128
        ) == 412160

        @test SyntherisML.gru_language_model_parameter_bytes(
            Float64, 256, 32, 128
        ) == 824320

    end


    # =============================================
    # VALIDATION
    # =============================================

    @testset "Invalid initialization arguments" begin

        for dimensions in (
        (0, 8, 16),
        (17, 0, 16),
        (17, 8, 0),
        (-1, 8, 16),
        (17, -1, 16),
        (17, 8, -1)
        )

            @test_throws ArgumentError SyntherisML.initialize_gru_language_model(
                Float32, dimensions...
            )

            @test_throws ArgumentError SyntherisML.gru_language_model_parameter_count(
                dimensions...
            )

            @test_throws ArgumentError SyntherisML.gru_language_model_parameter_bytes(
                Float32, dimensions...
            )

        end

        @test_throws ArgumentError SyntherisML.initialize_gru_language_model(
            Float16, 17, 8, 16
        )

        @test_throws ArgumentError SyntherisML.gru_language_model_parameter_bytes(
            Float16, 17, 8, 16
        )

        @test_throws ArgumentError SyntherisML._gru_glorot_uniform(
            MersenneTwister(447), Float32, 0, 8
        )

        @test_throws ArgumentError SyntherisML._gru_glorot_uniform(
            MersenneTwister(447), Float32, 8, 0
        )

    end
end