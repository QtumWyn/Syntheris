
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Complete recurrent language forward pass" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-5 : 1e-12

            @testset "Analytical recurrent model" begin

                parameters = (
                embeddings=reshape(T.([0.5, -0.25]), 1, 2),
                input_weights=reshape(T.([2]), 1, 1),
                recurrent_weights=reshape(T.([0.5]), 1, 1),
                hidden_bias=T.([0.1]),
                output_weights=reshape(T.([2, -1]), 2, 1),
                output_bias=T.([0.25, 0.5])
                )

                tokens = UInt8.([0, 1])
                initial_hidden = T.([0.2])

                h1 = tanh(T(1.2))
                h2 = tanh(T(-0.4) + T(0.5) * h1)

                expected_history = reshape(
                    T.([0.2, h1, h2]), 1, 3
                )

                expected_logits = T.([
                    2h1 + 0.25   2h2 + 0.25
                    -h1 + 0.5    -h2 + 0.5
                ])

                result = SyntherisML.rnn_language_forward(
                    parameters, tokens, initial_hidden
                )

                @test result.inputs ==
                parameters.embeddings

                @test isapprox(
                    result.hidden_state_history,
                    expected_history;
                        rtol=tolerance,
                        atol=tolerance
                )

                @test isapprox(
                    result.logits,
                    expected_logits;
                        rtol=tolerance,
                        atol=tolerance
                )

            end

            @testset "Reference equivalence" begin

                rng = MersenneTwister(321)

                for V in (65, 256)

                    D, H = 32, 128

                    parameters =
                    SyntherisML.rnn_initialize_parameters(
                        rng, T, V, D, H
                    )

                    originals = deepcopy(parameters)

                    initial_hidden = randn(rng, T, H)

                    original_hidden = copy(initial_hidden)

                    for L in (0, 1, 7, 128)

                        tokens = UInt8.(
                            rand(rng, 0:(V - 1), L)
                        )

                        original_tokens = copy(tokens)

                        expected =
                        SyntherisML.rnn_language_forward(
                            parameters,
                            tokens,
                            initial_hidden
                        )

                        inputs = fill(T(NaN), D, L)
                        history = fill(T(NaN), H, L + 1)
                        logits = fill(T(NaN), V, L)

                        pointers = map(
                            pointer,
                            (inputs, history, logits)
                        )

                        @test SyntherisML.rnn_language_forward!(
                            inputs,
                            history,
                            logits,
                            parameters,
                            tokens,
                            initial_hidden
                        ) === nothing

                        @test inputs == expected.inputs

                        @test isapprox(
                            history,
                            expected.hidden_state_history;
                                rtol=tolerance,
                                atol=tolerance
                        )

                        @test isapprox(
                            logits,
                            expected.logits;
                                rtol=tolerance,
                                atol=tolerance
                        )

                        @test all(isfinite, inputs)
                        @test all(isfinite, history)
                        @test all(isfinite, logits)

                        @test history[:, 1] == initial_hidden

                        @test size(logits) == (V, L)

                        @test map(
                            pointer,
                            (inputs, history, logits)
                        ) == pointers

                        @test parameters == originals
                        @test initial_hidden == original_hidden
                        @test tokens == original_tokens

                    end

                end

            end

            @testset "Causal independence" begin

                rng = MersenneTwister(322)

                V, D, H = 256, 8, 16

                parameters =
                SyntherisML.rnn_initialize_parameters(
                    rng, T, V, D, H
                )

                initial_hidden = zeros(T, H)

                tokens = UInt8.([0, 127, 128, 255, 42])

                modified = copy(tokens)
                modified[4:end] .= UInt8(65)

                A = SyntherisML.rnn_language_forward(
                    parameters, tokens, initial_hidden
                )

                B = SyntherisML.rnn_language_forward(
                    parameters, modified, initial_hidden
                )

                @test isapprox(
                    A.logits[:, 1:3],
                    B.logits[:, 1:3];
                        rtol=tolerance,
                        atol=tolerance
                )

                @test A.logits[:, 4:end] !=
                B.logits[:, 4:end]

            end

            @testset "Workspace reuse" begin

                rng = MersenneTwister(323)

                V, D, H, L = 256, 32, 128, 32

                parameters =
                SyntherisML.rnn_initialize_parameters(
                    rng, T, V, D, H
                )

                initial_hidden = zeros(T, H)

                inputs = Matrix{T}(undef, D, L)
                history = Matrix{T}(undef, H, L + 1)
                logits = Matrix{T}(undef, V, L)

                pointers = map(
                    pointer,
                    (inputs, history, logits)
                )

                for _ in 1:5

                    tokens = rand(rng, UInt8, L)

                    expected =
                    SyntherisML.rnn_language_forward(
                        parameters,
                        tokens,
                        initial_hidden
                    )

                    SyntherisML.rnn_language_forward!(
                        inputs,
                        history,
                        logits,
                        parameters,
                        tokens,
                        initial_hidden
                    )

                    @test inputs == expected.inputs

                    @test isapprox(
                        history,
                        expected.hidden_state_history;
                            rtol=tolerance,
                            atol=tolerance
                    )

                    @test isapprox(
                        logits,
                        expected.logits;
                            rtol=tolerance,
                            atol=tolerance
                    )

                    @test map(
                        pointer,
                        (inputs, history, logits)
                    ) == pointers

                end

            end

            @testset "Validation before mutation" begin

                rng = MersenneTwister(324)

                V, D, H, L = 7, 3, 5, 4

                parameters =
                SyntherisML.rnn_initialize_parameters(
                    rng, T, V, D, H
                )

                initial_hidden = zeros(T, H)

                inputs = fill(T(-42), D, L)
                history = fill(T(-42), H, L + 1)
                logits = fill(T(-42), V, L)

                invalid_tokens = [0, 1, 2, V]

                @test_throws ArgumentError SyntherisML.rnn_language_forward!(
                    inputs,
                    history,
                    logits,
                    parameters,
                    invalid_tokens,
                    initial_hidden
                )

                @test all(==(T(-42)), inputs)
                @test all(==(T(-42)), history)
                @test all(==(T(-42)), logits)

                invalid_parameters = deepcopy(parameters)

                invalid_parameters.output_weights[end] =
                T(NaN)

                @test_throws ArgumentError SyntherisML.rnn_language_forward!(
                    inputs,
                    history,
                    logits,
                    invalid_parameters,
                    [0, 1, 2, 3],
                    initial_hidden
                )

                @test all(==(T(-42)), inputs)
                @test all(==(T(-42)), history)
                @test all(==(T(-42)), logits)

                @test_throws DimensionMismatch SyntherisML.rnn_language_forward!(
                    inputs,
                    history,
                    zeros(T, V, L + 1),
                    parameters,
                    [0, 1, 2, 3],
                    initial_hidden
                )

                @test all(==(T(-42)), inputs)
                @test all(==(T(-42)), history)
                @test all(==(T(-42)), logits)

            end

            @testset "Cross-stage alias protection" begin

                rng = MersenneTwister(325)

                V, D, H, L = 2, 2, 2, 2

                parameters =
                SyntherisML.rnn_initialize_parameters(
                    rng, T, V, D, H
                )

                initial_hidden = zeros(T, H)
                tokens = [0, 1]

                shared = fill(T(-42), D, L)
                history = fill(T(-42), H, L + 1)

                @test_throws ArgumentError SyntherisML.rnn_language_forward!(
                    shared,
                    history,
                    shared,
                    parameters,
                    tokens,
                    initial_hidden
                )

                @test all(==(T(-42)), shared)
                @test all(==(T(-42)), history)

                originals = deepcopy(parameters)

                @test_throws ArgumentError SyntherisML.rnn_language_forward!(
                    shared,
                    history,
                    parameters.embeddings,
                    parameters,
                    tokens,
                    initial_hidden
                )

                @test parameters == originals
                @test all(==(T(-42)), shared)
                @test all(==(T(-42)), history)

            end

        end

    end

end
