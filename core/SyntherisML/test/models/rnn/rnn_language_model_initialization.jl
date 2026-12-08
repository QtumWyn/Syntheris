
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Recurrent language model initialization" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-5 : 1e-12

            @testset "Parameter dimensions and precision" begin

                for (V, D, H) in (
                (1, 1, 1),
                (7, 3, 5),
                (65, 32, 128)
                )

                    rng = MersenneTwister(305)

                    parameters =
                    SyntherisML.rnn_initialize_parameters(
                        rng, T, V, D, H
                    )

                    @test keys(parameters) == (
                    :embeddings,
                    :input_weights,
                    :recurrent_weights,
                    :hidden_bias,
                    :output_weights,
                    :output_bias
                    )

                    @test size(parameters.embeddings) == (D, V)
                    @test size(parameters.input_weights) == (H, D)
                    @test size(parameters.recurrent_weights) == (H, H)
                    @test size(parameters.hidden_bias) == (H,)
                    @test size(parameters.output_weights) == (V, H)
                    @test size(parameters.output_bias) == (V,)

                    for parameter in values(parameters)

                        @test eltype(parameter) === T
                        @test all(isfinite, parameter)

                    end

                    @test all(iszero, parameters.hidden_bias)
                    @test all(iszero, parameters.output_bias)

                    expected_count = (
                    D * V +
                    H * D +
                    H * H +
                    H +
                    V * H +
                    V
                    )

                    @test sum(length, values(parameters)) ==
                    expected_count

                    @test sum(sizeof, values(parameters)) ==
                    expected_count * sizeof(T)

                    identity = Matrix{T}(I, H, H)

                    W = parameters.recurrent_weights

                    @test isapprox(
                        W' * W,
                        identity;
                            rtol=tolerance,
                            atol=tolerance
                    )

                end

            end

            @testset "Initialization scales" begin

                V, D, H = 7, 3, 5

                seed = 306

                actual =
                SyntherisML.rnn_initialize_parameters(
                    MersenneTwister(seed),
                    T, V, D, H
                )

                rng = MersenneTwister(seed)

                expected_embeddings =
                randn(rng, T, D, V) ./ sqrt(T(D))

                expected_input =
                randn(rng, T, H, D) ./ sqrt(T(D))

                expected_recurrent =
                SyntherisML.rnn_orthogonal_weights(
                    rng, T, H
                )

                expected_output =
                randn(rng, T, V, H) ./ sqrt(T(H))

                @test isapprox(
                    actual.embeddings,
                    expected_embeddings;
                        rtol=tolerance,
                        atol=0.0
                )

                @test isapprox(
                    actual.input_weights,
                    expected_input;
                        rtol=tolerance,
                        atol=0.0
                )

                @test actual.recurrent_weights ==
                expected_recurrent

                @test isapprox(
                    actual.output_weights,
                    expected_output;
                        rtol=tolerance,
                        atol=0.0
                )

            end

            @testset "Recurrent gain" begin

                V, D, H = 65, 32, 128

                for gain in (T(0.5), one(T), T(1.5))

                    parameters =
                    SyntherisML.rnn_initialize_parameters(
                        MersenneTwister(307),
                        T, V, D, H;
                        recurrent_gain=gain
                    )

                    W = parameters.recurrent_weights

                    expected = gain^2 .* Matrix{T}(I, H, H)

                    @test isapprox(
                        W' * W,
                        expected;
                            rtol=tolerance,
                            atol=tolerance
                    )

                end

            end

            @testset "Reproducibility and independent storage" begin

                V, D, H = 65, 32, 128

                A = SyntherisML.rnn_initialize_parameters(
                    MersenneTwister(308), T, V, D, H
                )

                B = SyntherisML.rnn_initialize_parameters(
                    MersenneTwister(308), T, V, D, H
                )

                C = SyntherisML.rnn_initialize_parameters(
                    MersenneTwister(309), T, V, D, H
                )

                @test A == B

                for name in keys(A)

                    @test getproperty(A, name) !==
                    getproperty(B, name)

                end

                @test A.embeddings != C.embeddings
                @test A.input_weights != C.input_weights
                @test A.recurrent_weights != C.recurrent_weights
                @test A.output_weights != C.output_weights

            end

            @testset "Syntheris-0.3 parameter budget" begin

                parameters =
                SyntherisML.rnn_initialize_parameters(
                    MersenneTwister(310),
                    T, 65, 32, 128
                )

                @test sum(length, values(parameters)) == 31_073

                @test sum(sizeof, values(parameters)) ==
                31_073 * sizeof(T)

            end

            @testset "Invalid arguments" begin

                rng = MersenneTwister(311)

                for dimensions in (
                (0, 32, 128),
                (65, 0, 128),
                (65, 32, 0),
                (-1, 32, 128),
                (65, -1, 128),
                (65, 32, -1)
                )

                    @test_throws ArgumentError SyntherisML.rnn_initialize_parameters(
                        rng, T, dimensions...
                    )

                end

                for gain in (0.0, -1.0, NaN, Inf, -Inf)

                    @test_throws ArgumentError SyntherisML.rnn_initialize_parameters(
                        rng, T, 65, 32, 128;
                            recurrent_gain=gain
                    )

                end

            end

        end

    end

    @test_throws ArgumentError SyntherisML.rnn_initialize_parameters(
        MersenneTwister(312),
        Float16, 65, 32, 128
    )

end
