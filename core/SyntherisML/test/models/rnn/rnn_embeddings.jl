
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Recurrent sequence embeddings" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            E = T.([
                1  4  7  10
                2  5  8  11
                3  6  9  12
            ])

            @testset "Known analytical result" begin

                tokens = [2, 0, 2, 1]

                expected = T.([
                    7  1  7  4
                    8  2  8  5
                    9  3  9  6
                ])

                actual =
                SyntherisML.rnn_sequence_embeddings(
                    E, tokens
                )

                @test actual == expected
                @test size(actual) == (3, 4)
                @test eltype(actual) === T

                destination = fill(T(NaN), 3, 4)

                result =
                SyntherisML.rnn_sequence_embeddings!(
                    destination, E, tokens
                )

                @test result === nothing
                @test destination == expected

            end

            @testset "Boundary token IDs" begin

                tokens = [0, 3]

                expected = E[:, [1, 4]]

                @test SyntherisML.rnn_sequence_embeddings(
                    E, tokens
                ) == expected

                destination = zeros(T, 3, 2)

                SyntherisML.rnn_sequence_embeddings!(
                    destination, E, tokens
                )

                @test destination == expected

            end

            @testset "Integer token types" begin

                for I in (Int8, Int32, Int64, UInt8, UInt32)

                    tokens = I.([2, 0, 3, 1])

                    expected = E[:, [3, 1, 4, 2]]

                    @test SyntherisML.rnn_sequence_embeddings(
                        E, tokens
                    ) == expected

                    destination = zeros(T, 3, 4)

                    SyntherisML.rnn_sequence_embeddings!(
                        destination, E, tokens
                    )

                    @test destination == expected

                end

            end

            @testset "Narrow integer boundary" begin

                embeddings = reshape(
                    T.(1:128), 1, 128
                )

                tokens = Int8[127]

                destination = zeros(T, 1, 1)

                SyntherisML.rnn_sequence_embeddings!(
                    destination, embeddings, tokens
                )

                @test destination[1, 1] == T(128)

                @test SyntherisML.rnn_sequence_embeddings(
                    embeddings, tokens
                ) == destination

            end

            @testset "Empty sequence" begin

                tokens = Int[]

                actual =
                SyntherisML.rnn_sequence_embeddings(
                    E, tokens
                )

                @test size(actual) == (3, 0)
                @test eltype(actual) === T

                destination = Matrix{T}(undef, 3, 0)

                @test SyntherisML.rnn_sequence_embeddings!(
                    destination, E, tokens
                ) === nothing

            end

            @testset "Workspace reuse and input preservation" begin

                rng = MersenneTwister(313)

                V, D, L = 65, 32, 128

                embeddings = randn(rng, T, D, V)

                original_embeddings = copy(embeddings)

                destination = Matrix{T}(undef, D, L)

                original_pointer = pointer(destination)

                for _ in 1:5

                    tokens = rand(rng, 0:(V - 1), L)

                    original_tokens = copy(tokens)

                    fill!(destination, T(NaN))

                    expected =
                    SyntherisML.rnn_sequence_embeddings(
                        embeddings, tokens
                    )

                    SyntherisML.rnn_sequence_embeddings!(
                        destination, embeddings, tokens
                    )

                    @test destination == expected
                    @test pointer(destination) == original_pointer
                    @test embeddings == original_embeddings
                    @test tokens == original_tokens

                end

            end

            @testset "Noncontiguous destination view" begin

                backing = fill(T(-42), 3, 8)

                destination = @view backing[:, 1:2:7]

                tokens = [2, 0, 2, 1]

                expected =
                SyntherisML.rnn_sequence_embeddings(
                    E, tokens
                )

                SyntherisML.rnn_sequence_embeddings!(
                    destination, E, tokens
                )

                @test destination == expected

                @test all(
                    ==(T(-42)),
                    @view backing[:, 2:2:8]
                )

            end

            @testset "Invalid token IDs before mutation" begin

                for tokens in (
                [0, -1],
                [0, 4],
                [0, typemax(Int)]
                )

                    destination = fill(T(-42), 3, 2)

                    original = copy(destination)

                    @test_throws ArgumentError SyntherisML.rnn_sequence_embeddings(
                        E, tokens
                    )

                    @test_throws ArgumentError SyntherisML.rnn_sequence_embeddings!(
                        destination, E, tokens
                    )

                    @test destination == original

                end

            end

            @testset "Invalid destination dimensions" begin

                tokens = [0, 1]

                for dimensions in (
                (2, 2),
                (3, 3),
                (4, 2)
                )

                    destination = fill(
                        T(-42), dimensions...
                    )

                    original = copy(destination)

                    @test_throws DimensionMismatch SyntherisML.rnn_sequence_embeddings!(
                        destination, E, tokens
                    )

                    @test destination == original

                end

            end

            @testset "Nonfinite embeddings before mutation" begin

                for invalid in (T(NaN), T(Inf), T(-Inf))

                    embeddings = copy(E)

                    embeddings[end, end] = invalid

                    destination = fill(T(-42), 3, 2)

                    original = copy(destination)

                    @test_throws ArgumentError SyntherisML.rnn_sequence_embeddings!(
                        destination, embeddings, [0, 1]
                    )

                    @test destination == original

                end

            end

            @testset "Aliasing protection" begin

                embeddings = copy(E)

                original = copy(embeddings)

                @test_throws ArgumentError SyntherisML.rnn_sequence_embeddings!(
                    embeddings, embeddings, [0, 1, 2, 3]
                )

                @test embeddings == original

            end

            @testset "Invalid embedding dimensions" begin

                for dimensions in ((0, 4), (3, 0))

                    embeddings = zeros(T, dimensions...)

                    @test_throws ArgumentError SyntherisML.rnn_sequence_embeddings(
                        embeddings, Int[]
                    )

                end

            end

        end

    end

end



@testset "Embedding and recurrent engine integration" begin

    for T in (Float32, Float64)

        rng = MersenneTwister(314)

        V, D, H, L = 65, 32, 128, 16

        parameters =
        SyntherisML.rnn_initialize_parameters(
            rng, T, V, D, H
        )

        tokens = rand(rng, 0:(V - 1), L)

        initial_hidden = zeros(T, H)

        inputs = Matrix{T}(undef, D, L)

        history = Matrix{T}(undef, H, L + 1)

        SyntherisML.rnn_sequence_embeddings!(
            inputs,
            parameters.embeddings,
            tokens
        )

        SyntherisML.rnn_sequence_forward_projected!(
            history,
            inputs,
            initial_hidden,
            parameters.input_weights,
            parameters.recurrent_weights,
            parameters.hidden_bias
        )

        expected_inputs =
        parameters.embeddings[:, tokens .+ 1]

        expected_history =
        SyntherisML.rnn_sequence_forward(
            expected_inputs,
            initial_hidden,
            parameters.input_weights,
            parameters.recurrent_weights,
            parameters.hidden_bias
        )

        tolerance = T === Float32 ? 2e-5 : 1e-12

        @test inputs == expected_inputs

        @test size(history) == (H, L + 1)

        @test history[:, 1] == initial_hidden

        @test all(isfinite, history)

        @test isapprox(
            history,
            expected_history;
                rtol=tolerance,
                atol=tolerance
        )

    end

end
