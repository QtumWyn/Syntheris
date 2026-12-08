
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Recurrent embedding backward" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            @testset "Repeated token accumulation" begin

                tokens = UInt8.([2, 0, 2, 1])

                input_grads = T.([
                    1    2    5    4
                    10   20   50   40
                    100  200  500  400
                ])

                expected = T.([
                    2    4    6   0
                    20   40   60   0
                    200  400  600   0
                ])

                actual =
                SyntherisML.rnn_embedding_backward(
                    input_grads, tokens, 4
                )

                @test actual == expected
                @test size(actual) == (3, 4)
                @test eltype(actual) === T

                destination = fill(T(NaN), 3, 4)

                @test SyntherisML.rnn_embedding_backward!(
                    destination, input_grads, tokens
                ) === nothing

                @test destination == expected

                @test all(iszero, @view(destination[:, 4]))

            end

            @testset "Byte vocabulary boundaries" begin

                tokens = UInt8.([0, 255, 255])

                input_grads = T.([
                    1  2  3
                    4  5  6
                ])

                destination = fill(T(NaN), 2, 256)

                SyntherisML.rnn_embedding_backward!(
                    destination, input_grads, tokens
                )

                @test destination[:, 1] == T.([1, 4])

                @test destination[:, 256] == T.([5, 11])

                @test all(
                    iszero,
                    @view(destination[:, 2:255])
                )

                @test destination ==
                SyntherisML.rnn_embedding_backward(
                    input_grads, tokens, 256
                )

            end

            @testset "Empty sequence" begin

                input_grads = zeros(T, 3, 0)
                tokens = UInt8[]

                destination = fill(T(NaN), 3, 4)

                SyntherisML.rnn_embedding_backward!(
                    destination, input_grads, tokens
                )

                @test all(iszero, destination)

                @test SyntherisML.rnn_embedding_backward(
                    input_grads, tokens, 4
                ) == destination

            end

            @testset "Buffer reuse and reference parity" begin

                rng = MersenneTwister(331)

                V, D, L = 256, 32, 128

                destination = Matrix{T}(undef, D, V)

                original_pointer = pointer(destination)

                for _ in 1:3

                    tokens = rand(rng, UInt8, L)

                    input_grads = randn(rng, T, D, L)

                    original_tokens = copy(tokens)
                    original_grads = copy(input_grads)

                    expected =
                    SyntherisML.rnn_embedding_backward(
                        input_grads, tokens, V
                    )

                    fill!(destination, T(NaN))

                    SyntherisML.rnn_embedding_backward!(
                        destination, input_grads, tokens
                    )

                    @test destination == expected

                    @test all(isfinite, destination)

                    @test pointer(destination) ==
                    original_pointer

                    @test tokens == original_tokens

                    @test input_grads == original_grads

                end

            end

            @testset "Noncontiguous destination" begin

                backing = fill(T(-42), 3, 8)

                destination = @view backing[:, 1:2:7]

                tokens = [2, 0, 2, 1]

                input_grads = T.([
                    1  2  5  4
                    2  3  6  5
                    3  4  7  6
                ])

                expected =
                SyntherisML.rnn_embedding_backward(
                    input_grads, tokens, 4
                )

                SyntherisML.rnn_embedding_backward!(
                    destination, input_grads, tokens
                )

                @test destination == expected

                @test all(
                    ==(T(-42)),
                    @view(backing[:, 2:2:8])
                )

            end

            @testset "Validation before mutation" begin

                destination = fill(T(-42), 3, 4)
                input_grads = ones(T, 3, 2)

                for tokens in ([0, -1], [0, 4])

                    @test_throws ArgumentError SyntherisML.rnn_embedding_backward!(
                        destination, input_grads, tokens
                    )

                    @test all(==(T(-42)), destination)

                end

                @test_throws DimensionMismatch SyntherisML.rnn_embedding_backward!(
                    destination, input_grads, [0]
                )

                @test_throws DimensionMismatch SyntherisML.rnn_embedding_backward!(
                    destination, zeros(T, 2, 2), [0, 1]
                )

                for invalid in (T(NaN), T(Inf), T(-Inf))

                    invalid_grads = copy(input_grads)
                    invalid_grads[end] = invalid

                    @test_throws ArgumentError SyntherisML.rnn_embedding_backward!(
                        destination, invalid_grads, [0, 1]
                    )

                end

                @test all(==(T(-42)), destination)

                @test_throws ArgumentError SyntherisML.rnn_embedding_backward(
                    input_grads, [0, 1], 0
                )

            end

            @testset "Aliasing protection" begin

                shared = ones(T, 3, 4)
                original = copy(shared)

                @test_throws ArgumentError SyntherisML.rnn_embedding_backward!(
                    shared, shared, [0, 1, 2, 3]
                )

                @test shared == original

            end

        end

    end

end


@testset "Embedding backward finite differences" begin

    rng = MersenneTwister(332)

    D, V, L = 3, 4, 4

    embeddings = randn(rng, Float64, D, V)

    tokens = UInt8.([2, 0, 2, 1])

    input_grads = randn(rng, Float64, D, L)

    analytical = zeros(Float64, D, V)

    SyntherisML.rnn_embedding_backward!(
        analytical, input_grads, tokens
    )

    objective() = dot(
        input_grads,
        SyntherisML.rnn_sequence_embeddings(
            embeddings, tokens
        )
    )

    epsilon = 1e-6

    maximum_error = 0.0

    for i in eachindex(embeddings)

        original = embeddings[i]

        embeddings[i] = original + epsilon

        positive = objective()

        embeddings[i] = original - epsilon

        negative = objective()

        embeddings[i] = original

        numerical = (
        positive - negative
        ) / (2 * epsilon)

        maximum_error = max(
            maximum_error,
            abs(analytical[i] - numerical)
        )

        @test isapprox(
            analytical[i],
            numerical;
                rtol=1e-6,
                atol=1e-8
        )

    end

    println(
        "Maximum embedding gradient error: ",
        maximum_error
    )

end
