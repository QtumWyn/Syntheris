
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Recurrent sequence hidden gradients" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            @testset "Known scalar recurrence" begin

                history = reshape(
                    T.([0.0, 0.5, -0.5]), 1, 3
                )

                Wh = fill(T(0.5), 1, 1)

                upstream = reshape(
                    T.([3.0, 2.0, 4.0]), 1, 3
                )

                arguments = (history, Wh, upstream)
                originals = deepcopy(arguments)

                grads = SyntherisML.rnn_sequence_hidden_gradients(
                    arguments...
                )

                @test grads.delta_history == reshape(
                    T.([2.625, 3.0]), 1, 2
                )

                @test grads.initial_hidden_grads == T.([
                    4.3125
                ])

                @test grads.delta_history isa Matrix{T}
                @test grads.initial_hidden_grads isa Vector{T}

                @test size(grads.delta_history) == (1, 2)
                @test arguments == originals

            end

            @testset "Final-state supervision only" begin

                history = reshape(
                    T.([0.0, 0.5, -0.5]), 1, 3
                )

                Wh = fill(T(0.5), 1, 1)

                upstream = reshape(
                    T.([0.0, 0.0, 4.0]), 1, 3
                )

                grads = SyntherisML.rnn_sequence_hidden_gradients(
                    history, Wh, upstream
                )

                @test grads.delta_history == reshape(
                    T.([1.125, 3.0]), 1, 2
                )

                @test grads.initial_hidden_grads == T.([
                    0.5625
                ])

            end

            @testset "Multidimensional recurrence" begin

                history = T.([
                    1.5   0.5  -0.25;
                    -2.0  -0.5   0.25
                ])

                Wh = T.([
                    0.5  0.25;
                    -0.5  0.5
                ])

                upstream = T.([
                    0.25   1.0   2.0;
                    -0.5   -2.0  -1.0
                ])

                grads = SyntherisML.rnn_sequence_hidden_gradients(
                    history, Wh, upstream
                )

                @test grads.delta_history == T.([
                    1.8046875   1.875;
                    -1.5        -0.9375
                ])

                @test grads.initial_hidden_grads == T.([
                    1.90234375, -0.798828125
                ])

            end

            @testset "No recurrent connection" begin

                rng = MersenneTwister(284)

                H, L = 4, 7

                history = tanh.(randn(rng, T, H, L + 1))
                upstream = randn(rng, T, H, L + 1)

                Wh = zeros(T, H, H)

                grads = SyntherisML.rnn_sequence_hidden_gradients(
                    history, Wh, upstream
                )

                expected = upstream[:, 2:end] .* (
                one(T) .- history[:, 2:end].^2
                )

                @test grads.delta_history == expected
                @test grads.initial_hidden_grads == upstream[:, 1]

            end

            @testset "Zero upstream gradients" begin

                rng = MersenneTwister(284)

                H, L = 4, 7

                history = tanh.(randn(rng, T, H, L + 1))
                Wh = randn(rng, T, H, H)

                upstream = zeros(T, H, L + 1)

                grads = SyntherisML.rnn_sequence_hidden_gradients(
                    history, Wh, upstream
                )

                @test all(iszero, grads.delta_history)
                @test all(iszero, grads.initial_hidden_grads)

            end

            @testset "Saturated activation blocks recurrence" begin

                history = reshape(
                    T.([0.0, 1.0, 0.5]), 1, 3
                )

                Wh = fill(T(2), 1, 1)

                upstream = reshape(
                    T.([0.0, 0.0, 4.0]), 1, 3
                )

                grads = SyntherisML.rnn_sequence_hidden_gradients(
                    history, Wh, upstream
                )

                @test grads.delta_history == reshape(
                    T.([0.0, 3.0]), 1, 2
                )

                @test all(iszero, grads.initial_hidden_grads)

            end

            @testset "Empty sequence" begin

                H = 3

                history = reshape(
                    T.([2.0, -3.0, 4.0]), H, 1
                )

                Wh = ones(T, H, H)

                upstream = reshape(
                    T.([0.5, -0.25, 2.0]), H, 1
                )

                grads = SyntherisML.rnn_sequence_hidden_gradients(
                    history, Wh, upstream
                )

                @test size(grads.delta_history) == (H, 0)
                @test isempty(grads.delta_history)

                @test grads.initial_hidden_grads == T.([
                    0.5, -0.25, 2.0
                ])

            end

            @testset "Single timestep" begin

                history = T.([
                    0.25   0.5;
                    -0.5   -0.25
                ])

                Wh = T.([
                    0.5  0.25;
                    -0.5  0.5
                ])

                upstream = T.([
                    0.0   2.0;
                    0.0  -4.0
                ])

                grads = SyntherisML.rnn_sequence_hidden_gradients(
                    history, Wh, upstream
                )

                @test grads.delta_history == reshape(
                    T.([1.5, -3.75]), 2, 1
                )

                @test grads.initial_hidden_grads == T.([
                    2.625, -1.5
                ])

            end

            @testset "Validation" begin

                H, L = 3, 5

                history = zeros(T, H, L + 1)
                Wh = ones(T, H, H)
                upstream = ones(T, H, L + 1)

                arguments = (history, Wh, upstream)

                @test_throws ArgumentError SyntherisML.rnn_sequence_hidden_gradients(
                    zeros(T, 0, L + 1),
                    zeros(T, 0, 0),
                    zeros(T, 0, L + 1)
                )

                @test_throws ArgumentError SyntherisML.rnn_sequence_hidden_gradients(
                    zeros(T, H, 0),
                    Wh,
                    zeros(T, H, 0)
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_hidden_gradients(
                    history,
                    zeros(T, H, H + 1),
                    upstream
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_hidden_gradients(
                    history,
                    Wh,
                    zeros(T, H, L)
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_hidden_gradients(
                    history,
                    Wh,
                    zeros(T, H + 1, L + 1)
                )

                for invalid in (T(1.1), T(-1.1))

                    corrupted = copy(history)
                    corrupted[1, 2] = invalid

                    @test_throws ArgumentError SyntherisML.rnn_sequence_hidden_gradients(
                        corrupted, Wh, upstream
                    )

                end

                for i in eachindex(arguments)

                    for invalid in (T(NaN), T(Inf), T(-Inf))

                        corrupted = deepcopy(arguments)
                        corrupted[i][1] = invalid

                        @test_throws ArgumentError SyntherisML.rnn_sequence_hidden_gradients(
                            corrupted...
                        )

                    end

                end

            end

        end

    end

end
