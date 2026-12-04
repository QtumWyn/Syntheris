
using Test
using Random
using SyntherisML

@testset "Recurrent sequence forward propagation" begin

    for T in (Float32, Float64)

        tolerance = T === Float32 ? 2e-5 : 1e-12

        @testset "$T recurrent sequence" begin

            @testset "Known scalar sequence" begin

                X = T.([1.0 0.0 -1.0])

                h0 = zeros(T, 1)

                Wx = fill(one(T), 1, 1)
                Wh = fill(T(0.5), 1, 1)

                bias = zeros(T, 1)

                states = SyntherisML.rnn_sequence_forward(
                    X, h0, Wx, Wh, bias
                )

                expected = T.([
                    0.0 0.7615941559557649 0.3633994843890525 -0.6741436761583508
                ])

                @test states isa Matrix{T}
                @test size(states) == (1, 4)

                @test isapprox(
                    states,
                    expected;
                        rtol=tolerance,
                        atol=tolerance
                )

                @test states[:, 1] == h0

                @test all(isfinite, states)

            end

            @testset "Rectangular input projection" begin

                rng = MersenneTwister(282)

                D, H, L = 3, 5, 7

                X = randn(rng, T, D, L)
                h0 = randn(rng, T, H)

                Wx = T(0.1) .* randn(rng, T, H, D)
                Wh = T(0.1) .* randn(rng, T, H, H)

                bias = randn(rng, T, H)

                arguments = (X, h0, Wx, Wh, bias)
                originals = deepcopy(arguments)

                states = SyntherisML.rnn_sequence_forward(
                    arguments...
                )

                @test states isa Matrix{T}
                @test size(states) == (H, L + 1)
                @test states[:, 1] == h0

                previous = copy(h0)

                for timestep in 1:L

                    x = @view X[:, timestep]

                    previous = SyntherisML.rnn_cell_forward(
                        x, previous, Wx, Wh, bias
                    )

                    @test isapprox(
                        states[:, timestep + 1],
                        previous;
                            rtol=tolerance,
                            atol=tolerance
                    )

                end

                @test arguments == originals

                @test !Base.mightalias(states, X)
                @test !Base.mightalias(states, h0)

            end

            @testset "Empty sequence" begin

                X = zeros(T, 3, 0)

                h0 = T.([0.2, -0.3])

                Wx = ones(T, 2, 3)
                Wh = ones(T, 2, 2)

                bias = zeros(T, 2)

                states = SyntherisML.rnn_sequence_forward(
                    X, h0, Wx, Wh, bias
                )

                @test states isa Matrix{T}
                @test size(states) == (2, 1)
                @test states[:, 1] == h0

                @test !Base.mightalias(states, h0)

            end

            @testset "Single timestep" begin

                X = T.([1.0; -2.0])
                inputs = reshape(X, 2, 1)

                h0 = T.([0.5, -0.5])

                Wx = T.([
                    0.5  -0.25;
                    0.25  0.5
                ])

                Wh = T.([
                    0.5  0.25;
                    -0.5  0.5
                ])

                bias = T.([0.125, -0.25])

                states = SyntherisML.rnn_sequence_forward(
                    inputs, h0, Wx, Wh, bias
                )

                expected = tanh.(T.([1.25, -1.5]))

                @test size(states) == (2, 2)
                @test states[:, 1] == h0
                @test states[:, 2] ≈ expected

            end

            @testset "Recurrence disabled" begin

                rng = MersenneTwister(283)

                D, H, L = 3, 4, 5

                X = randn(rng, T, D, L)
                h0 = randn(rng, T, H)

                Wx = randn(rng, T, H, D)
                Wh = zeros(T, H, H)

                bias = randn(rng, T, H)

                states = SyntherisML.rnn_sequence_forward(
                    X, h0, Wx, Wh, bias
                )

                for timestep in 1:L

                    expected = tanh.(
                        Wx * X[:, timestep] + bias
                    )

                    @test states[:, timestep + 1] ≈ expected

                end

            end

            @testset "Sequence order sensitivity" begin

                X = T.([1.0 -1.0])

                h0 = zeros(T, 1)

                Wx = fill(one(T), 1, 1)
                Wh = fill(T(0.5), 1, 1)

                bias = zeros(T, 1)

                forward = SyntherisML.rnn_sequence_forward(
                    X, h0, Wx, Wh, bias
                )

                reversed = SyntherisML.rnn_sequence_forward(
                    reverse(X; dims=2),
                    h0,
                    Wx,
                    Wh,
                    bias
                )

                @test forward[:, end] != reversed[:, end]

                @test forward[:, end] ≈ -reversed[:, end]

            end

            @testset "Input sequence views" begin

                rng = MersenneTwister(284)

                storage = randn(rng, T, 3, 10)

                X = @view storage[:, 3:7]

                h0 = zeros(T, 4)
                Wx = randn(rng, T, 4, 3)
                Wh = randn(rng, T, 4, 4)

                bias = zeros(T, 4)

                expected = SyntherisML.rnn_sequence_forward(
                    copy(X), h0, Wx, Wh, bias
                )

                actual = SyntherisML.rnn_sequence_forward(
                    X, h0, Wx, Wh, bias
                )

                @test actual ≈ expected

            end

            @testset "Invalid dimensions" begin

                X = ones(T, 3, 5)
                h0 = zeros(T, 4)

                Wx = ones(T, 4, 3)
                Wh = ones(T, 4, 4)

                bias = zeros(T, 4)

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_forward(
                    X, h0, zeros(T, 4, 2), Wh, bias
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_forward(
                    X, h0, Wx, zeros(T, 4, 3), bias
                )

                @test_throws DimensionMismatch SyntherisML.rnn_sequence_forward(
                    X, h0, Wx, Wh, zeros(T, 5)
                )

                @test_throws ArgumentError SyntherisML.rnn_sequence_forward(
                    zeros(T, 0, 5),
                    h0,
                    zeros(T, 4, 0),
                    Wh,
                    bias
                )

                @test_throws ArgumentError SyntherisML.rnn_sequence_forward(
                    X,
                    zeros(T, 0),
                    zeros(T, 0, 3),
                    zeros(T, 0, 0),
                    zeros(T, 0)
                )

            end

            @testset "Nonfinite arguments" begin

                X = ones(T, 3, 5)
                h0 = zeros(T, 4)

                Wx = ones(T, 4, 3)
                Wh = ones(T, 4, 4)

                bias = zeros(T, 4)

                arguments = (X, h0, Wx, Wh, bias)

                for i in eachindex(arguments)

                    for invalid in (T(NaN), T(Inf), T(-Inf))

                        corrupted = deepcopy(arguments)

                        corrupted[i][end] = invalid

                        @test_throws ArgumentError SyntherisML.rnn_sequence_forward(
                            corrupted...
                        )

                    end

                end

            end

        end

    end

end
