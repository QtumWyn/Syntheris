
using Test
using SyntherisML

@testset "Vanilla recurrent cell" begin

    for T in (Float32, Float64)

        @testset "$T recurrent cell" begin

            x = T.([1.0, -2.0])
            previous = T.([0.5, -0.5])

            Wx = T.([
                 0.5   -0.25;
                 0.25   0.5
            ])

            Wh = T.([
                 0.5    0.25;
                -0.5    0.5
            ])

            bias = T.([0.125, -0.25])

            @testset "Known numerical result" begin

                h = SyntherisML.rnn_cell_forward(
                    x, previous, Wx, Wh, bias
                )

                expected = tanh.(T.([1.25, -1.5]))

                @test h isa Vector{T}
                @test length(h) == 2
                @test h ≈ expected
                @test all(isfinite, h)

                @test all(v -> -one(T) <= v <= one(T), h)

                @test !Base.mightalias(h, x)
                @test !Base.mightalias(h, previous)

            end

            @testset "Zero previous hidden state" begin

                h = SyntherisML.rnn_cell_forward(
                    x, zeros(T, 2), Wx, Wh, bias
                )

                expected = tanh.(T.([1.125, -1.0]))

                @test h ≈ expected

            end

            @testset "Zero current input" begin

                h = SyntherisML.rnn_cell_forward(
                    zeros(T, 2), previous, Wx, Wh, bias
                )

                expected = tanh.(T.([0.25, -0.75]))

                @test h ≈ expected

            end

            @testset "Bias-only recurrence" begin

                h = SyntherisML.rnn_cell_forward(
                    zeros(T, 2),
                    zeros(T, 2),
                    Wx,
                    Wh,
                    bias
                )

                @test h ≈ tanh.(bias)

            end

            @testset "Zero parameters" begin

                h = SyntherisML.rnn_cell_forward(
                    x,
                    previous,
                    zeros(T, 2, 2),
                    zeros(T, 2, 2),
                    zeros(T, 2)
                )

                @test h == zeros(T, 2)

            end

            @testset "Rectangular input projection" begin

                rectangular_x = T.([1.0, 2.0, -1.0])

                rectangular_Wx = T.([
                    1.0   0.5    0.25;
                    0.0  -0.5    1.0
                ])

                h = SyntherisML.rnn_cell_forward(
                    rectangular_x,
                    previous,
                    rectangular_Wx,
                    Wh,
                    bias
                )

                expected = tanh.(T.([2.0, -2.75]))

                @test h isa Vector{T}
                @test length(h) == 2
                @test h ≈ expected

            end

            @testset "Recurrent state persistence" begin

                W_input = fill(one(T), 1, 1)
                W_hidden = fill(T(0.5), 1, 1)

                h0 = zeros(T, 1)
                b = zeros(T, 1)

                h1 = SyntherisML.rnn_cell_forward(
                    T.([1.0]),
                    h0,
                    W_input,
                    W_hidden,
                    b
                )

                # No external input at the second timestep.
                h2 = SyntherisML.rnn_cell_forward(
                    zeros(T, 1),
                    h1,
                    W_input,
                    W_hidden,
                    b
                )

                @test h1[1] ≈ tanh(one(T))
                @test h2[1] ≈ tanh(T(0.5) * h1[1])

                @test h2[1] > zero(T)
                @test h2[1] < h1[1]

            end

            @testset "Sequence order sensitivity" begin

                W_input = fill(one(T), 1, 1)
                W_hidden = fill(T(0.5), 1, 1)

                h0 = zeros(T, 1)
                b = zeros(T, 1)

                a = T.([1.0])
                c = T.([-1.0])

                ha = SyntherisML.rnn_cell_forward(
                    a, h0, W_input, W_hidden, b
                )

                hac = SyntherisML.rnn_cell_forward(
                    c, ha, W_input, W_hidden, b
                )

                hc = SyntherisML.rnn_cell_forward(
                    c, h0, W_input, W_hidden, b
                )

                hca = SyntherisML.rnn_cell_forward(
                    a, hc, W_input, W_hidden, b
                )

                @test hac != hca
                @test hac ≈ -hca

            end

            @testset "Input preservation" begin

                arguments = (x, previous, Wx, Wh, bias)
                originals = deepcopy(arguments)

                SyntherisML.rnn_cell_forward(arguments...)

                @test arguments == originals

            end

            @testset "Invalid dimensions" begin

                @test_throws DimensionMismatch SyntherisML.rnn_cell_forward(
                    x, previous, zeros(T, 2, 3), Wh, bias
                )

                @test_throws DimensionMismatch SyntherisML.rnn_cell_forward(
                    x, previous, zeros(T, 3, 2), Wh, bias
                )

                @test_throws DimensionMismatch SyntherisML.rnn_cell_forward(
                    x, previous, Wx, zeros(T, 2, 3), bias
                )

                @test_throws DimensionMismatch SyntherisML.rnn_cell_forward(
                    x, previous, Wx, Wh, zeros(T, 3)
                )

                @test_throws ArgumentError SyntherisML.rnn_cell_forward(
                    zeros(T, 0),
                    previous,
                    zeros(T, 2, 0),
                    Wh,
                    bias
                )

                @test_throws ArgumentError SyntherisML.rnn_cell_forward(
                    x,
                    zeros(T, 0),
                    zeros(T, 0, 2),
                    zeros(T, 0, 0),
                    zeros(T, 0)
                )

            end

            @testset "Nonfinite arguments" begin

                arguments = (x, previous, Wx, Wh, bias)

                for i in eachindex(arguments)
                    for invalid in (T(NaN), T(Inf), T(-Inf))

                        corrupted = deepcopy(arguments)
                        corrupted[i][1] = invalid

                        @test_throws ArgumentError SyntherisML.rnn_cell_forward(
                            corrupted...
                        )

                    end
                end

            end

        end

    end

end
