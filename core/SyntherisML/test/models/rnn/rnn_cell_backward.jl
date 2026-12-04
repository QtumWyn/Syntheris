
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Recurrent cell backward propagation" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            x = T.([1.0, -2.0, 0.5])
            previous = T.([0.25, -0.5])
            hidden = T.([0.5, -0.25])

            Wx = T.([
                0.5  -0.25   0.125;
                0.25  0.5   -0.5
            ])

            Wh = T.([
                0.5  0.25;
                -0.5  0.5
            ])

            upstream = T.([2.0, -4.0])

            arguments = (
            x, previous, hidden, Wx, Wh, upstream
            )

            originals = deepcopy(arguments)

            @testset "Known gradients" begin

                grads = SyntherisML.rnn_cell_backward(
                    arguments...
                )

                @test grads.input_grads == T.([
                    -0.1875, -2.25, 2.0625
                ])

                @test grads.previous_hidden_grads == T.([
                    2.625, -1.5
                ])

                @test grads.input_weight_grads == T.([
                    1.5   -3.0   0.75;
                    -3.75   7.5  -1.875
                ])

                @test grads.recurrent_weight_grads == T.([
                    0.375   -0.75;
                    -0.9375   1.875
                ])

                @test grads.hidden_bias_grads == T.([
                    1.5, -3.75
                ])

                @test grads.input_grads isa Vector{T}
                @test grads.previous_hidden_grads isa Vector{T}
                @test grads.input_weight_grads isa Matrix{T}
                @test grads.recurrent_weight_grads isa Matrix{T}
                @test grads.hidden_bias_grads isa Vector{T}

                @test arguments == originals

            end

            @testset "Zero upstream gradient" begin

                grads = SyntherisML.rnn_cell_backward(
                    x, previous, hidden,
                    Wx, Wh, zeros(T, 2)
                )

                for gradient in values(grads)
                    @test all(iszero, gradient)
                end

            end

            @testset "Saturated activation" begin

                grads = SyntherisML.rnn_cell_backward(
                    x, previous, T.([1.0, -1.0]),
                    Wx, Wh, upstream
                )

                for gradient in values(grads)
                    @test all(iszero, gradient)
                end

            end

            @testset "Validation" begin

                @test_throws DimensionMismatch SyntherisML.rnn_cell_backward(
                    x, previous, zeros(T, 3),
                    Wx, Wh, upstream
                )

                @test_throws DimensionMismatch SyntherisML.rnn_cell_backward(
                    x, previous, hidden,
                    Wx, Wh, zeros(T, 3)
                )

                @test_throws DimensionMismatch SyntherisML.rnn_cell_backward(
                    x, previous, hidden,
                    zeros(T, 2, 4), Wh, upstream
                )

                @test_throws DimensionMismatch SyntherisML.rnn_cell_backward(
                    x, previous, hidden,
                    Wx, zeros(T, 2, 3), upstream
                )

                @test_throws ArgumentError SyntherisML.rnn_cell_backward(
                    x, previous, T.([1.1, 0.0]),
                    Wx, Wh, upstream
                )

                for i in eachindex(arguments)

                    for invalid in (T(NaN), T(Inf), T(-Inf))

                        corrupted = deepcopy(arguments)
                        corrupted[i][1] = invalid

                        @test_throws ArgumentError SyntherisML.rnn_cell_backward(
                            corrupted...
                        )

                    end

                end

            end

        end

    end

    # =============================================
    # INDEPENDENT FINITE-DIFFERENCE VERIFICATION
    # =============================================

    @testset "Finite-difference gradients" begin

        rng = MersenneTwister(283)

        T = Float64
        D, H = 3, 2

        x = randn(rng, T, D)
        previous = randn(rng, T, H)

        Wx = 0.1 .* randn(rng, T, H, D)
        Wh = 0.1 .* randn(rng, T, H, H)

        bias = 0.1 .* randn(rng, T, H)

        upstream = randn(rng, T, H)

        parameters = (
        x, previous, Wx, Wh, bias
        )

        hidden = SyntherisML.rnn_cell_forward(
            parameters...
        )

        grads = SyntherisML.rnn_cell_backward(
            x, previous, hidden,
            Wx, Wh, upstream
        )

        analytical = (
        grads.input_grads,
        grads.previous_hidden_grads,
        grads.input_weight_grads,
        grads.recurrent_weight_grads,
        grads.hidden_bias_grads
        )

        function objective(p)

            h = SyntherisML.rnn_cell_forward(p...)

            return dot(upstream, h)

        end

        epsilon = 1e-5

        for group in eachindex(parameters)

            for index in eachindex(parameters[group])

                positive = deepcopy(parameters)
                negative = deepcopy(parameters)

                positive[group][index] += epsilon
                negative[group][index] -= epsilon

                numerical = (
                objective(positive) -
                objective(negative)
                ) / (2 * epsilon)

                @test isapprox(
                    analytical[group][index],
                    numerical;
                        rtol=1e-6,
                        atol=1e-8
                )

            end

        end

    end

end
