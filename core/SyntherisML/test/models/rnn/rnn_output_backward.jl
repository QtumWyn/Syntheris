
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Recurrent output projection backward" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-5 : 1e-12

            @testset "Known analytical gradients" begin

                history = T.([
                    99   1   3
                    -99   2  -4
                ])

                weights = T.([
                    1   0
                    0   1
                    1  -1
                ])

                G = T.([
                    0.25  -0.50
                    -0.50   0.25
                    0.25   0.25
                ])

                expected_weights = T.([
                    -1.25   2.50
                    0.25  -2.00
                    1.00  -0.50
                ])

                expected_bias = T.([
                    -0.25, -0.25, 0.50
                ])

                expected_hidden = T.([
                    0   0.50  -0.25
                    0  -0.75   0.00
                ])

                result = SyntherisML.rnn_output_backward(
                    history, weights, G
                )

                @test result.output_weight_grads ==
                expected_weights

                @test result.output_bias_grads ==
                expected_bias

                @test result.hidden_gradients ==
                expected_hidden

                dW = fill(T(NaN), 3, 2)
                db = fill(T(NaN), 3)
                dH = fill(T(NaN), 2, 3)

                @test SyntherisML.rnn_output_backward!(
                    dW, db, dH, history, weights, G
                ) === nothing

                @test dW == expected_weights
                @test db == expected_bias
                @test dH == expected_hidden

            end

            @testset "Reference parity and buffer reuse" begin

                rng = MersenneTwister(328)

                for V in (65, 256)

                    H = 128

                    weights = randn(rng, T, V, H)

                    original_weights = copy(weights)

                    dW = Matrix{T}(undef, V, H)
                    db = Vector{T}(undef, V)

                    for L in (0, 1, 7, 128)

                        dH = Matrix{T}(undef, H, L + 1)

                        pointers = map(pointer, (dW, db, dH))

                        for _ in 1:3

                            history = randn(rng, T, H, L + 1)
                            G = randn(rng, T, V, L)

                            original_history = copy(history)
                            original_G = copy(G)

                            expected =
                            SyntherisML.rnn_output_backward(
                                history, weights, G
                            )

                            fill!(dW, T(NaN))
                            fill!(db, T(NaN))
                            fill!(dH, T(NaN))

                            SyntherisML.rnn_output_backward!(
                                dW, db, dH,
                                history, weights, G
                            )

                            @test isapprox(
                                dW,
                                expected.output_weight_grads;
                                    rtol=tolerance,
                                    atol=tolerance
                            )

                            @test isapprox(
                                db,
                                expected.output_bias_grads;
                                    rtol=tolerance,
                                    atol=tolerance
                            )

                            @test isapprox(
                                dH,
                                expected.hidden_gradients;
                                    rtol=tolerance,
                                    atol=tolerance
                            )

                            @test all(iszero, @view dH[:, 1])

                            @test all(isfinite, dW)
                            @test all(isfinite, db)
                            @test all(isfinite, dH)

                            @test map(pointer, (dW, db, dH)) ==
                            pointers

                            @test history == original_history
                            @test G == original_G
                            @test weights == original_weights

                        end

                    end

                end

            end

            @testset "Initial hidden-state exclusion" begin

                rng = MersenneTwister(329)

                V, H, L = 7, 5, 4

                history = randn(rng, T, H, L + 1)
                weights = randn(rng, T, V, H)
                G = randn(rng, T, V, L)

                A = SyntherisML.rnn_output_backward(
                    history, weights, G
                )

                history[:, 1] .= T(1000)

                B = SyntherisML.rnn_output_backward(
                    history, weights, G
                )

                @test A == B

            end

            @testset "Empty sequence" begin

                V, H = 7, 5

                history = ones(T, H, 1)
                weights = ones(T, V, H)
                G = zeros(T, V, 0)

                dW = fill(T(NaN), V, H)
                db = fill(T(NaN), V)
                dH = fill(T(NaN), H, 1)

                SyntherisML.rnn_output_backward!(
                    dW, db, dH, history, weights, G
                )

                @test all(iszero, dW)
                @test all(iszero, db)
                @test all(iszero, dH)

            end

            @testset "Validation before mutation" begin

                V, H, L = 7, 5, 4

                history = zeros(T, H, L + 1)
                weights = zeros(T, V, H)
                G = zeros(T, V, L)

                dW = fill(T(-42), V, H)
                db = fill(T(-42), V)
                dH = fill(T(-42), H, L + 1)

                @test_throws DimensionMismatch SyntherisML.rnn_output_backward!(
                    dW, db, dH,
                    history, weights, zeros(T, V, L + 1)
                )

                @test_throws DimensionMismatch SyntherisML.rnn_output_backward!(
                    dW, db, dH,
                    history, zeros(T, V, H + 1), G
                )

                @test_throws DimensionMismatch SyntherisML.rnn_output_backward!(
                    dW, zeros(T, V + 1), dH,
                    history, weights, G
                )

                for invalid in (T(NaN), T(Inf), T(-Inf))

                    for invalid_buffer in 1:3

                        sources = (
                        copy(history),
                        copy(weights),
                        copy(G)
                        )

                        sources[invalid_buffer][end] = invalid

                        @test_throws ArgumentError SyntherisML.rnn_output_backward!(
                            dW, db, dH, sources...
                        )

                    end

                end

                @test all(==(T(-42)), dW)
                @test all(==(T(-42)), db)
                @test all(==(T(-42)), dH)

            end

            @testset "Aliasing protection" begin

                V, H, L = 2, 2, 1

                history = ones(T, H, L + 1)
                weights = ones(T, V, H)
                G = ones(T, V, L)

                db = fill(T(-42), V)
                dH = fill(T(-42), H, L + 1)

                original_weights = copy(weights)

                @test_throws ArgumentError SyntherisML.rnn_output_backward!(
                    weights, db, dH, history, weights, G
                )

                @test weights == original_weights
                @test all(==(T(-42)), db)
                @test all(==(T(-42)), dH)

                shared = fill(T(-42), 2, 2)

                @test_throws ArgumentError SyntherisML.rnn_output_backward!(
                    shared, db, shared, history, weights, G
                )

                @test all(==(T(-42)), shared)

            end

        end

    end

end


@testset "Output projection finite differences" begin

    rng = MersenneTwister(330)

    V, H, L = 5, 3, 4

    history = randn(rng, Float64, H, L + 1)
    weights = randn(rng, Float64, V, H)
    bias = randn(rng, Float64, V)

    G = randn(rng, Float64, V, L)

    dW = zeros(Float64, V, H)
    db = zeros(Float64, V)
    dH = zeros(Float64, H, L + 1)

    SyntherisML.rnn_output_backward!(
        dW, db, dH, history, weights, G
    )

    objective() = dot(
        G,
        SyntherisML.rnn_sequence_logits(
            history, weights, bias
        )
    )

    epsilon = 1e-6

    maximum_error = 0.0

    for (parameter, analytical) in (
    (weights, dW),
    (bias, db),
    (history, dH)
    )

        for i in eachindex(parameter)

            original = parameter[i]

            parameter[i] = original + epsilon

            positive = objective()

            parameter[i] = original - epsilon

            negative = objective()

            parameter[i] = original

            numerical = (
            positive - negative
            ) / (2 * epsilon)

            error = abs(analytical[i] - numerical)

            maximum_error = max(maximum_error, error)

            @test isapprox(
                analytical[i],
                numerical;
                    rtol=1e-6,
                    atol=1e-8
            )

        end

    end

    println(
        "Maximum output backward gradient error: ",
        maximum_error
    )

end
