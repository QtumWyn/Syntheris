
using Test
using Random
using SyntherisML

@testset "Recurrent sequence finite-difference certification" begin

    T = Float64

    rng = MersenneTwister(287)

    D, H = 3, 2

    epsilon = 1e-5
    relative_tolerance = 1e-6
    absolute_tolerance = 1e-8

    maximum_error = Ref(0.0)

    # =============================================
    # INDEPENDENT SCALAR OBJECTIVE
    # =============================================

    function sequence_gradient_objective(parameters, upstream)

        history = SyntherisML.rnn_sequence_forward(
            parameters...
        )

        return sum(upstream .* history)

    end

    # =============================================
    # FINITE-DIFFERENCE CERTIFICATION
    # =============================================

    for L in (0, 1, 4, 7)

        @testset "Sequence length $L" begin

            X = randn(rng, T, D, L)
            h0 = randn(rng, T, H)

            Wx = T(0.1) .* randn(rng, T, H, D)
            Wh = T(0.1) .* randn(rng, T, H, H)

            bias = T(0.1) .* randn(rng, T, H)

            parameters = (X, h0, Wx, Wh, bias)

            history = SyntherisML.rnn_sequence_forward(
                parameters...
            )

            for supervision in (:all_states, :final_state)

                @testset "$supervision" begin

                    upstream = randn(rng, T, H, L + 1)

                    if supervision === :final_state

                        # Suppress direct gradients from every
                        # state except the final hidden state.

                        upstream[:, 1:L] .= zero(T)

                    end

                    # =========================================
                    # ANALYTICAL GRADIENTS
                    # =========================================

                    grads = SyntherisML.rnn_sequence_backward(
                        X,
                        history,
                        Wx,
                        Wh,
                        upstream
                    )

                    analytical = (
                    grads.input_grads,
                    grads.initial_hidden_grads,
                    grads.input_weight_grads,
                    grads.recurrent_weight_grads,
                    grads.hidden_bias_grads
                    )

                    names = (
                    "Inputs",
                    "Initial hidden state",
                    "Input weights",
                    "Recurrent weights",
                    "Hidden bias"
                    )

                    # =========================================
                    # NUMERICAL GRADIENTS
                    # =========================================

                    for group in eachindex(parameters)

                        @testset "$(names[group])" begin

                            for index in eachindex(parameters[group])

                                positive = deepcopy(parameters)
                                negative = deepcopy(parameters)

                                positive[group][index] += epsilon
                                negative[group][index] -= epsilon

                                positive_loss = sequence_gradient_objective(
                                    positive, upstream
                                )

                                negative_loss = sequence_gradient_objective(
                                    negative, upstream
                                )

                                numerical = (
                                positive_loss - negative_loss
                                ) / (2 * epsilon)

                                actual = analytical[group][index]

                                error = abs(actual - numerical)

                                maximum_error[] = max(
                                    maximum_error[],
                                    error
                                )

                                @test isapprox(
                                    actual,
                                    numerical;
                                        rtol=relative_tolerance,
                                        atol=absolute_tolerance
                                )

                            end

                        end

                    end

                end

            end

        end

    end

    println(
        "BPTT maximum absolute gradient error: ",
        maximum_error[]
    )

end
