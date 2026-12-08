
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Complete recurrent model finite differences" begin

    rng = MersenneTwister(335)

    T = Float64

    V, D, H, L = 7, 3, 5, 5

    parameters =
    SyntherisML.rnn_initialize_parameters(
        rng, T, V, D, H
    )

    tokens = UInt8.([0, 6, 0, 2, 6])
    targets = UInt8.([6, 0, 2, 6, 1])

    initial_hidden = T(0.1) .* randn(rng, T, H)

    # =============================================
    # FORWARD PROPAGATION
    # =============================================

    inputs = Matrix{T}(undef, D, L)
    history = Matrix{T}(undef, H, L + 1)
    logits = Matrix{T}(undef, V, L)

    SyntherisML.rnn_language_forward!(
        inputs,
        history,
        logits,
        parameters,
        tokens,
        initial_hidden
    )

    # =============================================
    # LOSS AND LOGIT GRADIENTS
    # =============================================

    logit_grads = Matrix{T}(undef, V, L)

    loss = SyntherisML.rnn_language_loss!(
        logit_grads,
        logits,
        targets
    )

    # =============================================
    # COMPLETE ANALYTICAL BACKWARD PASS
    # =============================================

    workspace = SyntherisML.RNNBackwardWorkspace(
        T, D, H, L
    )

    dE = Matrix{T}(undef, D, V)
    dWy = Matrix{T}(undef, V, H)
    dby = Vector{T}(undef, V)
    dH = Matrix{T}(undef, H, L + 1)

    SyntherisML.rnn_language_backward!(
        workspace,
        dE,
        dWy,
        dby,
        dH,
        parameters,
        tokens,
        inputs,
        history,
        logit_grads
    )

    # =============================================
    # INDEPENDENT NUMERICAL OBJECTIVE
    # =============================================

    function objective()

        result = SyntherisML.rnn_language_forward(
            parameters,
            tokens,
            initial_hidden
        )

        return SyntherisML.rnn_language_loss(
            result.logits,
            targets
        )

    end

    @test isapprox(
        loss, objective();
            rtol=1e-12,
            atol=1e-12
    )

    names = (
    :embeddings,
    :input_weights,
    :recurrent_weights,
    :hidden_bias,
    :output_weights,
    :output_bias,
    :initial_hidden
    )

    parameter_buffers = (
    values(parameters)...,
    initial_hidden
    )

    analytical_buffers = (
    dE,
    workspace.input_weight_grads,
    workspace.recurrent_weight_grads,
    workspace.hidden_bias_grads,
    dWy,
    dby,
    workspace.initial_hidden_grads
    )

    epsilon = 1e-6

    global_maximum_error = 0.0
    derivatives_checked = 0

    println()
    println("=== FULL MODEL GRADIENT CERTIFICATION ===")
    println("Initial loss: ", loss)

    # =============================================
    # CENTRAL FINITE DIFFERENCES
    # =============================================

    for (name, parameter, analytical) in zip(
        names,
        parameter_buffers,
        analytical_buffers
    )

        maximum_error = 0.0

        @test size(parameter) == size(analytical)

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

            error = abs(
                analytical[i] - numerical
            )

            maximum_error = max(
                maximum_error, error
            )

            derivatives_checked += 1

            @test isapprox(
                analytical[i],
                numerical;
                    rtol=1e-6,
                    atol=1e-8
            )

        end

        global_maximum_error = max(
            global_maximum_error,
            maximum_error
        )

        println(
            name,
            " | derivatives: ",
            length(parameter),
            " | maximum error: ",
            maximum_error
        )

    end

    @test derivatives_checked == 113

    println()
    println("Derivatives checked: ", derivatives_checked)
    println("Forward evaluations: ", 2 * derivatives_checked)
    println("Global maximum error: ", global_maximum_error)

end
