using Test
using Random
using LinearAlgebra
using SyntherisML

function gru_training_test_arrays(parameters::NamedTuple)
    return (
    parameters.embeddings,
    values(parameters.gru)...,
    parameters.output_weights,
    parameters.output_bias
    )
end


@testset "Complete GRU training step" begin

    # =============================================
    # WORKSPACE STRUCTURE AND MEMORY
    # =============================================

    @testset "Training workspace" begin

        for T in (Float32, Float64)

            for (V, D, H, L) in (
            (1, 1, 1, 1),
            (7, 3, 5, 4),
            (17, 8, 16, 32),
            (256, 32, 128, 128)
            )

                workspace =
                SyntherisML.GRUTrainingWorkspace(
                    T, V, D, H, L
                )

                @test workspace.vocabulary_size == V
                @test workspace.embedding_dim == D
                @test workspace.hidden_dim == H
                @test workspace.sequence_length == L

                forward = workspace.forward_workspace
                backward = workspace.backward_workspace

                buffers = (
                SyntherisML._gru_language_forward_buffers(
                    forward
                )...,
                SyntherisML._gru_language_backward_buffers(
                    backward
                )...
                )

                @test length(buffers) == 33

                @test SyntherisML.workspace_buffer_bytes(
                    workspace
                ) == sum(sizeof, buffers)

                @test SyntherisML.workspace_buffer_bytes(
                    workspace
                ) == (
                SyntherisML.workspace_buffer_bytes(forward) +
                SyntherisML.workspace_buffer_bytes(backward)
                )

                for buffer in buffers
                    @test eltype(buffer) === T
                end

                for i in eachindex(buffers)
                    for j in (i+1):length(buffers)

                        @test !Base.mightalias(
                            buffers[i],
                            buffers[j]
                        )

                    end
                end

            end
        end
    end


    # =============================================
    # PARAMETER ENUMERATION
    # =============================================

    @testset "Borrowed parameter arrays" begin

        for T in (Float32, Float64)

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, 7, 3, 5;
                rng=MersenneTwister(471)
            )

            expected = gru_training_test_arrays(parameters)

            actual =
            SyntherisML._gru_language_parameter_arrays(
                parameters
            )

            @test length(actual) == 12

            for (a, b) in zip(actual, expected)
                @test a === b
            end

        end
    end


    # =============================================
    # INDEPENDENT PARAMETER UPDATE CERTIFICATION
    # =============================================

    @testset "Reference SGD update parity" begin

        for T in (Float32, Float64)

            V, D, H, L = 7, 3, 5, 4

            for threshold in (1e6, 0.01)

                @testset "$T threshold=$threshold" begin

                    rng = MersenneTwister(472)

                    parameters =
                    SyntherisML.initialize_gru_language_model(
                        T, V, D, H;
                        rng=rng
                    )

                    reference_parameters = deepcopy(parameters)

                    tokens = Int32.([0, 2, 0, 6])
                    targets = Int32.([2, 0, 6, 1])

                    initial_hidden = T.([
                        0.1, -0.2, 0.3, -0.1, 0.2
                    ])

                    original_tokens = copy(tokens)
                    original_targets = copy(targets)
                    original_hidden = copy(initial_hidden)

                    rate = T(0.05)

                    forward =
                    SyntherisML.gru_language_forward(
                        reference_parameters,
                        tokens,
                        initial_hidden
                    )

                    reference =
                    SyntherisML.gru_language_backward(
                        reference_parameters,
                        tokens,
                        targets,
                        forward.inputs,
                        forward.forward,
                        forward.logits
                    )

                    reference_gradients =
                    gru_training_test_arrays(
                        reference.parameter_grads
                    )

                    # Independent norm calculation.
                    squared_norm = 0.0

                    for gradient in reference_gradients
                        for value in gradient
                            squared_norm += Float64(value)^2
                        end
                    end

                    expected_norm = sqrt(squared_norm)

                    factor = iszero(expected_norm) ?
                    1.0 :
                    min(1.0, threshold / expected_norm)

                    expected_parameters =
                    gru_training_test_arrays(
                        reference_parameters
                    )

                    # Independently perform the expected update.
                    # Do not call our production SGD helper.

                    for (parameter, gradient) in zip(
                        expected_parameters,
                        reference_gradients
                    )

                        for i in eachindex(parameter, gradient)

                            clipped = T(
                                Float64(gradient[i]) * factor
                            )

                            parameter[i] = fma(
                                -rate,
                                clipped,
                                parameter[i]
                            )

                        end
                    end

                    workspace =
                    SyntherisML.GRUTrainingWorkspace(
                        T, V, D, H, L
                    )

                    buffers = (
                    SyntherisML._gru_language_forward_buffers(
                        workspace.forward_workspace
                    )...,
                    SyntherisML._gru_language_backward_buffers(
                        workspace.backward_workspace
                    )...
                    )

                    buffer_pointers = map(pointer, buffers)

                    actual_parameters =
                    gru_training_test_arrays(parameters)

                    parameter_pointers =
                    map(pointer, actual_parameters)

                    # Ensure every destination can be reused
                    # regardless of its previous contents.

                    for buffer in buffers
                        fill!(buffer, T(NaN))
                    end

                    result = SyntherisML.gru_train_step!(
                        workspace,
                        parameters,
                        tokens,
                        targets,
                        initial_hidden;
                            learning_rate=rate,
                            max_norm=threshold
                    )

                    tolerance = T === Float32 ? 3e-6 : 1e-12

                    @test isapprox(
                        result.loss,
                        reference.loss;
                            atol=tolerance,
                            rtol=tolerance
                    )

                    @test isapprox(
                        result.gradient_norm,
                        expected_norm;
                            atol=tolerance,
                            rtol=tolerance
                    )

                    for (actual, expected) in zip(
                        actual_parameters,
                        expected_parameters
                    )

                        @test isapprox(
                            actual,
                            expected;
                                atol=tolerance,
                                rtol=tolerance
                        )

                        @test all(isfinite, actual)

                    end

                    # Inspect actual post-clipping gradients.

                    clipped_gradients =
                    SyntherisML.gru_language_parameter_grads(
                        workspace.backward_workspace
                    )

                    clipped_norm =
                    SyntherisML.global_gradient_norm(
                        gru_training_test_arrays(
                            clipped_gradients
                        )
                    )

                    @test clipped_norm <= threshold + tolerance

                    if threshold == 0.01
                        @test result.gradient_norm > threshold

                        @test isapprox(
                            clipped_norm,
                            threshold;
                                atol=tolerance,
                                rtol=tolerance
                        )
                    end

                    @test map(pointer, buffers) ==
                    buffer_pointers

                    @test map(pointer, actual_parameters) ==
                    parameter_pointers

                    @test tokens == original_tokens
                    @test targets == original_targets
                    @test initial_hidden == original_hidden

                end
            end
        end
    end


    # =============================================
    # CONTROLLED ONE-STEP LEARNING
    # =============================================

    @testset "Single-step learning" begin

        for T in (Float32, Float64)

            V, D, H, L = 8, 4, 8, 6

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=MersenneTwister(473)
            )

            workspace =
            SyntherisML.GRUTrainingWorkspace(
                T, V, D, H, L
            )

            tokens = Int32.([0, 1, 2, 0, 1, 2])
            targets = Int32.([1, 2, 0, 1, 2, 0])

            initial_hidden = zeros(T, H)

            original_parameters = deepcopy(parameters)

            before = SyntherisML.gru_language_forward(
                parameters,
                tokens,
                initial_hidden
            )

            initial_loss =
            SyntherisML.rnn_language_loss(
                before.logits,
                targets
            )

            result = SyntherisML.gru_train_step!(
                workspace,
                parameters,
                tokens,
                targets,
                initial_hidden;
                    learning_rate=0.05,
                    max_norm=5.0
            )

            after = SyntherisML.gru_language_forward(
                parameters,
                tokens,
                initial_hidden
            )

            updated_loss =
            SyntherisML.rnn_language_loss(
                after.logits,
                targets
            )

            tolerance = T === Float32 ? 3e-6 : 1e-12

            @test isfinite(result.loss)
            @test isfinite(result.gradient_norm)
            @test result.gradient_norm > 0

            @test isapprox(
                result.loss,
                initial_loss;
                    atol=tolerance,
                    rtol=tolerance
            )

            @test parameters != original_parameters

            @test updated_loss < initial_loss

            println(
                "$T single-step learning: ",
                initial_loss,
                " → ",
                updated_loss
            )

        end
    end


    # =============================================
    # REPEATED LEARNING AND WORKSPACE REUSE
    # =============================================

    @testset "Repeated GRU learning" begin

        for T in (Float32, Float64)

            V, D, H, L = 4, 4, 8, 8

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=MersenneTwister(474)
            )

            workspace =
            SyntherisML.GRUTrainingWorkspace(
                T, V, D, H, L
            )

            tokens = Int32.([
                0, 1, 2, 3,
                0, 1, 2, 3
            ])

            targets = Int32.([
                1, 2, 3, 0,
                1, 2, 3, 0
            ])

            initial_hidden = zeros(T, H)

            buffers = (
            SyntherisML._gru_language_forward_buffers(
                workspace.forward_workspace
            )...,
            SyntherisML._gru_language_backward_buffers(
                workspace.backward_workspace
            )...
            )

            pointers = map(pointer, buffers)

            before = SyntherisML.gru_language_forward(
                parameters,
                tokens,
                initial_hidden
            )

            initial_loss =
            SyntherisML.rnn_language_loss(
                before.logits,
                targets
            )

            for iteration in 1:200

                result = SyntherisML.gru_train_step!(
                    workspace,
                    parameters,
                    tokens,
                    targets,
                    initial_hidden;
                        learning_rate=0.1,
                        max_norm=5.0
                )

                @test isfinite(result.loss)
                @test isfinite(result.gradient_norm)

            end

            after = SyntherisML.gru_language_forward(
                parameters,
                tokens,
                initial_hidden
            )

            final_loss =
            SyntherisML.rnn_language_loss(
                after.logits,
                targets
            )

            @test final_loss < initial_loss

            @test map(pointer, buffers) == pointers

            @test all(
                buffer -> all(isfinite, buffer),
                gru_training_test_arrays(parameters)
            )

            println(
                "$T repeated GRU learning: ",
                initial_loss,
                " → ",
                final_loss
            )

        end
    end


    # =============================================
    # ZERO-GRADIENT TRAINING
    # =============================================

    @testset "Single-token vocabulary" begin

        for T in (Float32, Float64)

            V, D, H, L = 1, 3, 5, 4

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=MersenneTwister(475)
            )

            original = deepcopy(parameters)

            workspace =
            SyntherisML.GRUTrainingWorkspace(
                T, V, D, H, L
            )

            tokens = zeros(Int32, L)
            targets = zeros(Int32, L)
            initial_hidden = zeros(T, H)

            result = SyntherisML.gru_train_step!(
                workspace,
                parameters,
                tokens,
                targets,
                initial_hidden
            )

            @test iszero(result.loss)
            @test iszero(result.gradient_norm)
            @test parameters == original

        end
    end


    # =============================================
    # VALIDATION BEFORE MUTATION
    # =============================================

    @testset "Training validation" begin

        T = Float32

        V, D, H, L = 7, 3, 5, 4

        parameters =
        SyntherisML.initialize_gru_language_model(
            T, V, D, H;
            rng=MersenneTwister(476)
        )

        original = deepcopy(parameters)

        workspace =
        SyntherisML.GRUTrainingWorkspace(
            T, V, D, H, L
        )

        tokens = Int32.([0, 2, 0, 6])
        targets = Int32.([2, 0, 6, 1])

        initial_hidden = zeros(T, H)

        buffers = (
        SyntherisML._gru_language_forward_buffers(
            workspace.forward_workspace
        )...,
        SyntherisML._gru_language_backward_buffers(
            workspace.backward_workspace
        )...
        )

        for buffer in buffers
            fill!(buffer, T(42))
        end

        for invalid_rate in (
        0.0, -1.0, Inf, NaN
        )

            @test_throws ArgumentError SyntherisML.gru_train_step!(
                workspace,
                parameters,
                tokens,
                targets,
                initial_hidden;
                    learning_rate=invalid_rate
            )

        end

        for invalid_threshold in (
        0.0, -1.0, Inf, NaN
        )

            @test_throws ArgumentError SyntherisML.gru_train_step!(
                workspace,
                parameters,
                tokens,
                targets,
                initial_hidden;
                    max_norm=invalid_threshold
            )

        end

        @test_throws DimensionMismatch SyntherisML.gru_train_step!(
            workspace,
            parameters,
            tokens,
            targets[1:3],
            initial_hidden
        )

        @test_throws ArgumentError SyntherisML.gru_train_step!(
            workspace,
            parameters,
            tokens,
            Int32.([2, 0, 6, 7]),
            initial_hidden
        )

        @test_throws ArgumentError SyntherisML.gru_train_step!(
            workspace,
            parameters,
            Int32.([0, -1, 0, 6]),
            targets,
            initial_hidden
        )

        @test_throws ArgumentError SyntherisML.gru_train_step!(
            workspace,
            parameters,
            tokens,
            targets,
            fill(T(NaN), H)
        )

        # Two gates may not share parameter storage.

        aliased_gru = merge(
            parameters.gru,
            (;
            update_input_weights =
            parameters.gru.reset_input_weights
            )
        )

        aliased_parameters = merge(
            parameters,
            (; gru=aliased_gru)
        )

        @test_throws ArgumentError SyntherisML.gru_train_step!(
            workspace,
            aliased_parameters,
            tokens,
            targets,
            initial_hidden
        )

        @test parameters == original

        for buffer in buffers
            @test all(==(T(42)), buffer)
        end

        for dimensions in (
        (0, D, H, L),
        (V, 0, H, L),
        (V, D, 0, L),
        (V, D, H, 0)
        )

            @test_throws ArgumentError SyntherisML.GRUTrainingWorkspace(
                T, dimensions...
            )

        end

        @test_throws ArgumentError SyntherisML.GRUTrainingWorkspace(
            Float16, V, D, H, L
        )

    end


    # =============================================
    # SGD OVERFLOW PROTECTION
    # =============================================

    @testset "Numerical update preflight" begin

        for T in (Float32, Float64)

            parameters = (
            T.([1.0, 2.0]),
            T.([floatmax(T)])
            )

            gradients = (
            T.([0.1, 0.2]),
            T.([-floatmax(T)])
            )

            original = deepcopy(parameters)

            @test_throws ArgumentError SyntherisML._rnn_sgd_require_finite(
                parameters,
                gradients,
                T(2)
            )

            @test parameters == original

        end
    end


    # =============================================
    # STANDARD ARCHITECTURE MEMORY ACCOUNTING
    # =============================================

    @testset "Syntheris-0.4 training memory" begin

        workspace32 =
        SyntherisML.GRUTrainingWorkspace(
            Float32, 256, 32, 128, 128
        )

        workspace64 =
        SyntherisML.GRUTrainingWorkspace(
            Float64, 256, 32, 128, 128
        )

        @test SyntherisML.workspace_buffer_bytes(
            workspace32
        ) == 1302016

        @test SyntherisML.workspace_buffer_bytes(
            workspace64
        ) == 2604032

    end
end