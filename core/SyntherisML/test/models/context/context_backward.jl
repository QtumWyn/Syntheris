
using Test
using SyntherisML
using Random
using LinearAlgebra

@testset "Complete context backward pass · 26.9" begin
    rng = MersenneTwister(42)

    V = 5
    D = 3
    C = 2
    B = 3
    F = 4

    E = 0.1 .* randn(rng, Float64, V, D)

    W1 = 0.1 .* randn(rng, Float64, F, C * D)
    b1 = zeros(Float64, F)

    W2 = 0.1 .* randn(rng, Float64, V, F)
    b2 = zeros(Float64, V)

    X = Int32.([
        0  1  2
        1  0  3
    ])

    y = Int32.([2, 3, 4])

    E_original = copy(E)
    W1_original = copy(W1)
    b1_original = copy(b1)
    W2_original = copy(W2)
    b2_original = copy(b2)

    f = SyntherisML.context_backward

    result = f(E, W1, b1, W2, b2, X, y)

    @testset "Return structure" begin
        @test result isa NamedTuple
        @test keys(result) == (
        :loss,
        :embedding_grads,
        :hidden_weight_grads,
        :hidden_bias_grads,
        :output_weight_grads,
        :output_bias_grads
        )
    end

    @testset "Gradient dimensions" begin
        @test size(result.embedding_grads) == size(E)
        @test size(result.hidden_weight_grads) == size(W1)
        @test size(result.hidden_bias_grads) == size(b1)
        @test size(result.output_weight_grads) == size(W2)
        @test size(result.output_bias_grads) == size(b2)
    end

    @testset "Numerical validity" begin
        @test isfinite(result.loss)
        @test result.loss > 0
        @test all(isfinite, result.embedding_grads)
        @test all(isfinite, result.hidden_weight_grads)
        @test all(isfinite, result.hidden_bias_grads)
        @test all(isfinite, result.output_weight_grads)
        @test all(isfinite, result.output_bias_grads)
    end

    @testset "Parameter immutability" begin
        @test E == E_original
        @test W1 == W1_original
        @test b1 == b1_original
        @test W2 == W2_original
        @test b2 == b2_original
    end

    @testset "Independent component parity" begin
        H = SyntherisML.gather_context_embeddings(E, X)

        Q = SyntherisML.context_hidden_activations(
            H, W1, b1
        )

        Z = SyntherisML.context_output_logits(
            Q, W2, b2
        )

        expected_loss =
        SyntherisML.batch_cross_entropy_loss(Z, y)

        G = SyntherisML.batch_logit_gradients(Z, y)

        hidden_deltas =
        SyntherisML.context_hidden_gradients(
            Q, W2, G
        )

        hidden_grads =
        SyntherisML.context_hidden_parameter_gradients(
            H, W1, hidden_deltas
        )

        expected_embedding_grads =
        SyntherisML.context_embedding_gradients(
            hidden_grads.context_grads, X, V
        )

        @test result.loss ≈ expected_loss
        @test result.output_weight_grads ≈ (G * Q') ./ B
        @test result.output_bias_grads ≈ vec(sum(G; dims=2)) ./ B
        @test result.hidden_weight_grads ≈ hidden_grads.weight_grads
        @test result.hidden_bias_grads ≈ hidden_grads.bias_grads
        @test result.embedding_grads ≈ expected_embedding_grads
    end

    @testset "Embedding sparsity" begin
        # Token 4 is absent from contexts,
        # although it occurs in targets.

        @test all(iszero, result.embedding_grads[5, :])

        @test norm(result.embedding_grads) > 0
    end

    @testset "Float32 compatibility" begin
        result32 = f(
            Float32.(E),
            Float32.(W1),
            Float32.(b1),
            Float32.(W2),
            Float32.(b2),
            X,
            y
        )

        @test eltype(result32.embedding_grads) == Float32
        @test eltype(result32.hidden_weight_grads) == Float32
        @test eltype(result32.hidden_bias_grads) == Float32
        @test eltype(result32.output_weight_grads) == Float32
        @test eltype(result32.output_bias_grads) == Float32

        @test isapprox(
            result32.loss, result.loss;
                atol=1e-6, rtol=1e-6
        )
    end

    @testset "Validation" begin
        @test_throws DimensionMismatch f(
            E, W1, b1, W2, b2, X, y[1:2]
        )

        @test_throws DimensionMismatch f(
            E, W1[:, 1:5], b1, W2, b2, X, y
        )

        @test_throws DimensionMismatch f(
            E, W1, b1[1:3], W2, b2, X, y
        )

        @test_throws DimensionMismatch f(
            E, W1, b1, W2[:, 1:3], b2, X, y
        )

        @test_throws DimensionMismatch f(
            E, W1, b1, W2[1:4, :], b2, X, y
        )

        @test_throws DimensionMismatch f(
            E, W1, b1, W2, b2[1:4], X, y
        )

        @test_throws ArgumentError f(
            E, W1, b1, W2, b2,
            fill(Int32(-1), C, B), y
        )

        @test_throws ArgumentError f(
            E, W1, b1, W2, b2,
            X, Int32.([2, 3, V])
        )
    end
end

@testset "Fused softmax model integration · 27.1L" begin

    for T in (Float32, Float64)

        rng = MersenneTwister(2026)

        V = 17
        C = 4
        D = 8
        F = 16
        B = 7

        tolerance = T === Float32 ? 1e-6 : 1e-12

        E = randn(rng, T, V, D) .* T(0.05)
        W1 = randn(rng, T, F, C * D) .* T(0.05)
        b1 = zeros(T, F)
        W2 = randn(rng, T, V, F) .* T(0.05)
        b2 = zeros(T, V)

        X = Int32.(rand(rng, 0:(V - 1), C, B))
        y = Int32.(rand(rng, 0:(V - 1), B))

        original_parameters = deepcopy(
            (E, W1, b1, W2, b2)
        )

        original_X = copy(X)
        original_y = copy(y)

        # Reference forward pass.

        H = SyntherisML.gather_context_embeddings(
            E, X
        )

        Q = SyntherisML.context_hidden_activations(
            H, W1, b1
        )

        Z = SyntherisML.context_output_logits(
            Q, W2, b2
        )

        # Reference loss and logit gradients.

        reference_loss =
        SyntherisML.batch_cross_entropy_loss(
            Z, y
        )

        reference_G =
        SyntherisML.batch_logit_gradients(
            Z, y
        )

        # Reference output parameter gradients.

        reference_dW2 = (reference_G * Q') ./ T(B)

        reference_db2 = vec(
            sum(reference_G; dims=2)
        ) ./ T(B)

        # Reference hidden gradients.

        reference_delta =
        SyntherisML.context_hidden_gradients(
            Q, W2, reference_G
        )

        reference_hidden =
        SyntherisML.context_hidden_parameter_gradients(
            H, W1, reference_delta
        )

        reference_dE =
        SyntherisML.context_embedding_gradients(
            reference_hidden.context_grads,
            X,
            V
        )

        # Integrated backward pass.

        result = SyntherisML.context_backward(
            E, W1, b1, W2, b2, X, y
        )

        # Numerical correctness.

        @test isapprox(
            result.loss,
            reference_loss;
                atol=tolerance,
                rtol=tolerance
        )

        @test isapprox(
            result.output_weight_grads,
            reference_dW2;
                atol=tolerance,
                rtol=tolerance
        )

        @test isapprox(
            result.output_bias_grads,
            reference_db2;
                atol=tolerance,
                rtol=tolerance
        )

        @test isapprox(
            result.hidden_weight_grads,
            reference_hidden.weight_grads;
                atol=tolerance,
                rtol=tolerance
        )

        @test isapprox(
            result.hidden_bias_grads,
            reference_hidden.bias_grads;
                atol=tolerance,
                rtol=tolerance
        )

        @test isapprox(
            result.embedding_grads,
            reference_dE;
                atol=tolerance,
                rtol=tolerance
        )

        # Mutation safety.

        @test E == original_parameters[1]
        @test W1 == original_parameters[2]
        @test b1 == original_parameters[3]
        @test W2 == original_parameters[4]
        @test b2 == original_parameters[5]

        @test X == original_X
        @test y == original_y

        # Gradient dimensions.

        @test size(result.embedding_grads) == size(E)
        @test size(result.hidden_weight_grads) == size(W1)
        @test size(result.hidden_bias_grads) == size(b1)
        @test size(result.output_weight_grads) == size(W2)
        @test size(result.output_bias_grads) == size(b2)

        # Numerical validity.

        @test isfinite(result.loss)
        @test all(isfinite, result.embedding_grads)
        @test all(isfinite, result.hidden_weight_grads)
        @test all(isfinite, result.hidden_bias_grads)
        @test all(isfinite, result.output_weight_grads)
        @test all(isfinite, result.output_bias_grads)

    end

end
@testset "Workspace-based backpropagation · 27.2G.1" begin

    f = SyntherisML.context_backward!

    function fixture(T=Float64; capacity=32)

        rng = MersenneTwister(2721)

        V, C, D, F = 17, 4, 8, 16

        E = T(0.1) .* randn(rng, T, V, D)
        W1 = T(0.1) .* randn(rng, T, F, C * D)
        b1 = T(0.1) .* randn(rng, T, F)
        W2 = T(0.1) .* randn(rng, T, V, F)
        b2 = T(0.1) .* randn(rng, T, V)

        workspace = SyntherisML.ContextWorkspace(
            T, V, C, D, F, capacity
        )

        X = Int32.(
            rand(rng, 0:(V - 1), C, capacity)
        )

        y = Int32.(
            rand(rng, 0:(V - 1), capacity)
        )

        return workspace, (E, W1, b1, W2, b2), X, y

    end

    function gradient_buffers(w)

        return (
        w.embedding_grads,
        w.hidden_weight_grads,
        w.hidden_bias_grads,
        w.output_weight_grads,
        w.output_bias_grads
        )

    end

    function intermediate_buffers(w)

        return (
        w.context_features,
        w.hidden_representations,
        w.logits,
        w.logit_grads,
        w.hidden_grads,
        w.context_grads
        )

    end

    function reference_gradients(result)

        return (
        result.embedding_grads,
        result.hidden_weight_grads,
        result.hidden_bias_grads,
        result.output_weight_grads,
        result.output_bias_grads
        )

    end

    @testset "Complete numerical parity" begin

        for T in (Float32, Float64)

            w, params, X, y = fixture(T)

            originals = deepcopy(params)
            original_X = copy(X)
            original_y = copy(y)

            tolerance = T === Float32 ? 2e-6 : 1e-12

            reference = SyntherisML.context_backward(
                params..., X, y
            )

            # Poison every computational buffer.

            for buffer in (
            intermediate_buffers(w)...,
            gradient_buffers(w)...
            )
                fill!(buffer, T(NaN))
            end

            loss = f(w, params..., X, y)

            @test loss isa Float64
            @test isfinite(loss)
            @test loss > 0

            @test isapprox(
                loss, reference.loss;
                    atol=tolerance, rtol=tolerance
            )

            actual = gradient_buffers(w)
            expected = reference_gradients(reference)

            for i in eachindex(actual)

                @test size(actual[i]) == size(expected[i])

                @test eltype(actual[i]) === T

                @test all(isfinite, actual[i])

                @test isapprox(
                    actual[i], expected[i];
                        atol=tolerance, rtol=tolerance
                )

            end

            @test params == originals
            @test X == original_X
            @test y == original_y

        end

    end

    @testset "Forward intermediate parity" begin

        w, params, X, y = fixture(Float64)

        E, W1, b1, W2, b2 = params

        expected_H = SyntherisML.gather_context_embeddings(
            E, X
        )

        expected_Q = SyntherisML.context_hidden_activations(
            expected_H, W1, b1
        )

        expected_Z = SyntherisML.context_output_logits(
            expected_Q, W2, b2
        )

        expected_G = SyntherisML.batch_logit_gradients(
            expected_Z, y
        )

        expected_Δ = SyntherisML.context_hidden_gradients(
            expected_Q, W2, expected_G
        )

        expected_dH = W1' * expected_Δ

        f(w, params..., X, y)

        @test w.context_features == expected_H

        @test w.hidden_representations ≈ expected_Q

        @test w.logits ≈ expected_Z

        @test w.logit_grads ≈ expected_G

        @test w.hidden_grads ≈ expected_Δ

        @test w.context_grads ≈ expected_dH

    end

    @testset "Partial batches and persistent storage" begin

        for T in (Float32, Float64)

            w, params, X, y = fixture(T)

            capacity = w.batch_capacity

            buffers = (
            intermediate_buffers(w)...,
            gradient_buffers(w)...
            )

            original_pointers = map(pointer, buffers)

            original_bytes =
            SyntherisML.workspace_buffer_bytes(w)

            tolerance = T === Float32 ? 2e-6 : 1e-12

            for B in (32, 7, 1, 19, 32)

                batch_X = @view X[:, 1:B]
                batch_y = @view y[1:B]

                for buffer in intermediate_buffers(w)
                    fill!(buffer, T(NaN))
                end

                reference = SyntherisML.context_backward(
                    params..., batch_X, batch_y
                )

                loss = f(
                    w, params..., batch_X, batch_y
                )

                @test isapprox(
                    loss, reference.loss;
                        atol=tolerance, rtol=tolerance
                )

                actual = gradient_buffers(w)
                expected = reference_gradients(reference)

                for i in eachindex(actual)

                    @test isapprox(
                        actual[i], expected[i];
                            atol=tolerance, rtol=tolerance
                    )

                end

                for buffer in intermediate_buffers(w)

                    active = @view buffer[:, 1:B]

                    @test all(isfinite, active)

                    if B < capacity

                        inactive =
                        @view buffer[:, (B + 1):capacity]

                        @test all(isnan, inactive)

                    end

                end

                current_buffers = (
                intermediate_buffers(w)...,
                gradient_buffers(w)...
                )

                @test map(pointer, current_buffers) ==
                original_pointers

                @test SyntherisML.workspace_buffer_bytes(w) ==
                original_bytes

            end

        end

    end

    @testset "Repeated calls do not accumulate gradients" begin

        w, params, X, y = fixture(Float64)

        first_loss = f(w, params..., X, y)

        first_grads = map(copy, gradient_buffers(w))

        for _ in 1:5

            loss = f(w, params..., X, y)

            @test loss ≈ first_loss

            current_grads = gradient_buffers(w)

            for i in eachindex(current_grads)

                @test current_grads[i] ≈ first_grads[i]

            end

        end

    end

    @testset "Batch normalization invariant" begin

        w, params, X, y = fixture(Float64)

        single_X = X[:, 1:1]
        single_y = y[1:1]

        single_loss = f(
            w, params..., single_X, single_y
        )

        single_grads = map(copy, gradient_buffers(w))

        for B in (2, 8, 32)

            repeated_X = repeat(single_X, 1, B)
            repeated_y = repeat(single_y, B)

            repeated_loss = f(
                w, params..., repeated_X, repeated_y
            )

            @test isapprox(
                repeated_loss, single_loss;
                    atol=1e-12, rtol=1e-12
            )

            repeated_grads = gradient_buffers(w)

            for i in eachindex(repeated_grads)

                @test isapprox(
                    repeated_grads[i], single_grads[i];
                        atol=1e-12, rtol=1e-12
                )

            end

        end

    end

    @testset "Unused embedding rows are cleared" begin

        w, params, X, y = fixture(Float32)

        fill!(X, Int32(0))

        f(w, params..., X, y)

        @test all(iszero, w.embedding_grads[2:end, :])

        @test any(
            x -> !iszero(x),
            w.embedding_grads[1, :]
        )

        fill!(X, Int32(1))

        f(w, params..., X, y)

        @test all(iszero, w.embedding_grads[1, :])

        @test all(iszero, w.embedding_grads[3:end, :])

        @test any(
            x -> !iszero(x),
            w.embedding_grads[2, :]
        )

    end

    @testset "Independent finite differences" begin

        rng = MersenneTwister(2722)

        V, C, D, F, B = 4, 2, 2, 3, 3

        E = 0.1 .* randn(rng, Float64, V, D)
        W1 = 0.1 .* randn(rng, Float64, F, C * D)
        b1 = 0.1 .* randn(rng, Float64, F)
        W2 = 0.1 .* randn(rng, Float64, V, F)
        b2 = 0.1 .* randn(rng, Float64, V)

        params = (E, W1, b1, W2, b2)

        originals = deepcopy(params)

        X = Int32.([
            0 1 0;
            2 0 3
        ])

        y = Int32.([1, 2, 3])

        w = SyntherisML.ContextWorkspace(
            Float64, V, C, D, F, B
        )

        f(w, params..., X, y)

        analytical = map(copy, gradient_buffers(w))

        function loss_at(candidate_params)

            e, w1, bias1, w2, bias2 = candidate_params

            candidate_features =
            SyntherisML.gather_context_embeddings(e, X)

            candidate_hidden = tanh.(
                w1 * candidate_features .+
                reshape(bias1, :, 1)
            )

            candidate_logits =
            w2 * candidate_hidden .+
            reshape(bias2, :, 1)

            return SyntherisML.batch_cross_entropy_loss(
                candidate_logits, y
            )

        end

        epsilon = 1e-6

        for p in eachindex(params)

            parameter = params[p]

            for index in eachindex(parameter)

                original = parameter[index]

                numerical = try

                    parameter[index] = original + epsilon
                    plus_loss = loss_at(params)

                    parameter[index] = original - epsilon
                    minus_loss = loss_at(params)

                    (plus_loss - minus_loss) / (2 * epsilon)

                finally

                    parameter[index] = original

                end

                @test isapprox(
                    analytical[p][index],
                    numerical;
                        atol=5e-7,
                        rtol=2e-5
                )

            end

        end

        @test params == originals

    end

    @testset "Invalid inputs do not mutate buffers" begin

        w, params, X, y = fixture(Float32)

        E, W1, b1, W2, b2 = params

        buffers = (
        intermediate_buffers(w)...,
        gradient_buffers(w)...
        )

        for buffer in buffers
            fill!(buffer, 42.0f0)
        end

        @test_throws DimensionMismatch f(
            w, params..., X, y[1:end-1]
        )

        bad_X = copy(X)
        bad_X[end] = -1

        @test_throws ArgumentError f(
            w, params..., bad_X, y
        )

        bad_y = copy(y)
        bad_y[end] = Int32(w.vocabulary_size)

        @test_throws ArgumentError f(
            w, params..., X, bad_y
        )

        oversized_X = repeat(X, 1, 2)
        oversized_y = repeat(y, 2)

        @test_throws DimensionMismatch f(
            w, params..., oversized_X, oversized_y
        )

        @test_throws ArgumentError f(
            w, params..., X[:, 1:0], y[1:0]
        )

        @test_throws DimensionMismatch f(
            w, E, W1, b1, W2,
            zeros(Float32, length(b2) + 1),
            X, y
        )

        @test_throws DimensionMismatch f(
            w, E, W1,
            zeros(Float32, length(b1) + 1),
            W2, b2, X, y
        )

        for buffer in buffers
            @test all(==(42.0f0), buffer)
        end

    end

    @testset "Workspace dimension compatibility" begin

        w, params, X, y = fixture(Float32)

        V = w.vocabulary_size
        C = w.context_length
        D = w.embedding_dim
        F = w.hidden_units
        B = w.batch_capacity

        for dimensions in (
        (V + 1, C, D, F, B),
        (V, C + 1, D, F, B),
        (V, C, D + 1, F, B),
        (V, C, D, F + 1, B),
        (V, C, D, F, B - 1)
        )

            incompatible = SyntherisML.ContextWorkspace(
                Float32, dimensions...
            )

            @test_throws DimensionMismatch f(
                incompatible, params..., X, y
            )

        end

    end

    @testset "Workspace and parameter alias protection" begin

        w, params, X, y = fixture(Float32)

        E, W1, b1, W2, b2 = params

        @test_throws ArgumentError f(
            w, w.embedding_grads, W1, b1, W2, b2, X, y
        )

        @test_throws ArgumentError f(
            w, E, w.hidden_weight_grads, b1, W2, b2, X, y
        )

        @test_throws ArgumentError f(
            w, E, W1, w.hidden_bias_grads, W2, b2, X, y
        )

        @test_throws ArgumentError f(
            w, E, W1, b1, w.output_weight_grads, b2, X, y
        )

        @test_throws ArgumentError f(
            w, E, W1, b1, W2, w.output_bias_grads, X, y
        )

    end

end