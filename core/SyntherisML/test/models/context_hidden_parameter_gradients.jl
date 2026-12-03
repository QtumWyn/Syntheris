
using Test
using Random
using SyntherisML

@testset "Context hidden parameter gradients · 26.7" begin

    @testset "Hand-calculated gradients" begin
        H = Float32.([
            1  2  0
            0 -1  3
        ])

        W1 = Float32.([
            1.0 -2.0
            0.5  3.0
        ])

        # Already averaged hidden pre-activation gradients.
        Δ = Float32.([
            0.1 -0.2  0.3
            -0.4  0.5  0.2
        ])

        # Δ * H'
        expected_weights = Float32.([
            -0.3  1.1
            0.6  0.1
        ])

        # Sum Δ across batch columns.
        expected_bias = Float32.([0.2, 0.3])

        # W1' * Δ
        expected_context = Float32.([
            -0.1  0.05  0.4
            -1.4  1.90  0.0
        ])

        H_before = copy(H)
        W_before = copy(W1)
        Δ_before = copy(Δ)

        result = SyntherisML.context_hidden_parameter_gradients(
            H, W1, Δ
        )

        @test result isa NamedTuple
        @test keys(result) == (
        :weight_grads, :bias_grads, :context_grads
        )

        @test size(result.weight_grads) == size(W1)
        @test size(result.bias_grads) == (2,)
        @test size(result.context_grads) == size(H)

        @test isapprox(
            result.weight_grads, expected_weights;
                atol=1e-6
        )

        @test isapprox(
            result.bias_grads, expected_bias;
                atol=1e-6
        )

        @test isapprox(
            result.context_grads, expected_context;
                atol=1e-6
        )

        # Inputs must remain unchanged.
        @test H == H_before
        @test W1 == W_before
        @test Δ == Δ_before
    end

    @testset "Single-example batch" begin
        H = reshape(Float32.([2, -1]), 2, 1)

        W1 = Float32.([
            1  2
            3 -1
        ])

        Δ = reshape(
            Float32.([0.5, -0.25]), 2, 1
        )

        result = SyntherisML.context_hidden_parameter_gradients(
            H, W1, Δ
        )

        expected_weights = Float32.([
            1.0 -0.5
            -0.5  0.25
        ])

        expected_bias = Float32.([0.5, -0.25])
        expected_context = reshape(
            Float32.([-0.25, 1.25]), 2, 1
        )

        @test size(result.context_grads) == (2, 1)
        @test result.weight_grads == expected_weights
        @test result.bias_grads == expected_bias
        @test result.context_grads == expected_context
    end

    @testset "Independent elementwise reference" begin
        rng = MersenneTwister(2607)

        U, F, B = 5, 4, 7

        H = randn(rng, Float32, U, B)
        W1 = randn(rng, Float32, F, U)
        Δ = randn(rng, Float32, F, B)

        expected_W = zeros(Float32, F, U)
        expected_b = zeros(Float32, F)
        expected_H = zeros(Float32, U, B)

        # Independent nested-loop implementation.
        for j in 1:B
            for f in 1:F
                expected_b[f] += Δ[f, j]

                for u in 1:U
                    expected_W[f, u] +=
                    Δ[f, j] * H[u, j]

                    expected_H[u, j] +=
                    W1[f, u] * Δ[f, j]
                end
            end
        end

        actual = SyntherisML.context_hidden_parameter_gradients(
            H, W1, Δ
        )

        @test isapprox(
            actual.weight_grads, expected_W;
                atol=2e-5, rtol=2e-5
        )

        @test isapprox(
            actual.bias_grads, expected_b;
                atol=2e-5, rtol=2e-5
        )

        @test isapprox(
            actual.context_grads, expected_H;
                atol=2e-5, rtol=2e-5
        )
    end

    @testset "Zero hidden gradients" begin
        H = ones(Float32, 3, 4)
        W1 = ones(Float32, 2, 3)
        Δ = zeros(Float32, 2, 4)

        result = SyntherisML.context_hidden_parameter_gradients(
            H, W1, Δ
        )

        @test all(iszero, result.weight_grads)
        @test all(iszero, result.bias_grads)
        @test all(iszero, result.context_grads)
    end

    @testset "Finite differences against cross-entropy" begin
        rng = MersenneTwister(2608)

        V, U, F, B = 4, 4, 3, 3

        H = 0.3 .* randn(rng, Float64, U, B)
        W1 = 0.2 .* randn(rng, Float64, F, U)
        b1 = 0.1 .* randn(rng, Float64, F)

        W2 = 0.2 .* randn(rng, Float64, V, F)
        b2 = 0.1 .* randn(rng, Float64, V)

        targets = Int32.([0, 2, 1])

        # Complete forward propagation.
        A = W1 * H .+ reshape(b1, :, 1)
        Q = tanh.(A)
        Z = W2 * Q .+ reshape(b2, :, 1)

        G = SyntherisML.batch_logit_gradients(
            Z, targets
        )

        # Gradient of the MEAN batch loss.
        Δ = SyntherisML.context_hidden_gradients(
            Q, W2, G
        )

        analytical =
        SyntherisML.context_hidden_parameter_gradients(
            H, W1, Δ
        )

        # Actual loss, recomputed for each perturbation.
        function loss_at(candidate_H, candidate_W, candidate_b)
            candidate_A =
            candidate_W * candidate_H .+
            reshape(candidate_b, :, 1)

            candidate_Q = tanh.(candidate_A)

            candidate_Z =
            W2 * candidate_Q .+
            reshape(b2, :, 1)

            return SyntherisML.batch_cross_entropy_loss(
                candidate_Z, targets
            )
        end

        # Central finite-difference approximation.
        function finite_difference_gradient(f, x; h=1e-6)
            numerical = similar(x)

            for index in eachindex(x)
                plus_x = copy(x)
                minus_x = copy(x)

                plus_x[index] += h
                minus_x[index] -= h

                numerical[index] =
                (f(plus_x) - f(minus_x)) / (2h)
            end

            return numerical
        end

        numerical_W = finite_difference_gradient(
            w -> loss_at(H, w, b1), W1
        )

        numerical_b = finite_difference_gradient(
            b -> loss_at(H, W1, b), b1
        )

        numerical_H = finite_difference_gradient(
            h -> loss_at(h, W1, b1), H
        )

        @test eltype(analytical.weight_grads) == Float64
        @test eltype(analytical.bias_grads) == Float64
        @test eltype(analytical.context_grads) == Float64

        @test isapprox(
            analytical.weight_grads, numerical_W;
                atol=5e-7, rtol=2e-5
        )

        @test isapprox(
            analytical.bias_grads, numerical_b;
                atol=5e-7, rtol=2e-5
        )

        @test isapprox(
            analytical.context_grads, numerical_H;
                atol=5e-7, rtol=2e-5
        )

        @test all(isfinite, analytical.weight_grads)
        @test all(isfinite, analytical.bias_grads)
        @test all(isfinite, analytical.context_grads)
    end

    @testset "Argument validation" begin
        H = zeros(Float32, 3, 2)
        W1 = zeros(Float32, 4, 3)
        Δ = zeros(Float32, 4, 2)

        @test_throws ArgumentError SyntherisML.context_hidden_parameter_gradients(
            zeros(Float32, 0, 2),
            zeros(Float32, 4, 0), Δ
        )

        @test_throws ArgumentError SyntherisML.context_hidden_parameter_gradients(
            zeros(Float32, 3, 0),
            W1, zeros(Float32, 4, 0)
        )

        @test_throws ArgumentError SyntherisML.context_hidden_parameter_gradients(
            H, zeros(Float32, 0, 3),
            zeros(Float32, 0, 2)
        )

        @test_throws DimensionMismatch SyntherisML.context_hidden_parameter_gradients(
            H, zeros(Float32, 4, 5), Δ
        )

        @test_throws DimensionMismatch SyntherisML.context_hidden_parameter_gradients(
            H, W1, zeros(Float32, 5, 2)
        )

        @test_throws DimensionMismatch SyntherisML.context_hidden_parameter_gradients(
            H, W1, zeros(Float32, 4, 3)
        )
    end
end

@testset "In-place hidden parameter gradients · 27.2E.2" begin

    f = SyntherisML.context_hidden_parameter_gradients!

    @testset "Hand-calculated gradients" begin

        for T in (Float32, Float64)

            H = T.([
                1  2 0;
                0 -1 3
            ])

            W = T.([
                1.0 -2.0;
                0.5  3.0
            ])

            Δ = T.([
                0.1 -0.2 0.3;
                -0.4 0.5 0.2
            ])

            expected_W = T.([
                -0.3 1.1;
                0.6 0.1
            ])

            expected_b = T.([0.2, 0.3])

            expected_H = T.([
                -0.1 0.05 0.4;
                -1.4 1.90 0.0
            ])

            dW = fill(T(NaN), 2, 2)
            db = fill(T(NaN), 2)
            dH = fill(T(NaN), 2, 3)

            originals = deepcopy((H, W, Δ))

            destinations = (dW, db, dH)

            pointers = map(pointer, destinations)

            tolerance = T === Float32 ? 1e-6 : 1e-12

            @test f(dW, db, dH, H, W, Δ) === nothing

            @test isapprox(
                dW, expected_W;
                    atol=tolerance, rtol=tolerance
            )

            @test isapprox(
                db, expected_b;
                    atol=tolerance, rtol=tolerance
            )

            @test isapprox(
                dH, expected_H;
                    atol=tolerance, rtol=tolerance
            )

            @test map(pointer, destinations) == pointers

            @test H == originals[1]
            @test W == originals[2]
            @test Δ == originals[3]

        end

    end

    @testset "Reference parity and partial batches" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(2707)

            U, F, capacity = 12, 7, 32

            W = randn(rng, T, F, U)

            dW = zeros(T, F, U)
            db = zeros(T, F)

            context_storage = zeros(T, U, capacity)

            tolerance = T === Float32 ? 2e-5 : 1e-12

            for B in (32, 7, 1)

                H = randn(rng, T, U, B)

                Δ = randn(rng, T, F, B) ./ T(B)

                fill!(dW, T(NaN))
                fill!(db, T(NaN))
                fill!(context_storage, T(-999))

                dH = @view context_storage[:, 1:B]

                expected =
                SyntherisML.context_hidden_parameter_gradients(
                    H, W, Δ
                )

                @test f(dW, db, dH, H, W, Δ) === nothing

                @test isapprox(
                    dW, expected.weight_grads;
                        atol=tolerance, rtol=tolerance
                )

                @test isapprox(
                    db, expected.bias_grads;
                        atol=tolerance, rtol=tolerance
                )

                @test isapprox(
                    dH, expected.context_grads;
                        atol=tolerance, rtol=tolerance
                )

                unused = @view context_storage[:, (B + 1):capacity]

                @test all(==(T(-999)), unused)

            end

        end

    end

    @testset "No double normalization" begin

        H = ones(Float64, 3, 4)
        W = ones(Float64, 2, 3)

        # Already normalized by the preceding operation.

        Δ = fill(0.25, 2, 4)

        dW = zeros(Float64, 2, 3)
        db = zeros(Float64, 2)
        dH = zeros(Float64, 3, 4)

        f(dW, db, dH, H, W, Δ)

        @test all(isone, dW)
        @test all(isone, db)
        @test all(==(0.5), dH)

    end

    @testset "Repeated buffer reuse" begin

        H = ones(Float32, 3, 4)
        W = ones(Float32, 2, 3)
        Δ = ones(Float32, 2, 4)

        dW = fill(42.0f0, 2, 3)
        db = fill(42.0f0, 2)
        dH = fill(42.0f0, 3, 4)

        f(dW, db, dH, H, W, Δ)

        @test all(==(4.0f0), dW)
        @test all(==(4.0f0), db)
        @test all(==(2.0f0), dH)

        # Repeating an identical call must not accumulate
        # gradients from the previous invocation.

        f(dW, db, dH, H, W, Δ)

        @test all(==(4.0f0), dW)
        @test all(==(4.0f0), db)
        @test all(==(2.0f0), dH)

        fill!(Δ, 0.0f0)

        f(dW, db, dH, H, W, Δ)

        @test all(iszero, dW)
        @test all(iszero, db)
        @test all(iszero, dH)

    end

    @testset "Dimension validation" begin

        H = ones(Float32, 3, 4)
        W = ones(Float32, 2, 3)
        Δ = ones(Float32, 2, 4)

        dW = fill(42.0f0, 2, 3)
        db = fill(42.0f0, 2)
        dH = fill(42.0f0, 3, 4)

        @test_throws DimensionMismatch f(
            zeros(Float32, 3, 3),
            db, dH, H, W, Δ
        )

        @test_throws DimensionMismatch f(
            dW,
            zeros(Float32, 3),
            dH, H, W, Δ
        )

        @test_throws DimensionMismatch f(
            dW,
            db,
            zeros(Float32, 3, 5),
            H, W, Δ
        )

        @test_throws DimensionMismatch f(
            dW, db, dH, H, W,
            zeros(Float32, 2, 5)
        )

        @test_throws DimensionMismatch f(
            dW, db, dH, H,
            zeros(Float32, 2, 4),
            Δ
        )

        @test all(==(42.0f0), dW)
        @test all(==(42.0f0), db)
        @test all(==(42.0f0), dH)

    end

    @testset "Input and destination alias protection" begin

        H = ones(Float32, 3, 3)
        W = ones(Float32, 3, 3)
        Δ = ones(Float32, 3, 3)

        dW = fill(42.0f0, 3, 3)
        db = fill(42.0f0, 3)
        dH = fill(42.0f0, 3, 3)

        # Destinations aliasing inputs.

        @test_throws ArgumentError f(
            W, db, dH, H, W, Δ
        )

        @test_throws ArgumentError f(
            dW, db, H, H, W, Δ
        )

        aliased_input_bias = @view Δ[:, 1]

        @test_throws ArgumentError f(
            dW, aliased_input_bias, dH, H, W, Δ
        )

        # Destinations aliasing one another.

        @test_throws ArgumentError f(
            dW, db, dW, H, W, Δ
        )

        aliased_destination_bias = @view dW[:, 1]

        @test_throws ArgumentError f(
            dW, aliased_destination_bias, dH, H, W, Δ
        )

        @test all(isone, H)
        @test all(isone, W)
        @test all(isone, Δ)

        @test all(==(42.0f0), dW)
        @test all(==(42.0f0), db)
        @test all(==(42.0f0), dH)

    end

end
