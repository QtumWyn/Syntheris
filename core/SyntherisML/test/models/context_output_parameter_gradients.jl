
using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "In-place output parameter gradients · 27.2F" begin

    f = SyntherisML.context_output_parameter_gradients!

    @testset "Hand-calculated gradients" begin

        for T in (Float32, Float64)

            Q = T.([
                1 2;
                3 4
            ])

            G = T.([
                1 -1;
                2  0;
                -3 1
            ])

            # G * Q' / 2

            expected_W = T.([
                -0.5 -0.5;
                1.0  3.0;
                -0.5 -2.5
            ])

            expected_b = T.([0, 1, -1])

            dW = fill(T(NaN), 3, 2)
            db = fill(T(NaN), 3)

            original_Q = copy(Q)
            original_G = copy(G)

            weight_pointer = pointer(dW)
            bias_pointer = pointer(db)

            @test f(dW, db, Q, G) === nothing

            @test dW == expected_W
            @test db == expected_b

            @test Q == original_Q
            @test G == original_G

            @test pointer(dW) == weight_pointer
            @test pointer(db) == bias_pointer

            @test eltype(dW) === T
            @test eltype(db) === T

        end

    end

    @testset "Independent mathematical reference" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(2710)

            for (V, F, B) in (
            (3, 2, 1),
            (17, 8, 7),
            (65, 32, 32),
            (65, 128, 256)
            )

                Q = tanh.(randn(rng, T, F, B))
                G = randn(rng, T, V, B)

                dW = fill(T(NaN), V, F)
                db = fill(T(NaN), V)

                expected_W = (G * Q') ./ T(B)

                expected_b = vec(
                    sum(G; dims=2)
                ) ./ T(B)

                original_Q = copy(Q)
                original_G = copy(G)

                tolerance = T === Float32 ? 2e-6 : 1e-12

                @test f(dW, db, Q, G) === nothing

                @test isapprox(
                    dW, expected_W;
                        atol=tolerance, rtol=tolerance
                )

                @test isapprox(
                    db, expected_b;
                        atol=tolerance, rtol=tolerance
                )

                @test Q == original_Q
                @test G == original_G

                @test all(isfinite, dW)
                @test all(isfinite, db)

            end

        end

    end

    @testset "Batch normalization invariant" begin

        Q = reshape(
            Float64.([1, 2]), 2, 1
        )

        G = reshape(
            Float64.([1, -1, 0]), 3, 1
        )

        single_W = zeros(Float64, 3, 2)
        single_b = zeros(Float64, 3)

        f(single_W, single_b, Q, G)

        # Repeating an identical sample must not change
        # the mean parameter gradient.

        for B in (2, 8, 32)

            repeated_Q = repeat(Q, 1, B)
            repeated_G = repeat(G, 1, B)

            dW = zeros(Float64, 3, 2)
            db = zeros(Float64, 3)

            f(dW, db, repeated_Q, repeated_G)

            @test dW == single_W
            @test db == single_b

        end

    end

    @testset "Partial batches and persistent reuse" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(2711)

            V, C, D, F = 17, 4, 8, 16

            capacity = 32

            w = SyntherisML.ContextWorkspace(
                T, V, C, D, F, capacity
            )

            dW = w.output_weight_grads
            db = w.output_bias_grads

            weight_pointer = pointer(dW)
            bias_pointer = pointer(db)

            tolerance = T === Float32 ? 2e-6 : 1e-12

            for B in (32, 7, 1, 32)

                w.hidden_representations .=
                randn(rng, T, F, capacity)

                w.logit_grads .=
                randn(rng, T, V, capacity)

                Q = @view w.hidden_representations[:, 1:B]
                G = @view w.logit_grads[:, 1:B]

                # Poison inactive columns so accidental
                # use of workspace capacity is detected.

                if B < capacity

                    unused_Q =
                    @view w.hidden_representations[:, (B + 1):capacity]

                    unused_G =
                    @view w.logit_grads[:, (B + 1):capacity]

                    fill!(unused_Q, T(NaN))
                    fill!(unused_G, T(NaN))

                end

                expected_W = (G * Q') ./ T(B)

                expected_b = vec(
                    sum(G; dims=2)
                ) ./ T(B)

                @test f(dW, db, Q, G) === nothing

                @test isapprox(
                    dW, expected_W;
                        atol=tolerance, rtol=tolerance
                )

                @test isapprox(
                    db, expected_b;
                        atol=tolerance, rtol=tolerance
                )

                @test pointer(dW) == weight_pointer
                @test pointer(db) == bias_pointer

            end

        end

    end

    @testset "Zero gradients and complete overwrite" begin

        Q = ones(Float32, 3, 4)
        G = ones(Float32, 5, 4)

        dW = fill(42.0f0, 5, 3)
        db = fill(42.0f0, 5)

        f(dW, db, Q, G)

        @test all(isone, dW)
        @test all(isone, db)

        # Identical invocation, identical gradients.

        f(dW, db, Q, G)

        @test all(isone, dW)
        @test all(isone, db)

        fill!(G, 0.0f0)

        f(dW, db, Q, G)

        @test all(iszero, dW)
        @test all(iszero, db)

    end

    @testset "Independent finite-difference verification" begin

        rng = MersenneTwister(2712)

        V, F, B = 5, 3, 4

        Q = tanh.(
            randn(rng, Float64, F, B)
        )

        W = 0.2 .* randn(rng, Float64, V, F)
        bias = 0.1 .* randn(rng, Float64, V)

        y = Int32.([0, 2, 4, 1])

        Z = W * Q .+ reshape(bias, :, 1)

        G = SyntherisML.batch_logit_gradients(
            Z, y
        )

        analytical_W = zeros(Float64, V, F)
        analytical_b = zeros(Float64, V)

        f(analytical_W, analytical_b, Q, G)

        function loss_at(candidate_W, candidate_b)

            candidate_Z =
            candidate_W * Q .+
            reshape(candidate_b, :, 1)

            return SyntherisML.batch_cross_entropy_loss(
                candidate_Z, y
            )

        end

        function finite_difference_gradient(
        objective, parameter; h=1e-6
        )

            numerical = similar(parameter)

            for index in eachindex(parameter)

                plus = copy(parameter)
                minus = copy(parameter)

                plus[index] += h
                minus[index] -= h

                numerical[index] = (
                objective(plus) -
                objective(minus)
                ) / (2h)

            end

            return numerical

        end

        numerical_W = finite_difference_gradient(
            candidate -> loss_at(candidate, bias),
            W
        )

        numerical_b = finite_difference_gradient(
            candidate -> loss_at(W, candidate),
            bias
        )

        @test isapprox(
            analytical_W, numerical_W;
                atol=5e-7, rtol=2e-5
        )

        @test isapprox(
            analytical_b, numerical_b;
                atol=5e-7, rtol=2e-5
        )

        @test all(isfinite, analytical_W)
        @test all(isfinite, analytical_b)

        # Independent scalar checks for all parameters.

        for index in eachindex(analytical_W)

            @test isapprox(
                analytical_W[index],
                numerical_W[index];
                    atol=5e-7, rtol=2e-5
            )

        end

        for index in eachindex(analytical_b)

            @test isapprox(
                analytical_b[index],
                numerical_b[index];
                    atol=5e-7, rtol=2e-5
            )

        end

    end

    @testset "Dimension validation" begin

        Q = zeros(Float32, 3, 4)
        G = zeros(Float32, 5, 4)

        dW = fill(42.0f0, 5, 3)
        db = fill(42.0f0, 5)

        @test_throws DimensionMismatch f(
            zeros(Float32, 4, 3),
            db, Q, G
        )

        @test_throws DimensionMismatch f(
            zeros(Float32, 5, 4),
            db, Q, G
        )

        @test_throws DimensionMismatch f(
            dW,
            zeros(Float32, 4),
            Q, G
        )

        @test_throws DimensionMismatch f(
            dW, db, Q,
            zeros(Float32, 5, 3)
        )

        @test_throws ArgumentError f(
            zeros(Float32, 5, 0),
            db,
            zeros(Float32, 0, 4),
            G
        )

        @test_throws ArgumentError f(
            dW, db,
            zeros(Float32, 3, 0),
            zeros(Float32, 5, 0)
        )

        @test_throws ArgumentError f(
            zeros(Float32, 0, 3),
            Float32[],
            Q,
            zeros(Float32, 0, 4)
        )

        @test all(==(42.0f0), dW)
        @test all(==(42.0f0), db)

    end

    @testset "Alias protection" begin

        Q = ones(Float32, 3, 3)
        G = ones(Float32, 3, 3)

        dW = fill(42.0f0, 3, 3)
        db = fill(42.0f0, 3)

        @test_throws ArgumentError f(
            Q, db, Q, G
        )

        @test_throws ArgumentError f(
            G, db, Q, G
        )

        aliased_Q = @view Q[:, 1]
        aliased_G = @view G[:, 1]
        aliased_dW = @view dW[:, 1]

        @test_throws ArgumentError f(
            dW, aliased_Q, Q, G
        )

        @test_throws ArgumentError f(
            dW, aliased_G, Q, G
        )

        @test_throws ArgumentError f(
            dW, aliased_dW, Q, G
        )

        @test all(isone, Q)
        @test all(isone, G)

        @test all(==(42.0f0), dW)
        @test all(==(42.0f0), db)

    end

end
