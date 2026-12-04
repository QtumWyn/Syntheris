
using Test
using SyntherisML
using Random

@testset "Context training step · 26.12" begin

    function fixture(T=Float64)
        rng = MersenneTwister(42)

        V, D, C, F = 5, 3, 2, 4

        E = T(0.1) .* randn(rng, T, V, D)
        W1 = T(0.1) .* randn(rng, T, F, C * D)
        b1 = zeros(T, F)
        W2 = T(0.1) .* randn(rng, T, V, F)
        b2 = zeros(T, V)

        X = Int32.([
            0  1  2
            1  0  3
        ])

        y = Int32.([2, 3, 4])

        return (E, W1, b1, W2, b2), X, y
    end

    f = SyntherisML.context_train_step!

    @testset "Single training step" begin
        params, X, y = fixture()

        originals = deepcopy(params)

        before = SyntherisML.context_backward(
            params..., X, y
        )

        loss = f(params..., X, y, 0.1)

        after = SyntherisML.context_backward(
            params..., X, y
        )

        @test loss isa Float64
        @test loss ≈ before.loss
        @test isfinite(loss)
        @test after.loss < loss

        @test all(
            params[i] != originals[i]
            for i in eachindex(params)
        )

        # Token 4 is absent from the contexts.
        @test params[1][5, :] == originals[1][5, :]
    end

    @testset "Explicit update parity" begin
        params, X, y = fixture()

        reference = deepcopy(params)

        grads = SyntherisML.context_backward(
            reference..., X, y
        )

        SyntherisML.context_update!(
            reference..., grads, 0.1
        )

        loss = f(params..., X, y, 0.1)

        @test loss ≈ grads.loss

        for i in eachindex(params)
            @test params[i] ≈ reference[i]
        end
    end

    @testset "Repeated training steps" begin
        params, X, y = fixture()

        losses = Float64[]

        for _ in 1:20
            push!(
                losses,
                f(params..., X, y, 0.1)
            )
        end

        @test length(losses) == 20
        @test all(isfinite, losses)
        @test all(>(0), losses)
        @test last(losses) < first(losses)
        @test all(diff(losses) .< 0)
    end

    @testset "Float32 compatibility" begin
        params, X, y = fixture(Float32)

        loss = f(params..., X, y, 0.1)

        @test loss isa Float32
        @test isfinite(loss)

        @test all(
            p -> eltype(p) == Float32,
            params
        )
    end

    @testset "Invalid learning rates" begin
        params, X, y = fixture()

        originals = deepcopy(params)

        for η in (0.0, -0.1, Inf, -Inf, NaN)
            @test_throws ArgumentError f(
                params..., X, y, η
            )
        end

        @test params == originals
    end

    @testset "Invalid training batch" begin
        params, X, y = fixture()

        originals = deepcopy(params)

        @test_throws DimensionMismatch f(
            params..., X, y[1:2], 0.1
        )

        @test_throws ArgumentError f(
            params...,
            fill(Int32(-1), size(X)),
            y,
            0.1
        )

        @test params == originals
    end
end

@testset "Workspace training step · 27.2G.2" begin

    f = SyntherisML.context_train_step!

    for T in (Float32, Float64)

        rng = MersenneTwister(2723)

        V, C, D, F, capacity = 17, 4, 8, 16, 32

        params = (
        T(0.1) .* randn(rng, T, V, D),
        T(0.1) .* randn(rng, T, F, C * D),
        zeros(T, F),
        T(0.1) .* randn(rng, T, V, F),
        zeros(T, V)
        )

        reference = deepcopy(params)

        w = SyntherisML.ContextWorkspace(
            T, V, C, D, F, capacity
        )

        pointers = map(pointer, params)

        tolerance = T === Float32 ? 2e-6 : 1e-12

        @testset "Repeated updates and varying batches ($T)" begin

            for B in (32, 7, 1, 19, 32)

                X = Int32.(
                    rand(rng, 0:(V - 1), C, B)
                )

                y = Int32.(
                    rand(rng, 0:(V - 1), B)
                )

                original_X = copy(X)
                original_y = copy(y)

                expected = f(
                    reference..., X, y, 0.1
                )

                actual = f(
                    w, params..., X, y, 0.1
                )

                @test actual isa T
                @test isfinite(actual)

                @test isapprox(
                    actual, expected;
                        atol=tolerance, rtol=tolerance
                )

                for i in eachindex(params)

                    @test isapprox(
                        params[i], reference[i];
                            atol=tolerance, rtol=tolerance
                    )

                end

                @test map(pointer, params) == pointers
                @test X == original_X
                @test y == original_y

            end

        end

        @testset "Learning rate validation ($T)" begin

            X = zeros(Int32, C, 2)
            y = zeros(Int32, 2)

            originals = deepcopy(params)

            fill!(w.logits, T(42))

            for rate in (0.0, -0.1, Inf, -Inf, NaN)

                @test_throws ArgumentError f(
                    w, params..., X, y, rate
                )

            end

            if T === Float32

                @test_throws ArgumentError f(
                    w, params..., X, y, 1e100
                )

                @test_throws ArgumentError f(
                    w, params..., X, y, 1e-100
                )

            end

            @test params == originals
            @test all(==(T(42)), w.logits)

        end

    end

end
