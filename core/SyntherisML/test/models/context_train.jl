
using Test
using SyntherisML
using Random

@testset "Multi-epoch context training · 26.13" begin

    function fixture(T=Float64)
        rng = MersenneTwister(42)

        V, D, C, F = 5, 3, 2, 4

        E = T(0.1) .* randn(rng, T, V, D)
        W1 = T(0.1) .* randn(rng, T, F, C * D)
        b1 = zeros(T, F)
        W2 = T(0.1) .* randn(rng, T, V, F)
        b2 = zeros(T, V)

        X = Int32.([
            0  1  2  3  4
            1  2  3  4  0
        ])

        y = Int32.([2, 3, 4, 0, 1])

        return (E, W1, b1, W2, b2), X, y
    end

    f = SyntherisML.context_train!


    @testset "Multi-epoch learning" begin
        params, X, y = fixture()

        originals = deepcopy(params)

        initial_loss = SyntherisML.context_backward(
            params..., X, y
        ).loss

        losses = f(
            params..., X, y;
                epochs=200,
                batch_size=size(X, 2),
                learning_rate=0.1,
                shuffle=false
        )

        final_loss = SyntherisML.context_backward(
            params..., X, y
        ).loss

        @test losses isa Vector{Float64}
        @test length(losses) == 200
        @test all(isfinite, losses)
        @test all(>(0), losses)
        @test final_loss < initial_loss

        @test all(
            params[i] != originals[i]
            for i in eachindex(params)
        )
    end


    @testset "Incomplete final batch" begin
        params, X, y = fixture()

        reference = deepcopy(params)

        loss1 = SyntherisML.context_train_step!(
            reference...,
            X[:, 1:2],
            y[1:2],
            0.1
        )

        loss2 = SyntherisML.context_train_step!(
            reference...,
            X[:, 3:4],
            y[3:4],
            0.1
        )

        loss3 = SyntherisML.context_train_step!(
            reference...,
            X[:, 5:5],
            y[5:5],
            0.1
        )

        expected_loss = (
        2 * loss1 +
        2 * loss2 +
        loss3
        ) / 5

        losses = f(
            params..., X, y;
                epochs=1,
                batch_size=2,
                learning_rate=0.1,
                shuffle=false
        )

        @test length(losses) == 1
        @test losses[1] ≈ expected_loss

        for i in eachindex(params)
            @test params[i] ≈ reference[i]
        end
    end

    @testset "Oversized batch" begin
        params, X, y = fixture()
        reference = deepcopy(params)

        expected = SyntherisML.context_train_step!(
            reference..., X, y, 0.1
        )

        losses = f(
            params..., X, y;
                epochs=1,
                batch_size=100,
                learning_rate=0.1,
                shuffle=false
        )

        @test losses[1] ≈ expected

        for i in eachindex(params)
            @test params[i] ≈ reference[i]
        end
    end

    @testset "Reproducible shuffling" begin
        params1, X, y = fixture()
        params2 = deepcopy(params1)

        losses1 = f(
            params1..., X, y;
                epochs=5,
                batch_size=2,
                rng=MersenneTwister(123),
                shuffle=true
        )

        losses2 = f(
            params2..., X, y;
                epochs=5,
                batch_size=2,
                rng=MersenneTwister(123),
                shuffle=true
        )

        @test losses1 == losses2
        @test params1 == params2
    end

    @testset "Dataset immutability" begin
        params, X, y = fixture()

        original_X = copy(X)
        original_y = copy(y)

        f(
            params..., X, y;
            epochs=5,
            batch_size=2,
            rng=MersenneTwister(42)
        )

        @test X == original_X
        @test y == original_y
    end

    @testset "Float32 compatibility" begin
        params, X, y = fixture(Float32)

        losses = f(
            params..., X, y;
                epochs=5,
                batch_size=2
        )

        @test losses isa Vector{Float32}
        @test all(isfinite, losses)

        @test all(
            p -> eltype(p) == Float32,
            params
        )
    end

    @testset "Invalid arguments" begin
        params, X, y = fixture()

        originals = deepcopy(params)

        @test_throws ArgumentError f(
            params..., X, y; epochs=0
        )

        @test_throws ArgumentError f(
            params..., X, y; epochs=-1
        )

        @test_throws ArgumentError f(
            params..., X, y; batch_size=0
        )

        @test_throws ArgumentError f(
            params..., X, y; learning_rate=NaN
        )

        @test_throws ArgumentError f(
            params..., X, y; learning_rate=-0.1
        )

        @test_throws DimensionMismatch f(
            params..., X, y[1:4]
        )

        @test_throws ArgumentError f(
            params..., X[:, 1:0], y[1:0]
        )

        @test_throws ArgumentError f(
            params...,
            X,
            Int32.([2, 3, 4, 0, 5])
        )

        @test params == originals
    end
end

@testset "Workspace multi-epoch training · 27.2G.3" begin

    f = SyntherisML.context_train!

    function workspace_fixture(T)

        rng = MersenneTwister(2724)

        V, C, D, F = 17, 4, 8, 16

        params = (
        T(0.1) .* randn(rng, T, V, D),
        T(0.1) .* randn(rng, T, F, C * D),
        zeros(T, F),
        T(0.1) .* randn(rng, T, V, F),
        zeros(T, V)
        )

        X = Int32.(
            rand(rng, 0:(V - 1), C, 67)
        )

        y = Int32.(
            rand(rng, 0:(V - 1), 67)
        )

        w = SyntherisML.ContextWorkspace(
            T, V, C, D, F, 32
        )

        return w, params, X, y

    end

    @testset "Reference parity" begin

        for T in (Float32, Float64)

            for should_shuffle in (false, true)

                w, params, X, y = workspace_fixture(T)

                reference = deepcopy(params)

                original_X = copy(X)
                original_y = copy(y)

                tolerance = T === Float32 ? 5e-6 : 1e-12

                expected = f(
                    reference..., X, y;
                        epochs=10,
                        batch_size=32,
                        learning_rate=0.1,
                        shuffle=should_shuffle,
                        rng=MersenneTwister(42)
                )

                actual = f(
                    w, params..., X, y;
                        epochs=10,
                        batch_size=32,
                        learning_rate=0.1,
                        shuffle=should_shuffle,
                        rng=MersenneTwister(42)
                )

                @test actual isa Vector{T}
                @test length(actual) == 10
                @test all(isfinite, actual)
                @test all(>(0), actual)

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

                @test X == original_X
                @test y == original_y

            end

        end

    end

    @testset "Learning and workspace persistence" begin

        w, params, X, y = workspace_fixture(Float32)

        initial_loss = SyntherisML.context_backward!(
            w, params..., X[:, 1:32], y[1:32]
        )

        buffers = (
        w.context_features,
        w.hidden_representations,
        w.logits,
        w.logit_grads,
        w.hidden_grads,
        w.context_grads,
        w.embedding_grads,
        w.hidden_weight_grads,
        w.hidden_bias_grads,
        w.output_weight_grads,
        w.output_bias_grads
        )

        pointers = map(pointer, buffers)

        bytes = SyntherisML.workspace_buffer_bytes(w)

        history = f(
            w, params..., X[:, 1:32], y[1:32];
                epochs=50,
                batch_size=32,
                learning_rate=0.1,
                shuffle=false
        )

        final_loss = SyntherisML.context_backward!(
            w, params..., X[:, 1:32], y[1:32]
        )

        @test length(history) == 50
        @test all(isfinite, history)
        @test final_loss < initial_loss
        @test last(history) < first(history)
        @test map(pointer, buffers) == pointers

        @test SyntherisML.workspace_buffer_bytes(w) == bytes

    end

    @testset "Oversized requested batch" begin

        w, params, X, y = workspace_fixture(Float64)

        X = X[:, 1:7]
        y = y[1:7]

        reference = deepcopy(params)

        expected = SyntherisML.context_train_step!(
            reference..., X, y, 0.1
        )

        actual = f(
            w, params..., X, y;
                epochs=1,
                batch_size=100,
                learning_rate=0.1,
                shuffle=false
        )

        @test length(actual) == 1
        @test actual[1] ≈ expected

        for i in eachindex(params)
            @test params[i] ≈ reference[i]
        end

    end

    @testset "Invalid inputs" begin

        w, params, X, y = workspace_fixture(Float32)

        originals = deepcopy(params)

        @test_throws ArgumentError f(
            w, params..., X, y;
                epochs=0
        )

        @test_throws ArgumentError f(
            w, params..., X, y;
                batch_size=0
        )

        @test_throws DimensionMismatch f(
            w, params..., X, y;
                batch_size=33
        )

        @test_throws ArgumentError f(
            w, params..., X, y;
                learning_rate=NaN
        )

        @test_throws ArgumentError f(
            w, params..., X, y;
                learning_rate=1e-100
        )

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

        @test params == originals

    end

end