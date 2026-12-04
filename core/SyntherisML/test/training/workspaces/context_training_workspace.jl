
using Random
using Test

@testset "Reusable context training workspace" begin

    SML = SyntherisML

    for T in (Float32, Float64)

        rng = MersenneTwister(274)

        V, D, C, F = 17, 8, 4, 16
        B, N, epochs = 32, 71, 3

        X = Int32.(rand(rng, 0:(V - 1), C, N))
        y = Int32.(rand(rng, 0:(V - 1), N))

        original_X = copy(X)
        original_y = copy(y)

        for df in (false, true)

            shape = df ? (D, V) : (V, D)

            p = (
            T(0.05) .* randn(rng, T, shape...),
            T(0.05) .* randn(rng, T, F, C * D),
            zeros(T, F),
            T(0.05) .* randn(rng, T, V, F),
            zeros(T, V)
            )

            w = SML.ContextWorkspace(
                T, V, C, D, F, B;
                    dimension_first=df
            )

            training = SML.ContextTrainingWorkspace(
                T, epochs, N
            )

            @test length(training.history) == epochs
            @test length(training.order) == N

            history_pointer = pointer(training.history)
            order_pointer = pointer(training.order)

            for shuffle_batches in (false, true)

                reference = deepcopy(p)

                expected = SML.context_train!(
                    w, reference..., X, y;
                        epochs=epochs,
                        batch_size=B,
                        learning_rate=T(0.1),
                        shuffle=shuffle_batches,
                        rng=MersenneTwister(42)
                )

                # Verify repeated reuse of the same buffers.
                for _ in 1:2

                    candidate = deepcopy(p)

                    fill!(training.history, T(NaN))
                    fill!(training.order, -1)

                    actual = SML.context_train!(
                        training, w, candidate..., X, y;
                            epochs=epochs,
                            batch_size=B,
                            learning_rate=T(0.1),
                            shuffle=shuffle_batches,
                            rng=MersenneTwister(42)
                    )

                    @test actual === training.history
                    @test actual == expected
                    @test all(isfinite, actual)

                    for i in 1:5
                        @test candidate[i] == reference[i]
                    end

                    @test pointer(training.history) ==
                    history_pointer

                    @test pointer(training.order) ==
                    order_pointer

                    if shuffle_batches
                        @test sort(training.order) ==
                        collect(1:N)
                    end

                end
            end

            @testset "Invalid bookkeeping dimensions" begin

                wrong_history = SML.ContextTrainingWorkspace(
                    T, epochs + 1, N
                )

                wrong_order = SML.ContextTrainingWorkspace(
                    T, epochs, N - 1
                )

                @test_throws DimensionMismatch SML.context_train!(
                    wrong_history, w, p..., X, y;
                        epochs=epochs,
                        batch_size=B
                )

                @test_throws DimensionMismatch SML.context_train!(
                    wrong_order, w, p..., X, y;
                        epochs=epochs,
                        batch_size=B
                )

            end

        end

        @test X == original_X
        @test y == original_y

        @test_throws ArgumentError SML.ContextTrainingWorkspace(
            T, 0, N
        )

        @test_throws ArgumentError SML.ContextTrainingWorkspace(
            T, epochs, 0
        )

    end

end
