
using SyntherisML
using Random
using Test
using LinearAlgebra

include("allocation_helpers.jl")

const SML = SyntherisML

function performance_parameters(
::Type{T},
V::Int,
D::Int,
C::Int,
F::Int,
dimension_first::Bool
) where {T<:AbstractFloat}

    rng = MersenneTwister(274)

    embeddings = T(0.05) .* randn(rng, T, V, D)

    if dimension_first
        embeddings = permutedims(embeddings)
    end

    return (
    embeddings,
    T(0.05) .* randn(rng, T, F, C * D),
    zeros(T, F),
    T(0.05) .* randn(rng, T, V, F),
    zeros(T, V)
    )

end

function verify_zero_heap_training(
::Type{T},
dimension_first::Bool,
shuffle_batches::Bool,
B::Int,
epochs::Int
) where {T<:AbstractFloat}

    V, D, C, F = 65, 32, 8, 128

    # Deliberately include a partial final batch.
    N = 2 * B + 7

    η = T(0.1)

    rng = MersenneTwister(2725)

    X = Int32.(rand(rng, 0:(V - 1), C, N))
    y = Int32.(rand(rng, 0:(V - 1), N))

    original_X = copy(X)
    original_y = copy(y)

    p = performance_parameters(
        T, V, D, C, F, dimension_first
    )

    workspace = SML.ContextWorkspace(
        T, V, C, D, F, B;
            dimension_first=dimension_first
    )

    training = SML.ContextTrainingWorkspace(
        T, epochs, N
    )

    history_pointer = pointer(training.history)
    order_pointer = pointer(training.order)

    # =========================================
    # NUMERICAL REFERENCE
    # =========================================

    reference = deepcopy(p)

    expected = SML.context_train!(
        workspace,
        reference...,
        X,
        y;
            epochs=epochs,
            batch_size=B,
            learning_rate=η,
            shuffle=shuffle_batches,
            rng=performance_rng(N)
    )

    # =========================================
    # WARMUP
    # =========================================

    warmup = deepcopy(p)

    measure_training_allocations!(
        training,
        workspace,
        warmup,
        X,
        y,
        η,
        B,
        shuffle_batches,
        performance_rng(N)
    )

    # =========================================
    # MEASURE REPEATED WORKSPACE REUSE
    # =========================================

    for attempt in 1:2

        candidate = deepcopy(p)

        fill!(training.history, T(NaN))
        fill!(training.order, -1)

        measurement_rng = performance_rng(N)

        allocated_bytes = measure_training_allocations!(
            training,
            workspace,
            candidate,
            X,
            y,
            η,
            B,
            shuffle_batches,
            measurement_rng
        )

        @test allocated_bytes == 0

        @test training.history == expected
        @test candidate == reference
        @test all(isfinite, training.history)

        @test pointer(training.history) ==
        history_pointer

        @test pointer(training.order) ==
        order_pointer

    end

    @test X == original_X
    @test y == original_y

end

@testset "ZERO HEAP performance contracts" begin

    for T in (Float32, Float64)
        for df in (false, true)
            for mode in (false, true)
                for B in (32, 256)
                    for epochs in (1, 3)

                        @testset "$T | DF=$df | Shuffle=$mode | B=$B | Epochs=$epochs" begin

                            verify_zero_heap_training(
                                T,
                                df,
                                mode,
                                B,
                                epochs
                            )

                        end

                    end
                end
            end
        end
    end

end
