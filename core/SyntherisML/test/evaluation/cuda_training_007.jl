
using Test
using CUDA
using Random
using SyntherisML

CUDA.functional() || error("CUDA is unavailable")
CUDA.allowscalar(false)

# ==========================================
# CPU/GPU reference comparison
# ==========================================

function check_training_step_007(
initial_E::Matrix{Float32},
initial_W::Matrix{Float32},
initial_b::Vector{Float32},
inputs::Vector{Int32},
targets::Vector{Int32},
learning_rate::Float32;
atol=5e-4,
rtol=5e-4
)
    # Independent pre-update loss.
    logits_before = SyntherisML.batch_forward_logits(
        initial_E, initial_W, initial_b, inputs
    )

    expected_pre_loss = SyntherisML.batch_cross_entropy_loss(
        logits_before, targets
    )

    # CPU reference operates on separate copies.
    cpu_E = copy(initial_E)
    cpu_W = copy(initial_W)
    cpu_b = copy(initial_b)

    cpu_loss = SyntherisML.vectorized_batch_train_step!(
        cpu_E, cpu_W, cpu_b,
        inputs, targets, learning_rate
    )

    # GPU inputs and parameters.
    gpu_E = CuArray(initial_E)
    gpu_W = CuArray(initial_W)
    gpu_b = CuArray(initial_b)

    gpu_inputs = CuArray(inputs)
    gpu_targets = CuArray(targets)

    # Capture original parameter array identities.
    original_E = gpu_E
    original_W = gpu_W
    original_b = gpu_b

    # Execute the implementation under test.
    gpu_loss = SyntherisML.gpu_batch_train_step!(
        gpu_E, gpu_W, gpu_b,
        gpu_inputs, gpu_targets, learning_rate
    )

    # Loss should describe the model BEFORE SGD.
    @test gpu_loss isa Float64
    @test isfinite(gpu_loss)
    @test isapprox(
        gpu_loss, expected_pre_loss;
            atol=atol, rtol=rtol
    )
    @test isapprox(
        gpu_loss, cpu_loss;
            atol=atol, rtol=rtol
    )

    # Parameter arrays remain GPU-resident.
    @test gpu_E isa CuArray
    @test gpu_W isa CuArray
    @test gpu_b isa CuArray

    # Existing parameter objects are updated in place.
    @test gpu_E === original_E
    @test gpu_W === original_W
    @test gpu_b === original_b

    # Compare every updated parameter against CPU SGD.
    actual_E = Array(gpu_E)
    actual_W = Array(gpu_W)
    actual_b = Array(gpu_b)

    @test isapprox(actual_E, cpu_E; atol=atol, rtol=rtol)
    @test isapprox(actual_W, cpu_W; atol=atol, rtol=rtol)
    @test isapprox(actual_b, cpu_b; atol=atol, rtol=rtol)

    @test all(isfinite, actual_E)
    @test all(isfinite, actual_W)
    @test all(isfinite, actual_b)

    # Token arrays must not be mutated.
    @test Array(gpu_inputs) == inputs
    @test Array(gpu_targets) == targets

    return (;
    gpu_loss,
    cpu_loss,
    actual_E,
    actual_W,
    actual_b
    )
end

# ==========================================
# Lesson 25.8 tests
# ==========================================

@testset "GPU complete training step · 007" begin

    @testset "Repeated-token minibatch parity" begin
        E = Float32.([
            0.2 -0.5
            -0.3  0.8
            0.6  0.1
            0.4 -0.2
        ])

        W = Float32.([
            0.2  0.3
            -0.4  0.1
            0.7 -0.5
            -0.2  0.9
        ])

        b = Float32.([0.1, -0.1, 0.2, 0.05])

        inputs = Int32.([0, 2, 0, 3])
        targets = Int32.([1, 2, 3, 0])

        result = check_training_step_007(
            E, W, b, inputs, targets, 0.01f0
        )

        # Token 1 was never selected as an input.
        # Its embedding row must remain unchanged.
        @test result.actual_E[2, :] == E[2, :]

        # At least one selected embedding should change.
        @test any(result.actual_E[1, :] .!= E[1, :])
    end

    @testset "Single-example batch" begin
        E = Float32.([
            0.5 -0.2
            -0.1  0.8
            0.3  0.4
        ])

        W = Float32.([
            0.2  0.3
            -0.4  0.1
            0.6 -0.2
        ])

        b = Float32.([0.0, 0.1, -0.1])

        check_training_step_007(
            E, W, b,
            Int32.([2]),
            Int32.([1]),
            0.02f0
        )
    end

    @testset "Zero learning rate" begin
        E = Float32.([
            1 2
            3 4
            5 6
        ])

        W = Float32.([
            2 1
            1 3
            4 2
        ])

        b = Float32.([0.1, 0.2, 0.3])

        result = check_training_step_007(
            E, W, b,
            Int32.([0, 1, 2]),
            Int32.([1, 2, 0]),
            0f0
        )

        @test result.actual_E == E
        @test result.actual_W == W
        @test result.actual_b == b
    end

    @testset "Seeded random minibatch" begin
        rng = MersenneTwister(42)

        V, D, B = 65, 16, 32

        E = 0.1f0 .* randn(rng, Float32, V, D)
        W = 0.1f0 .* randn(rng, Float32, V, D)
        b = zeros(Float32, V)

        inputs = Int32.(rand(rng, 0:(V - 1), B))
        targets = Int32.(rand(rng, 0:(V - 1), B))

        # Explicitly force repeated embedding rows.
        inputs[1:4] .= Int32(3)

        check_training_step_007(
            E, W, b, inputs, targets, 0.01f0
        )
    end

    @testset "Numerical stability: extreme logits" begin
        E = Float32.([
            2 -1
            3  4
            -2  1
            1 -3
        ])

        W = Float32.([
            200 -100
            -150  250
            300 -200
            -100  150
        ])

        b = Float32.([100, -100, 50, -50])

        check_training_step_007(
            E, W, b,
            Int32.([0, 1, 2, 3]),
            Int32.([3, 2, 1, 0]),
            0.0001f0;
            atol=1e-2,
            rtol=1e-4
        )
    end

    @testset "Multiple consecutive optimizer steps" begin
        rng = MersenneTwister(2026)

        V, D, B = 8, 4, 12

        E0 = 0.1f0 .* randn(rng, Float32, V, D)
        W0 = 0.1f0 .* randn(rng, Float32, V, D)
        b0 = zeros(Float32, V)

        inputs = Int32.(rand(rng, 0:(V - 1), B))
        targets = Int32.(rand(rng, 0:(V - 1), B))

        cpu_E, cpu_W, cpu_b = copy(E0), copy(W0), copy(b0)

        gpu_E = CuArray(E0)
        gpu_W = CuArray(W0)
        gpu_b = CuArray(b0)

        gpu_inputs = CuArray(inputs)
        gpu_targets = CuArray(targets)

        for step in 1:3
            cpu_loss = SyntherisML.vectorized_batch_train_step!(
                cpu_E, cpu_W, cpu_b,
                inputs, targets, 0.01f0
            )

            gpu_loss = SyntherisML.gpu_batch_train_step!(
                gpu_E, gpu_W, gpu_b,
                gpu_inputs, gpu_targets, 0.01f0
            )

            @test isapprox(
                gpu_loss, cpu_loss;
                    atol=5e-4, rtol=5e-4
            )

            @test isapprox(
                Array(gpu_E), cpu_E;
                    atol=5e-4, rtol=5e-4
            )

            @test isapprox(
                Array(gpu_W), cpu_W;
                    atol=5e-4, rtol=5e-4
            )

            @test isapprox(
                Array(gpu_b), cpu_b;
                    atol=5e-4, rtol=5e-4
            )
        end
    end

    @testset "Argument validation" begin
        E = CUDA.zeros(Float32, 4, 2)
        W = CUDA.zeros(Float32, 4, 2)
        b = CUDA.zeros(Float32, 4)

        inputs = CuArray(Int32.([0, 1]))
        targets = CuArray(Int32.([1, 2]))

        # Helper to invoke the public training function.
        run_step(E_, W_, b_, x_, y_, lr_) =
        SyntherisML.gpu_batch_train_step!(
            E_, W_, b_, x_, y_, lr_
        )

        # Empty vocabulary.
        @test_throws ArgumentError run_step(
            CUDA.zeros(Float32, 0, 2),
            CUDA.zeros(Float32, 0, 2),
            CUDA.zeros(Float32, 0),
            inputs, targets, 0.01f0
        )

        # Empty embedding dimension.
        @test_throws ArgumentError run_step(
            CUDA.zeros(Float32, 4, 0),
            CUDA.zeros(Float32, 4, 0),
            b, inputs, targets, 0.01f0
        )

        # Empty batch.
        @test_throws ArgumentError run_step(
            E, W, b,
            CuArray(Int32[]),
            CuArray(Int32[]),
            0.01f0
        )

        # Incompatible weight dimensions.
        @test_throws DimensionMismatch run_step(
            E,
            CUDA.zeros(Float32, 4, 3),
            b, inputs, targets, 0.01f0
        )

        # Incompatible bias length.
        @test_throws DimensionMismatch run_step(
            E, W,
            CUDA.zeros(Float32, 3),
            inputs, targets, 0.01f0
        )

        # Input / target batch mismatch.
        @test_throws DimensionMismatch run_step(
            E, W, b,
            inputs,
            CuArray(Int32.([1])),
            0.01f0
        )

        # Invalid input token.
        @test_throws ArgumentError run_step(
            E, W, b,
            CuArray(Int32.([-1, 1])),
            targets, 0.01f0
        )

        @test_throws ArgumentError run_step(
            E, W, b,
            CuArray(Int32.([0, 4])),
            targets, 0.01f0
        )

        # Invalid target token.
        @test_throws ArgumentError run_step(
            E, W, b,
            inputs,
            CuArray(Int32.([-1, 1])),
            0.01f0
        )

        @test_throws ArgumentError run_step(
            E, W, b,
            inputs,
            CuArray(Int32.([1, 4])),
            0.01f0
        )

        # Invalid learning rates.
        @test_throws ArgumentError run_step(
            E, W, b, inputs, targets, -0.01f0
        )

        @test_throws ArgumentError run_step(
            E, W, b, inputs, targets, Inf
        )

        @test_throws ArgumentError run_step(
            E, W, b, inputs, targets, NaN
        )
    end
end
