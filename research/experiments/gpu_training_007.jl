
using CUDA
using SyntherisML
using Random
using Printf
using Test

CUDA.functional() || error("CUDA is unavailable")
CUDA.allowscalar(false)

println("=== SYNTHERIS GPU TRAINING EXPERIMENT 007 ===")
println("Julia version: ", VERSION)
println("CUDA device: ", CUDA.device())
println("Precision: Float32")

# ==========================================
# 1. Reproducible initial parameters
# ==========================================

rng = MersenneTwister(2026)

vocab_size = 8
embedding_dim = 4
batch_size = 12
learning_rate = 0.01f0
steps = 3

initial_E = 0.1f0 .* randn(
    rng, Float32, vocab_size, embedding_dim
)

initial_W = 0.1f0 .* randn(
    rng, Float32, vocab_size, embedding_dim
)

initial_b = zeros(Float32, vocab_size)

inputs = Int32.(rand(
    rng, 0:(vocab_size - 1), batch_size
))

targets = Int32.(rand(
    rng, 0:(vocab_size - 1), batch_size
))

# Force repeated tokens.
inputs[1:4] .= Int32(2)

# ==========================================
# 2. Prepare CPU and GPU models
# ==========================================

cpu_E = copy(initial_E)
cpu_W = copy(initial_W)
cpu_b = copy(initial_b)

gpu_E = CuArray(initial_E)
gpu_W = CuArray(initial_W)
gpu_b = CuArray(initial_b)

gpu_inputs = CuArray(inputs)
gpu_targets = CuArray(targets)

# ==========================================
# 3. Train both models
# ==========================================

@testset "GPU complete training experiment · 007" begin

    for step in 1:steps
        cpu_loss = SyntherisML.vectorized_batch_train_step!(
            cpu_E, cpu_W, cpu_b,
            inputs, targets, learning_rate
        )

        gpu_loss = SyntherisML.gpu_batch_train_step!(
            gpu_E, gpu_W, gpu_b,
            gpu_inputs, gpu_targets, learning_rate
        )

        CUDA.synchronize()

        actual_E = Array(gpu_E)
        actual_W = Array(gpu_W)
        actual_b = Array(gpu_b)

        max_E_error = maximum(abs.(actual_E .- cpu_E))
        max_W_error = maximum(abs.(actual_W .- cpu_W))
        max_b_error = maximum(abs.(actual_b .- cpu_b))

        @printf(
        "\nStep %d\nCPU pre-update loss: %.8f\nGPU pre-update loss: %.8f\n",
        step, cpu_loss, gpu_loss
        )

        @printf(
        "Maximum parameter errors:\n  Embeddings: %.8g\n  Weights:    %.8g\n  Bias:       %.8g\n",
        max_E_error, max_W_error, max_b_error
        )

        @test isapprox(
            gpu_loss, cpu_loss;
                atol=5e-4, rtol=5e-4
        )

        @test isapprox(
            actual_E, cpu_E;
                atol=5e-4, rtol=5e-4
        )

        @test isapprox(
            actual_W, cpu_W;
                atol=5e-4, rtol=5e-4
        )

        @test isapprox(
            actual_b, cpu_b;
                atol=5e-4, rtol=5e-4
        )
    end
end

# ==========================================
# 4. Evaluate final trained models
# ==========================================

function evaluate_cpu_loss(E, W, b, inputs, targets)
    logits = SyntherisML.batch_forward_logits(
        E, W, b, inputs
    )

    return SyntherisML.batch_cross_entropy_loss(
        logits, targets
    )
end

initial_loss = evaluate_cpu_loss(
    initial_E, initial_W, initial_b,
    inputs, targets
)

final_cpu_loss = evaluate_cpu_loss(
    cpu_E, cpu_W, cpu_b, inputs, targets
)

final_gpu_loss = evaluate_cpu_loss(
    Array(gpu_E),
    Array(gpu_W),
    Array(gpu_b),
    inputs, targets
)

println("\n=== FINAL TRAINING RESULTS ===")

@printf("Initial loss:   %.8f\n", initial_loss)
@printf("Final CPU loss: %.8f\n", final_cpu_loss)
@printf("Final GPU loss: %.8f\n", final_gpu_loss)

println("\nGPU training parity verified! 🦇💜⚡")
