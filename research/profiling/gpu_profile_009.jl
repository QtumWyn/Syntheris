
using CUDA
using SyntherisML
using BenchmarkTools
using Random
using Statistics
using Printf
using LinearAlgebra
using Test

CUDA.functional() || error("CUDA unavailable")
CUDA.allowscalar(false)

const BATCH_SIZE = 256
const EMBEDDING_DIM = 16
const LEARNING_RATE = 0.01f0
const SAMPLES = 15

println("=== SYNTHERIS GPU PROFILING 009 ===")
println("Julia: ", VERSION)
println("GPU: ", CUDA.device())
println("Julia threads: ", Threads.nthreads())
println("BLAS threads: ", BLAS.get_num_threads())

# ==========================================
# Dataset
# ==========================================

path = normpath(joinpath(
    @__DIR__, "..", "..",
    "datasets", "raw", "physics",
    "galactic_evolution.txt"
))

text = read(path, String)
vocab = SyntherisML.build_vocabulary(text)

all_inputs, all_targets =
SyntherisML.build_training_pairs(text, vocab)

V = length(vocab)
D = EMBEDDING_DIM
B = BATCH_SIZE

length(all_inputs) >= B ||
error("Dataset has fewer than $B training pairs")

inputs = Int32.(all_inputs[1:B])
targets = Int32.(all_targets[1:B])

println("Vocabulary: ", V)
println("Embedding dimension: ", D)
println("Batch size: ", B)
println("Benchmark samples: ", SAMPLES)

# ==========================================
# Identical parameter initialization
# ==========================================

rng = MersenneTwister(42)

E0 = randn(rng, Float32, V, D)
W0 = randn(rng, Float32, V, D)
b0 = zeros(Float32, V)

cpu_E = copy(E0)
cpu_W = copy(W0)
cpu_b = copy(b0)

workspace = SyntherisML.TrainingWorkspace(
    cpu_E, cpu_W, cpu_b, B
)

gpu_E0 = CuArray(E0)
gpu_W0 = CuArray(W0)
gpu_b0 = CuArray(b0)

gpu_E = copy(gpu_E0)
gpu_W = copy(gpu_W0)
gpu_b = copy(gpu_b0)

gpu_inputs = CuArray(inputs)
gpu_targets = CuArray(targets)

# ==========================================
# Helper functions
# ==========================================

function cpu_step!(workspace, E, W, b, x, y, eta)
    return SyntherisML.workspace_batch_train_step!(
        workspace, E, W, b, x, y, eta
    )
end

function gpu_step_synced!(E, W, b, x, y, eta)
    loss = SyntherisML.gpu_batch_train_step!(
        E, W, b, x, y, eta
    )
    CUDA.synchronize()
    return loss
end

function reset_cpu!(E, W, b, E0, W0, b0)
    copyto!(E, E0)
    copyto!(W, W0)
    copyto!(b, b0)
    return nothing
end

function reset_gpu!(E, W, b, E0, W0, b0)
    copyto!(E, E0)
    copyto!(W, W0)
    copyto!(b, b0)
    CUDA.synchronize()
    return nothing
end

function synced_call(f, args...)
    result = f(args...)
    CUDA.synchronize()
    return result
end

function gpu_gather(E, ids)
    return permutedims(E[ids .+ 1, :])
end

function gpu_forward(W, H, b)
    return W * H .+ reshape(b, :, 1)
end

# ==========================================
# Warmup and correctness
# ==========================================

println("\n=== WARMUP AND PARITY ===")

cpu_loss = cpu_step!(
    workspace,
    cpu_E, cpu_W, cpu_b,
    inputs, targets, LEARNING_RATE
)

gpu_loss = gpu_step_synced!(
    gpu_E, gpu_W, gpu_b,
    gpu_inputs, gpu_targets, LEARNING_RATE
)

@testset "Profile baseline parity" begin
    @test isapprox(
        cpu_loss, gpu_loss;
            atol=2e-3, rtol=2e-3
    )
    @test isapprox(
        cpu_E, Array(gpu_E);
            atol=2e-3, rtol=2e-3
    )
    @test isapprox(
        cpu_W, Array(gpu_W);
            atol=2e-3, rtol=2e-3
    )
    @test isapprox(
        cpu_b, Array(gpu_b);
            atol=2e-3, rtol=2e-3
    )
end

# ==========================================
# Full optimizer-step benchmark
# ==========================================

println("\n=== COMPLETE OPTIMIZER STEP ===")

cpu_trial = @benchmark cpu_step!(
    $workspace,
    $cpu_E, $cpu_W, $cpu_b,
    $inputs, $targets, $LEARNING_RATE
) setup=reset_cpu!(
    $cpu_E, $cpu_W, $cpu_b,
    $E0, $W0, $b0
) evals=1 samples=15

gpu_trial = @benchmark gpu_step_synced!(
    $gpu_E, $gpu_W, $gpu_b,
    $gpu_inputs, $gpu_targets, $LEARNING_RATE
) setup=reset_gpu!(
    $gpu_E, $gpu_W, $gpu_b,
    $gpu_E0, $gpu_W0, $gpu_b0
) evals=1 samples=15

cpu_us = median(cpu_trial).time / 1e3
gpu_us = median(gpu_trial).time / 1e3

@printf("CPU workspace: %.3f μs\n", cpu_us)
@printf("GPU trainer:   %.3f μs\n", gpu_us)
@printf("GPU speedup:   %.3fx\n", cpu_us / gpu_us)

# ==========================================
# Prepare GPU stage inputs
# ==========================================

reset_gpu!(
    gpu_E, gpu_W, gpu_b,
    gpu_E0, gpu_W0, gpu_b0
)

H = gpu_gather(gpu_E, gpu_inputs)
Z = gpu_forward(gpu_W, H, gpu_b)

G = SyntherisML.gpu_batch_logit_gradients(
    Z, gpu_targets
)

output_grads = SyntherisML.gpu_output_gradients(
    G, H
)

dE = SyntherisML.gpu_embedding_gradients(
    gpu_W, G, gpu_inputs
)

dW = output_grads.weight_grads
db = output_grads.bias_grads

CUDA.synchronize()

# ==========================================
# Individual stage benchmarks
# ==========================================

println("\n=== INDIVIDUAL GPU STAGES ===")

gather_trial = @benchmark synced_call(
    $gpu_gather, $gpu_E, $gpu_inputs
) evals=1 samples=15

forward_trial = @benchmark synced_call(
    $gpu_forward, $gpu_W, $H, $gpu_b
) evals=1 samples=15

logit_trial = @benchmark synced_call(
    SyntherisML.gpu_batch_logit_gradients,
    $Z, $gpu_targets
) evals=1 samples=15

output_trial = @benchmark synced_call(
    SyntherisML.gpu_output_gradients,
    $G, $H
) evals=1 samples=15

embedding_trial = @benchmark synced_call(
    SyntherisML.gpu_embedding_gradients,
    $gpu_W, $G, $gpu_inputs
) evals=1 samples=15

sgd_trial = @benchmark synced_call(
    SyntherisML.gpu_sgd_model_step!,
    $gpu_E, $gpu_W, $gpu_b,
    $dE, $dW, $db, $LEARNING_RATE
) setup=reset_gpu!(
    $gpu_E, $gpu_W, $gpu_b,
    $gpu_E0, $gpu_W0, $gpu_b0
) evals=1 samples=15

println("\nSynchronized stage latencies:")

for (name, trial) in [
    "Embedding gather" => gather_trial,
    "Forward pass" => forward_trial,
    "Softmax gradients" => logit_trial,
    "Output gradients" => output_trial,
    "Embedding gradients" => embedding_trial,
    "SGD updates" => sgd_trial
]
    @printf(
    "%-24s %10.3f μs\n",
    name, median(trial).time / 1e3
    )
end

println("\nNote: stages use precomputed inputs.")
println("Their timings are not additive.")

# ==========================================
# GPU allocation snapshot
# ==========================================

println("\n=== GPU ALLOCATION SNAPSHOT ===")

reset_gpu!(
    gpu_E, gpu_W, gpu_b,
    gpu_E0, gpu_W0, gpu_b0
)

CUDA.@time gpu_step_synced!(
    gpu_E, gpu_W, gpu_b,
    gpu_inputs, gpu_targets, LEARNING_RATE
)

# ==========================================
# CUDA kernel profiler
# ==========================================

println("\n=== CUDA PROFILER ===")

reset_gpu!(
    gpu_E, gpu_W, gpu_b,
    gpu_E0, gpu_W0, gpu_b0
)

if get(ENV, "SYNTHERIS_TRACE", "0") == "1"
    CUDA.@profile trace=true gpu_step_synced!(
        gpu_E, gpu_W, gpu_b,
        gpu_inputs, gpu_targets, LEARNING_RATE
    )
else
    CUDA.@profile gpu_step_synced!(
        gpu_E, gpu_W, gpu_b,
        gpu_inputs, gpu_targets, LEARNING_RATE
    )
end

println("\nGPU profiling complete! 🦇💜⚡")
