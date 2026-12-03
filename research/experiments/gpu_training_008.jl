
using CUDA
using SyntherisML
using Random
using Statistics
using Printf
using Test
using LinearAlgebra

CUDA.functional() || error("CUDA unavailable")
CUDA.allowscalar(false)

# ==========================================
# Configuration
# ==========================================

const EPOCHS = 5
const BATCH_SIZE = 256
const EMBEDDING_DIM = 16
const LEARNING_RATE = 0.01f0
const SAMPLES = 3

println("=== SYNTHERIS REAL-CORPUS GPU TRAINING 008 ===")
println("Julia: ", VERSION)
println("GPU: ", CUDA.device())
println("Julia threads: ", Threads.nthreads())
println("BLAS threads: ", BLAS.get_num_threads())

# ==========================================
# Dataset
# ==========================================

dataset_path = normpath(joinpath(
    @__DIR__,
    "..", "..",
    "datasets", "raw", "physics",
    "galactic_evolution.txt"
))

text = read(dataset_path, String)

vocab = SyntherisML.build_vocabulary(text)

raw_inputs, raw_targets =
SyntherisML.build_training_pairs(text, vocab)

inputs = Int32.(raw_inputs)
targets = Int32.(raw_targets)

V = length(vocab)
N = length(inputs)
D = EMBEDDING_DIM
B = BATCH_SIZE

@assert N == length(targets)
@assert N > 0

println("\nDataset: ", basename(dataset_path))
println("Vocabulary size: ", V)
println("Training pairs: ", N)
println("Embedding dimension: ", D)
println("Batch size: ", B)
println("Epochs: ", EPOCHS)
println("Learning rate: ", LEARNING_RATE)

# ==========================================
# Reproducible initialization
# ==========================================

rng = MersenneTwister(42)

E0 = randn(rng, Float32, V, D)
W0 = randn(rng, Float32, V, D)
b0 = zeros(Float32, V)

# ==========================================
# GPU multi-epoch training
# ==========================================

function gpu_train_epochs!(
E::CuArray{T,2},
W::CuArray{T,2},
b::CuArray{T,1},
inputs::CuArray{I,1},
targets::CuArray{I,1},
epochs::Int,
batch_size::Int,
learning_rate::Real
)::Vector{Float64} where {T<:AbstractFloat,I<:Integer}

    N = length(inputs)

    N > 0 || throw(ArgumentError("Empty dataset"))
    length(targets) == N ||
    throw(DimensionMismatch("Dataset lengths differ"))
    epochs > 0 || throw(ArgumentError("Invalid epochs"))
    batch_size > 0 ||
    throw(ArgumentError("Invalid batch size"))

    history = Float64[]

    for epoch in 1:epochs
        total_loss = 0.0

        for first_index in 1:batch_size:N
            last_index = min(
                first_index + batch_size - 1, N
            )

            # GPU-resident minibatch slices.
            batch_inputs =
            inputs[first_index:last_index]

            batch_targets =
            targets[first_index:last_index]

            # Your real model implementation!
            batch_loss =
            SyntherisML.gpu_batch_train_step!(
                E, W, b,
                batch_inputs,
                batch_targets,
                learning_rate
            )

            # Weighted accumulation handles
            # a smaller final minibatch.
            batch_count =
            last_index - first_index + 1

            total_loss += batch_loss * batch_count
        end

        push!(history, total_loss / N)
    end

    return history
end

# ==========================================
# CPU training runner
# ==========================================

function run_cpu(
E0, W0, b0, inputs, targets,
epochs, batch_size, learning_rate
)
    E = copy(E0)
    W = copy(W0)
    b = copy(b0)

    workspace = SyntherisML.TrainingWorkspace(
        E, W, b, batch_size
    )

    start_ns = time_ns()

    history = SyntherisML.workspace_train_epochs!(
        workspace,
        E, W, b,
        inputs, targets,
        epochs, batch_size, learning_rate
    )

    elapsed = (time_ns() - start_ns) / 1e9

    return (; E, W, b, history, elapsed)
end

# ==========================================
# GPU training runner
# ==========================================

function run_gpu(
E0, W0, b0, inputs, targets,
epochs, batch_size, learning_rate
)
    # Transfers excluded from timing.
    E = CuArray(E0)
    W = CuArray(W0)
    b = CuArray(b0)

    d_inputs = CuArray(inputs)
    d_targets = CuArray(targets)

    CUDA.synchronize()

    start_ns = time_ns()

    history = gpu_train_epochs!(
        E, W, b,
        d_inputs, d_targets,
        epochs, batch_size, learning_rate
    )

    # Include completed GPU execution.
    CUDA.synchronize()

    elapsed = (time_ns() - start_ns) / 1e9

    # Downloads excluded from timing.
    return (;
    E = Array(E),
    W = Array(W),
    b = Array(b),
    history,
    elapsed
    )
end

# ==========================================
# Fixed-parameter loss evaluation
# ==========================================

function evaluate_fixed_loss(
E, W, b, inputs, targets
)::Float64

    logits = SyntherisML.batch_forward_logits(
        E, W, b, inputs
    )

    return SyntherisML.batch_cross_entropy_loss(
        logits, targets
    )
end

# ==========================================
# Warmup
# ==========================================

println("\nWarming up CPU and GPU...")

run_cpu(
    E0, W0, b0, inputs, targets,
    1, B, LEARNING_RATE
)

run_gpu(
    E0, W0, b0, inputs, targets,
    1, B, LEARNING_RATE
)

# ==========================================
# Benchmark
# ==========================================

println("\nRunning $SAMPLES measured trials...")

cpu_runs = []
gpu_runs = []

for trial in 1:SAMPLES
    cpu = run_cpu(
        E0, W0, b0, inputs, targets,
        EPOCHS, B, LEARNING_RATE
    )

    gpu = run_gpu(
        E0, W0, b0, inputs, targets,
        EPOCHS, B, LEARNING_RATE
    )

    push!(cpu_runs, cpu)
    push!(gpu_runs, gpu)

    @printf(
    "Trial %d | CPU %.3f ms | GPU %.3f ms\n",
    trial,
    cpu.elapsed * 1000,
    gpu.elapsed * 1000
    )
end

cpu = cpu_runs[end]
gpu = gpu_runs[end]

cpu_seconds = median(r.elapsed for r in cpu_runs)
gpu_seconds = median(r.elapsed for r in gpu_runs)

presentations = N * EPOCHS

# ==========================================
# Loss and numerical parity
# ==========================================

initial_loss = evaluate_fixed_loss(
    E0, W0, b0, inputs, targets
)

final_cpu_loss = evaluate_fixed_loss(
    cpu.E, cpu.W, cpu.b, inputs, targets
)

final_gpu_loss = evaluate_fixed_loss(
    gpu.E, gpu.W, gpu.b, inputs, targets
)

max_E_error = maximum(abs.(cpu.E .- gpu.E))
max_W_error = maximum(abs.(cpu.W .- gpu.W))
max_b_error = maximum(abs.(cpu.b .- gpu.b))

println("\n=== EPOCH LOSS COMPARISON ===")

for epoch in 1:EPOCHS
    @printf(
    "Epoch %d | CPU %.6f | GPU %.6f\n",
    epoch,
    cpu.history[epoch],
    gpu.history[epoch]
    )
end

println("\n=== FINAL MODEL PARITY ===")

@printf("Initial fixed loss: %.8f\n", initial_loss)
@printf("Final CPU loss:    %.8f\n", final_cpu_loss)
@printf("Final GPU loss:    %.8f\n", final_gpu_loss)

@printf("Max embedding error: %.8g\n", max_E_error)
@printf("Max weight error:    %.8g\n", max_W_error)
@printf("Max bias error:      %.8g\n", max_b_error)

# ==========================================
# Performance results
# ==========================================

cpu_rate = presentations / cpu_seconds
gpu_rate = presentations / gpu_seconds
gpu_speedup = cpu_seconds / gpu_seconds

println("\n=== PERFORMANCE RESULTS ===")

@printf("Training presentations: %d\n", presentations)
@printf("CPU median: %.3f ms\n", cpu_seconds * 1000)
@printf("GPU median: %.3f ms\n", gpu_seconds * 1000)

@printf("CPU presentations/sec: %.0f\n", cpu_rate)
@printf("GPU presentations/sec: %.0f\n", gpu_rate)
@printf("GPU speedup: %.3fx\n", gpu_speedup)

println(
    gpu_speedup > 1 ?
    "Winner: RTX 5070 ⚡" :
    "Winner: Optimized CPU 🦇"
)

# ==========================================
# Assertions
# ==========================================

@testset "Real-corpus GPU parity · 008" begin
    @test length(cpu.history) == EPOCHS
    @test length(gpu.history) == EPOCHS

    @test isapprox(
        cpu.history, gpu.history;
            atol=2e-3, rtol=2e-3
    )

    @test isapprox(
        cpu.E, gpu.E;
            atol=2e-3, rtol=2e-3
    )

    @test isapprox(
        cpu.W, gpu.W;
            atol=2e-3, rtol=2e-3
    )

    @test isapprox(
        cpu.b, gpu.b;
            atol=2e-3, rtol=2e-3
    )

    @test isapprox(
        final_cpu_loss, final_gpu_loss;
            atol=2e-3, rtol=2e-3
    )

    @test all(isfinite, gpu.history)
end

println("\nReal-corpus training complete! 🦇💜⚡")
