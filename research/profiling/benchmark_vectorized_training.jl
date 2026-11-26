
using SyntherisML
using BenchmarkTools
using Random
using Statistics
using Printf

# ==================================================
# Configuration
# ==================================================

dataset_path = normpath(joinpath(
    @__DIR__, "..", "..",
    "datasets", "raw", "physics",
    "galactic_evolution.txt"
))

text = read(dataset_path, String)
vocabulary = SyntherisML.build_vocabulary(text)

inputs, targets = SyntherisML.build_training_pairs(
    text, vocabulary
)

Random.seed!(42)

vocab_size = length(vocabulary)
embedding_dim = 16
epochs = 5
learning_rate = 0.01f0
batch_sizes = [1, 8, 32, 128, 256]
samples = 12

initial_embeddings = SyntherisML.initialize_embeddings(
    vocab_size, embedding_dim
)

initial_weights, initial_bias =
SyntherisML.initialize_output_layer(
    embedding_dim, vocab_size
)

total_examples = length(inputs) * epochs

# ==================================================
# Fixed-model loss evaluation
# ==================================================

function mean_dataset_loss(
embeddings::AbstractMatrix{<:AbstractFloat},
weights::AbstractMatrix{<:AbstractFloat},
bias::AbstractVector{<:AbstractFloat},
inputs::AbstractVector{<:Integer},
targets::AbstractVector{<:Integer}
)::Float64

    total = 0.0

    for (input_id, target_id) in zip(inputs, targets)
        total += SyntherisML.neural_token_loss(
            embeddings, weights, bias,
            input_id, target_id
        )
    end

    return total / length(inputs)
end

println("=== SYNTHERIS-0.1 VECTORIZATION BENCHMARK ===")
println("Dataset:           ", basename(dataset_path))
println("Vocabulary:        ", vocab_size)
println("Embedding dim:     ", embedding_dim)
println("Training pairs:    ", length(inputs))
println("Epochs:            ", epochs)
println("Learning rate:     ", learning_rate)
println("Benchmark samples: ", samples)

results = NamedTuple[]

# ==================================================
# Benchmark each batch size
# ==================================================

for batch_size in batch_sizes

    println("\n" * "="^65)
    println("BATCH SIZE: ", batch_size)
    println("="^65)

    updates = cld(length(inputs), batch_size) * epochs

    # ----------------------------------------------
    # Correctness: Sequential reference
    # ----------------------------------------------

    seq_e = copy(initial_embeddings)
    seq_w = copy(initial_weights)
    seq_b = copy(initial_bias)

    seq_history = SyntherisML.batch_analytical_train_epochs!(
        seq_e, seq_w, seq_b,
        inputs, targets,
        epochs, batch_size, learning_rate
    )

    # ----------------------------------------------
    # Correctness: Vectorized implementation
    # ----------------------------------------------

    vec_e = copy(initial_embeddings)
    vec_w = copy(initial_weights)
    vec_b = copy(initial_bias)

    vec_history = SyntherisML.vectorized_batch_train_epochs!(
        vec_e, vec_w, vec_b,
        inputs, targets,
        epochs, batch_size, learning_rate
    )

    # ----------------------------------------------
    # Numerical parity verification
    # ----------------------------------------------

    atol = 1e-4
    rtol = 1e-4

    @assert isapprox(seq_e, vec_e; atol, rtol) "Embedding parity failed"
    @assert isapprox(seq_w, vec_w; atol, rtol) "Weight parity failed"
    @assert isapprox(seq_b, vec_b; atol, rtol) "Bias parity failed"
    @assert isapprox(seq_history, vec_history; atol, rtol) "Loss history parity failed"

    seq_loss = mean_dataset_loss(
        seq_e, seq_w, seq_b, inputs, targets
    )

    vec_loss = mean_dataset_loss(
        vec_e, vec_w, vec_b, inputs, targets
    )

    @assert isapprox(seq_loss, vec_loss; atol, rtol)

    println("Numerical parity: PASSED")

    @printf("Sequential final loss: %.6f\n", seq_loss)
    @printf("Vectorized final loss: %.6f\n", vec_loss)
    println("Optimizer updates:     ", updates)

    # ----------------------------------------------
    # Sequential minibatch benchmark
    # ----------------------------------------------

    println("\nBenchmarking sequential training...")

    sequential_trial = @benchmark SyntherisML.batch_analytical_train_epochs!(
        e, w, b,
        $inputs, $targets,
        $epochs, $batch_size, $learning_rate
    ) setup=(
    e = copy($initial_embeddings);
    w = copy($initial_weights);
    b = copy($initial_bias)
    ) evals=1 samples=samples

    # ----------------------------------------------
    # Vectorized minibatch benchmark
    # ----------------------------------------------

    println("Benchmarking vectorized training...")

    vectorized_trial = @benchmark SyntherisML.vectorized_batch_train_epochs!(
        e, w, b,
        $inputs, $targets,
        $epochs, $batch_size, $learning_rate
    ) setup=(
    e = copy($initial_embeddings);
    w = copy($initial_weights);
    b = copy($initial_bias)
    ) evals=1 samples=samples

    # ----------------------------------------------
    # Performance measurements
    # ----------------------------------------------

    sequential = median(sequential_trial)
    vectorized = median(vectorized_trial)

    seq_ms = sequential.time / 1e6
    vec_ms = vectorized.time / 1e6

    seq_memory = sequential.memory / 1024^2
    vec_memory = vectorized.memory / 1024^2

    seq_throughput = total_examples / (sequential.time / 1e9)
    vec_throughput = total_examples / (vectorized.time / 1e9)

    speedup = seq_ms / vec_ms
    memory_reduction = 100 * (
    1 - vectorized.memory / sequential.memory
    )

    @printf("\nSequential time:    %.3f ms\n", seq_ms)
    @printf("Vectorized time:    %.3f ms\n", vec_ms)
    @printf("Speedup:            %.3fx\n", speedup)

    @printf("\nSequential memory:  %.2f MiB\n", seq_memory)
    @printf("Vectorized memory:  %.2f MiB\n", vec_memory)
    @printf("Memory reduction:   %.2f%%\n", memory_reduction)

    @printf("\nSequential rate:    %.0f examples/s\n", seq_throughput)
    @printf("Vectorized rate:    %.0f examples/s\n", vec_throughput)

    push!(results, (
    batch_size = batch_size,
    updates = updates,
    seq_ms = seq_ms,
    vec_ms = vec_ms,
    speedup = speedup,
    seq_memory = seq_memory,
    vec_memory = vec_memory,
    seq_allocs = sequential.allocs,
    vec_allocs = vectorized.allocs,
    seq_throughput = seq_throughput,
    vec_throughput = vec_throughput,
    final_loss = vec_loss
    ))
end

# ==================================================
# Final comparison
# ==================================================

println("\n" * "="^115)
println("SYNTHERIS-0.1: SEQUENTIAL VS VECTORIZED")
println("="^115)

@printf(
"%7s %12s %12s %10s %12s %12s %14s\n",
"Batch", "Seq (ms)", "Vec (ms)", "Speedup",
"Seq (MiB)", "Vec (MiB)", "Final Loss"
)

println("-"^115)

for r in results
    @printf(
    "%7d %12.3f %12.3f %9.3fx %12.2f %12.2f %14.6f\n",
    r.batch_size,
    r.seq_ms,
    r.vec_ms,
    r.speedup,
    r.seq_memory,
    r.vec_memory,
    r.final_loss
    )
end

println("\n=== THROUGHPUT ===")

@printf(
"%7s %18s %18s %18s %18s\n",
"Batch", "Seq examples/s", "Vec examples/s",
"Seq allocations", "Vec allocations"
)

for r in results
    @printf(
    "%7d %18.0f %18.0f %18d %18d\n",
    r.batch_size,
    r.seq_throughput,
    r.vec_throughput,
    r.seq_allocs,
    r.vec_allocs
    )
end

# ==================================================
# Best vectorization speedup
# ==================================================

best_index = argmax([r.speedup for r in results])
best = results[best_index]

println("\n=== BEST VECTORIZATION SPEEDUP ===")

@printf("Batch size:        %d\n", best.batch_size)
@printf("Speedup:           %.3fx\n", best.speedup)
@printf("Vectorized time:   %.3f ms\n", best.vec_ms)
@printf("Examples/second:   %.0f\n", best.vec_throughput)
@printf("Final model loss:  %.6f\n", best.final_loss)

println("\nBenchmark complete! 🦇💜")
