
using SyntherisML
using BenchmarkTools
using Random
using Printf

# ==========================================
# Configuration
# ==========================================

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

dim = 16
vocab_size = length(vocabulary)
epochs = 5
learning_rate = 0.01f0

embeddings = SyntherisML.initialize_embeddings(vocab_size, dim)
weights, bias = SyntherisML.initialize_output_layer(dim, vocab_size)

total_updates = length(inputs) * epochs

println("=== SYNTHERIS-0.1 TRAINING BENCHMARK ===")
println("Dataset:         ", basename(dataset_path))
println("Vocabulary:      ", vocab_size)
println("Embedding dim:   ", dim)
println("Training pairs:  ", length(inputs))
println("Epochs:          ", epochs)
println("Total updates:   ", total_updates)
println("Learning rate:   ", learning_rate)

# ==========================================
# Correctness verification
# ==========================================

println("\n=== TRAINING PARITY CHECK ===")

dense_e, dense_w, dense_b, dense_history =
SyntherisML.analytical_train_epochs(
    embeddings, weights, bias,
    inputs, targets, epochs, learning_rate
)

sparse_e = copy(embeddings)
sparse_w = copy(weights)
sparse_b = copy(bias)

sparse_history =
SyntherisML.sparse_analytical_train_epochs!(
    sparse_e, sparse_w, sparse_b,
    inputs, targets, epochs, learning_rate
)

for (dense, sparse) in zip(
    (dense_e, dense_w, dense_b, dense_history),
    (sparse_e, sparse_w, sparse_b, sparse_history)
)
    @assert isapprox(dense, sparse; atol=1e-5, rtol=1e-5)
end

println("Dense and sparse training parity: PASSED")
println("Final dense epoch loss:  ", dense_history[end])
println("Final sparse epoch loss: ", sparse_history[end])

# ==========================================
# Dense analytical benchmark
# ==========================================

println("\n=== DENSE ANALYTICAL TRAINING ===")

dense_trial = @benchmark SyntherisML.analytical_train_epochs(
    $embeddings, $weights, $bias,
    $inputs, $targets, $epochs, $learning_rate
) evals=1 samples=20

display(dense_trial)

# ==========================================
# In-place sparse analytical benchmark
# ==========================================

println("\n=== IN-PLACE SPARSE TRAINING ===")

sparse_trial = @benchmark SyntherisML.sparse_analytical_train_epochs!(
    e, w, b,
    $inputs, $targets, $epochs, $learning_rate
) setup=(
e = copy($embeddings);
w = copy($weights);
b = copy($bias)
) evals=1 samples=20

display(sparse_trial)

# ==========================================
# Performance comparison
# ==========================================

dense_result = median(dense_trial)
sparse_result = median(sparse_trial)

dense_seconds = dense_result.time / 1e9
sparse_seconds = sparse_result.time / 1e9

dense_throughput = total_updates / dense_seconds
sparse_throughput = total_updates / sparse_seconds

speedup = dense_seconds / sparse_seconds

memory_reduction = 100 * (
1 - sparse_result.memory / dense_result.memory
)

allocation_reduction = 100 * (
1 - sparse_result.allocs / dense_result.allocs
)

println("\n=== PERFORMANCE COMPARISON ===")

@printf("%-25s %15s %15s\n", "Metric", "Dense", "Sparse")
println("-"^59)

@printf(
"%-25s %15.3f %15.3f\n",
"Time (ms)",
dense_seconds * 1000,
sparse_seconds * 1000
)

@printf(
"%-25s %15.2f %15.2f\n",
"Memory (KiB)",
dense_result.memory / 1024,
sparse_result.memory / 1024
)

@printf(
"%-25s %15d %15d\n",
"Allocations",
dense_result.allocs,
sparse_result.allocs
)

@printf(
"%-25s %15.0f %15.0f\n",
"Examples/second",
dense_throughput,
sparse_throughput
)

println("\n=== OPTIMIZATION RESULTS ===")

@printf("Training speedup:      %.3fx\n", speedup)
@printf("Memory reduction:      %.2f%%\n", memory_reduction)
@printf("Allocation reduction:  %.2f%%\n", allocation_reduction)

println("\nBenchmark complete. 🦇")
