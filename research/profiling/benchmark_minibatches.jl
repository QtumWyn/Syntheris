
using SyntherisML
using BenchmarkTools
using Random
using Printf
using Statistics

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

# All experiments start from identical parameters.
initial_embeddings = SyntherisML.initialize_embeddings(
    vocab_size, embedding_dim
)

initial_weights, initial_bias =
SyntherisML.initialize_output_layer(
    embedding_dim, vocab_size
)

total_examples = length(inputs) * epochs

# ==================================================
# Fixed-parameter dataset evaluation
# ==================================================

function mean_dataset_loss(
embeddings::AbstractMatrix{<:AbstractFloat},
weights::AbstractMatrix{<:AbstractFloat},
bias::AbstractVector{<:AbstractFloat},
inputs::AbstractVector{<:Integer},
targets::AbstractVector{<:Integer}
)::Float64

    total_loss = 0.0

    for (input_id, target_id) in zip(inputs, targets)
        total_loss += SyntherisML.neural_token_loss(
            embeddings, weights, bias,
            input_id, target_id
        )
    end

    return total_loss / length(inputs)
end

initial_loss = mean_dataset_loss(
    initial_embeddings, initial_weights,
    initial_bias, inputs, targets
)

println("=== SYNTHERIS-0.1 MINIBATCH BENCHMARK ===")
println("Dataset:           ", basename(dataset_path))
println("Vocabulary:        ", vocab_size)
println("Embedding dim:     ", embedding_dim)
println("Training pairs:    ", length(inputs))
println("Epochs:            ", epochs)
println("Learning rate:     ", learning_rate)
println("Benchmark samples: ", samples)
println("Initial loss:      ", initial_loss)

results = NamedTuple[]

# ==================================================
# Run each batch-size experiment
# ==================================================

for batch_size in batch_sizes

    println("\n" * "="^55)
    println("BATCH SIZE: ", batch_size)
    println("="^55)

    updates_per_epoch = cld(length(inputs), batch_size)
    total_updates = updates_per_epoch * epochs

    println("Updates per epoch: ", updates_per_epoch)
    println("Total updates:     ", total_updates)

    # ----------------------------------------------
    # Training quality
    # ----------------------------------------------

    # Use independent copies for this training run.
    e = copy(initial_embeddings)
    w = copy(initial_weights)
    b = copy(initial_bias)

    history = SyntherisML.batch_analytical_train_epochs!(
        e, w, b,
        inputs, targets,
        epochs, batch_size, learning_rate
    )

    # Mean online pre-update loss in the final epoch.
    final_epoch_loss = history[end]

    # Evaluate every example using the FINAL model.
    final_model_loss = mean_dataset_loss(
        e, w, b, inputs, targets
    )

    @assert all(isfinite, history)
    @assert isfinite(final_model_loss)

    println("\nEpoch loss history:")
    for (epoch, loss) in enumerate(history)
        @printf("  Epoch %d: %.6f\n", epoch, loss)
    end

    @printf(
    "\nFinal fixed-model loss: %.6f\n",
    final_model_loss
    )

    # ----------------------------------------------
    # Performance benchmark
    # ----------------------------------------------

    println("\nBenchmarking...")

    # Fresh parameter copies for each evaluation.
    # The setup cost is excluded from the timing.
    trial = @benchmark SyntherisML.batch_analytical_train_epochs!(
        e, w, b,
        $inputs, $targets,
        $epochs, $batch_size, $learning_rate
    ) setup=(
    e = copy($initial_embeddings);
    w = copy($initial_weights);
    b = copy($initial_bias)
    ) evals=1 samples=samples

    estimate = median(trial)

    elapsed_seconds = estimate.time / 1e9
    elapsed_ms = estimate.time / 1e6
    memory_mib = estimate.memory / (1024^2)

    examples_per_second = total_examples / elapsed_seconds
    updates_per_second = total_updates / elapsed_seconds

    @printf("Median training time: %.3f ms\n", elapsed_ms)
    @printf("Allocated memory:     %.2f MiB\n", memory_mib)
    @printf("Allocations:          %d\n", estimate.allocs)
    @printf("Examples/second:      %.0f\n", examples_per_second)
    @printf("Updates/second:       %.0f\n", updates_per_second)

    push!(results, (
    batch_size = batch_size,
    updates = total_updates,
    time_ms = elapsed_ms,
    memory_mib = memory_mib,
    allocations = estimate.allocs,
    throughput = examples_per_second,
    epoch_loss = final_epoch_loss,
    model_loss = final_model_loss
    ))
end

# ==================================================
# Summary
# ==================================================

println("\n" * "="^115)
println("SYNTHERIS MINIBATCH PERFORMANCE COMPARISON")
println("="^115)

@printf(
"%7s %9s %11s %12s %13s %13s %12s %12s\n",
"Batch", "Updates", "Time(ms)", "Memory(MiB)",
"Allocations", "Examples/s", "Epoch Loss", "Final Loss"
)

println("-"^115)

for result in results
    @printf(
    "%7d %9d %11.3f %12.2f %13d %13.0f %12.6f %12.6f\n",
    result.batch_size,
    result.updates,
    result.time_ms,
    result.memory_mib,
    result.allocations,
    result.throughput,
    result.epoch_loss,
    result.model_loss
    )
end

# ==================================================
# Identify fastest configuration
# ==================================================

fastest_index = argmin([
    result.time_ms for result in results
])

fastest = results[fastest_index]
baseline = first(results)

speedup = baseline.time_ms / fastest.time_ms

println("\n=== FASTEST CONFIGURATION ===")

@printf("Batch size:          %d\n", fastest.batch_size)
@printf("Training time:       %.3f ms\n", fastest.time_ms)
@printf("Examples/second:     %.0f\n", fastest.throughput)
@printf("Speedup vs batch 1:  %.3fx\n", speedup)
@printf("Final model loss:    %.6f\n", fastest.model_loss)

println("\nBenchmark complete! 🦇💜")
