using SyntherisML
using BenchmarkTools
using Random
using Statistics
using Printf

# ==================================================
# 1. Configuration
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

# All experiments share identical initial parameters.
initial_embeddings = SyntherisML.initialize_embeddings(
    vocab_size, embedding_dim
)

initial_weights, initial_bias =
SyntherisML.initialize_output_layer(
    embedding_dim, vocab_size
)

total_examples = length(inputs) * epochs

# ==================================================
# 2. Fixed-model loss evaluation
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

# ==================================================
# 3. Experiment information
# ==================================================

println("=== SYNTHERIS-0.1 WORKSPACE BENCHMARK ===")
println("Dataset:           ", basename(dataset_path))
println("Vocabulary:        ", vocab_size)
println("Embedding dim:     ", embedding_dim)
println("Training pairs:    ", length(inputs))
println("Epochs:            ", epochs)
println("Total examples:    ", total_examples)
println("Learning rate:     ", learning_rate)
println("Benchmark samples: ", samples)
println("Julia version:     ", VERSION)
println("Julia threads:     ", Threads.nthreads())

results = NamedTuple[]

# ==================================================
# 4. Test every batch size
# ==================================================

for batch_size in batch_sizes

    println("\n" * "="^65)
    println("BATCH SIZE: ", batch_size)
    println("="^65)

    updates_per_epoch = cld(length(inputs), batch_size)
    total_updates = updates_per_epoch * epochs

    println("Updates per epoch: ", updates_per_epoch)
    println("Total updates:     ", total_updates)

    # ----------------------------------------------
    # Numerical parity: Fused vectorized reference
    # ----------------------------------------------

    ref_e = copy(initial_embeddings)
    ref_w = copy(initial_weights)
    ref_b = copy(initial_bias)

    ref_history = SyntherisML.vectorized_batch_train_epochs!(
        ref_e, ref_w, ref_b,
        inputs, targets,
        epochs, batch_size, learning_rate
    )

    # ----------------------------------------------
    # Numerical parity: Workspace implementation
    # ----------------------------------------------

    ws_e = copy(initial_embeddings)
    ws_w = copy(initial_weights)
    ws_b = copy(initial_bias)

    workspace = SyntherisML.TrainingWorkspace(
        ws_e, ws_w, ws_b, batch_size
    )

    ws_history = SyntherisML.workspace_train_epochs!(
        workspace,
        ws_e, ws_w, ws_b,
        inputs, targets,
        epochs, batch_size, learning_rate
    )

    # ----------------------------------------------
    # Verify mathematical equivalence
    # ----------------------------------------------


    atol = 1e-4
    rtol = 1e-4

    @assert isapprox(ref_e, ws_e; atol=atol, rtol=rtol) "Embedding parity failed"

    @assert isapprox(ref_w, ws_w; atol=atol, rtol=rtol) "Weight parity failed"

    @assert isapprox(ref_b, ws_b; atol=atol, rtol=rtol) "Bias parity failed"

    @assert isapprox(ref_history, ws_history; atol=atol, rtol=rtol) "Loss history parity failed"

    ref_loss = mean_dataset_loss(
        ref_e, ref_w, ref_b, inputs, targets
    )

    ws_loss = mean_dataset_loss(
        ws_e, ws_w, ws_b, inputs, targets
    )

    @assert isapprox(ref_loss, ws_loss; atol=atol, rtol=rtol) "Final loss parity failed"


    println("Numerical parity: PASSED")

    @printf("Fused final loss:     %.6f\n", ref_loss)
    @printf("Workspace final loss: %.6f\n", ws_loss)

    # ----------------------------------------------
    # Fused vectorized benchmark
    # ----------------------------------------------

    println("\nBenchmarking fused vectorized training...")

    fused_trial = @benchmark SyntherisML.vectorized_batch_train_epochs!(
        e, w, b,
        $inputs, $targets,
        $epochs, $batch_size, $learning_rate
    ) setup=(
    e = copy($initial_embeddings);
    w = copy($initial_weights);
    b = copy($initial_bias)
    ) evals=1 samples=12

    # ----------------------------------------------
    # Preallocated workspace benchmark
    # ----------------------------------------------

    println("Benchmarking workspace training...")

    workspace_trial = @benchmark SyntherisML.workspace_train_epochs!(
        ws, e, w, b,
        $inputs, $targets,
        $epochs, $batch_size, $learning_rate
    ) setup=(
    e = copy($initial_embeddings);
    w = copy($initial_weights);
    b = copy($initial_bias);
    ws = SyntherisML.TrainingWorkspace(
        e, w, b, $batch_size
    )
    ) evals=1 samples=12

    # ----------------------------------------------
    # Collect measurements
    # ----------------------------------------------

    fused = median(fused_trial)
    preallocated = median(workspace_trial)

    fused_ms = fused.time / 1e6
    workspace_ms = preallocated.time / 1e6

    fused_mib = fused.memory / 1024^2
    workspace_mib = preallocated.memory / 1024^2

    fused_rate = total_examples / (fused.time / 1e9)
    workspace_rate = total_examples / (preallocated.time / 1e9)

    speedup = fused_ms / workspace_ms

    memory_reduction = 100 * (
    1 - preallocated.memory / fused.memory
    )

    allocation_reduction = 100 * (
    1 - preallocated.allocs / fused.allocs
    )

    println("\n=== BATCH RESULTS ===")

    @printf("Fused time:          %.3f ms\n", fused_ms)
    @printf("Workspace time:      %.3f ms\n", workspace_ms)
    @printf("Workspace speedup:   %.3fx\n", speedup)

    @printf("\nFused memory:        %.2f MiB\n", fused_mib)
    @printf("Workspace memory:    %.2f MiB\n", workspace_mib)
    @printf("Memory reduction:    %.2f%%\n", memory_reduction)

    @printf("\nFused allocations:   %d\n", fused.allocs)
    @printf("Workspace allocs:    %d\n", preallocated.allocs)
    @printf("Alloc reduction:     %.2f%%\n", allocation_reduction)

    @printf("\nFused examples/s:    %.0f\n", fused_rate)
    @printf("Workspace examples/s:%.0f\n", workspace_rate)

    push!(results, (
    batch_size = batch_size,
    updates = total_updates,
    fused_ms = fused_ms,
    workspace_ms = workspace_ms,
    speedup = speedup,
    fused_mib = fused_mib,
    workspace_mib = workspace_mib,
    fused_allocs = fused.allocs,
    workspace_allocs = preallocated.allocs,
    fused_rate = fused_rate,
    workspace_rate = workspace_rate,
    memory_reduction = memory_reduction,
    allocation_reduction = allocation_reduction,
    final_loss = ws_loss
    ))
end

# ==================================================
# 5. Performance summary
# ==================================================

println("\n" * "="^110)
println("SYNTHERIS: FUSED VECTORIZED VS PREALLOCATED WORKSPACE")
println("="^110)

@printf(
"%7s %12s %12s %10s %12s %12s %12s\n",
"Batch", "Fused(ms)", "Work(ms)", "Speedup",
"Fused(MiB)", "Work(MiB)", "Final Loss"
)

println("-"^110)

for r in results
    @printf(
    "%7d %12.3f %12.3f %9.3fx %12.2f %12.2f %12.6f\n",
    r.batch_size,
    r.fused_ms,
    r.workspace_ms,
    r.speedup,
    r.fused_mib,
    r.workspace_mib,
    r.final_loss
    )
end

# ==================================================
# 6. Allocation comparison
# ==================================================

println("\n=== ALLOCATION COMPARISON ===")

@printf(
"%7s %15s %15s %14s %14s\n",
"Batch", "Fused allocs", "Work allocs",
"Alloc saved %", "Memory saved %"
)

for r in results
    @printf(
    "%7d %15d %15d %13.2f%% %13.2f%%\n",
    r.batch_size,
    r.fused_allocs,
    r.workspace_allocs,
    r.allocation_reduction,
    r.memory_reduction
    )
end

# ==================================================
# 7. Throughput comparison
# ==================================================

println("\n=== TRAINING THROUGHPUT ===")

@printf(
"%7s %20s %20s\n",
"Batch", "Fused examples/s", "Workspace examples/s"
)

for r in results
    @printf(
    "%7d %20.0f %20.0f\n",
    r.batch_size,
    r.fused_rate,
    r.workspace_rate
    )
end

# ==================================================
# 8. Best workspace result
# ==================================================

best_index = argmin([r.workspace_ms for r in results])
best = results[best_index]

println("\n=== FASTEST WORKSPACE CONFIGURATION ===")

@printf("Batch size:          %d\n", best.batch_size)
@printf("Training time:       %.3f ms\n", best.workspace_ms)
@printf("Examples/second:     %.0f\n", best.workspace_rate)
@printf("Memory allocated:    %.2f MiB\n", best.workspace_mib)
@printf("Allocation count:    %d\n", best.workspace_allocs)
@printf("Speedup vs fused:    %.3fx\n", best.speedup)
@printf("Final model loss:    %.6f\n", best.final_loss)

println("\nBenchmark complete! 🦇💜")
