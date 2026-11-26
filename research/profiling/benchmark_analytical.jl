
using SyntherisML
using Random
using BenchmarkTools

rng = MersenneTwister(42)

vocab_size = 45
embedding_dim = 16

embeddings = randn(rng, Float32, vocab_size, embedding_dim)
weights = randn(rng, Float32, vocab_size, embedding_dim)
bias = zeros(Float32, vocab_size)

token_id = 3
target_id = 19
learning_rate = 0.01f0

# Verify correctness before benchmarking.
automatic = SyntherisML.model_gradients(
    embeddings, weights, bias, token_id, target_id
)

analytical = SyntherisML.analytical_model_gradients(
    embeddings, weights, bias, token_id, target_id
)

@assert all(
    isapprox(a, b; atol=1e-5)
    for (a, b) in zip(automatic, analytical)
)

println("\n=== GRADIENT COMPUTATION ===")

println("\nZygote:")
@btime SyntherisML.model_gradients(
    $embeddings, $weights, $bias, $token_id, $target_id
)

println("\nAnalytical:")
@btime SyntherisML.analytical_model_gradients(
    $embeddings, $weights, $bias, $token_id, $target_id
)

println("\n=== COMPLETE TRAINING STEP ===")

println("\nZygote:")
@btime SyntherisML.train_step(
    $embeddings, $weights, $bias,
    $token_id, $target_id, $learning_rate
)

println("\nAnalytical:")
@btime SyntherisML.analytical_train_step(
    $embeddings, $weights, $bias,
    $token_id, $target_id, $learning_rate
)


println("\n=== MULTI-EPOCH TRAINING ===")

small_inputs = rand(rng, 0:vocab_size-1, 30)
small_targets = rand(rng, 0:vocab_size-1, 30)

println("\nZygote epochs:")
@btime SyntherisML.train_epochs(
    $embeddings, $weights, $bias,
    $small_inputs, $small_targets,
    2, $learning_rate
) samples=10 evals=1

println("\nAnalytical epochs:")
@btime SyntherisML.analytical_train_epochs(
    $embeddings, $weights, $bias,
    $small_inputs, $small_targets,
    2, $learning_rate
) samples=10 evals=1

println("\n=== DENSE VS SPARSE ANALYTICAL ===")

println("\nDense analytical gradients:")
@btime SyntherisML.analytical_model_gradients(
    $embeddings, $weights, $bias,
    $token_id, $target_id
)

println("\nSparse analytical gradients:")
@btime SyntherisML.sparse_analytical_gradients(
    $embeddings, $weights, $bias,
    $token_id, $target_id
)

println("\nDense analytical training step:")
@btime SyntherisML.analytical_train_step(
    $embeddings, $weights, $bias,
    $token_id, $target_id, $learning_rate
)

println("\nSparse analytical training step:")
@btime SyntherisML.sparse_analytical_train_step(
    $embeddings, $weights, $bias,
    $token_id, $target_id, $learning_rate
)
