
using SyntherisML
using Random

Random.seed!(42)

vocab_size = 45
embedding_dim = 16

embeddings = SyntherisML.initialize_embeddings(
    vocab_size, embedding_dim
)

weights, bias = SyntherisML.initialize_output_layer(
    embedding_dim, vocab_size
)

input_tokens = rand(0:vocab_size-1, 200)
target_tokens = rand(0:vocab_size-1, 200)

# ============================================
# PHASE 1: WARMUP
# ============================================

println("Warming up Syntheris training...")

SyntherisML.train_epochs(
    embeddings,
    weights,
    bias,
    input_tokens,
    target_tokens,
    1,
    0.01f0
)

# ============================================
# PHASE 2: BENCHMARK
# ============================================

GC.gc()

elapsed = @elapsed begin
    SyntherisML.train_epochs(
        embeddings,
        weights,
        bias,
        input_tokens,
        target_tokens,
        10,
        0.01f0
    )
end


println("\n=== COMPONENT BENCHMARK ===")

token_id = input_tokens[1]
target_id = target_tokens[1]

grads = SyntherisML.model_gradients(
    embeddings, weights, bias, token_id, target_id
)

# Benchmark helper
function measure_calls(f::F, iterations::Integer) where {F}
    # Warm up the supplied function.
    result = f()

    GC.gc()

    elapsed = @elapsed begin
        for _ in 1:iterations
            result = f()
        end
    end

    return (elapsed * 1000 / iterations, result)
end

iterations = 100

gradient_ms, gradient_result = measure_calls(
    () -> SyntherisML.model_gradients(
        embeddings, weights, bias, token_id, target_id
    ),
    iterations
)

sgd_ms, updated_params = measure_calls(
    () -> SyntherisML.sgd_model_step(
        embeddings, weights, bias, grads..., 0.01f0
    ),
    iterations
)

println("Gradient time: $gradient_ms ms/call")
println("SGD time: $sgd_ms ms/call")
println("Gradient / SGD ratio: $(round(gradient_ms / sgd_ms; digits=2))x")


# ============================================
# PHASE 3: RESULTS
# ============================================

updates = length(input_tokens) * 10

println("\n=== SYNTHERIS-0.1 TRAINING BENCHMARK ===")
println("Elapsed: $elapsed seconds")
println("Updates: $updates")
println("Updates/sec: $(round(updates / elapsed; digits=2))")
