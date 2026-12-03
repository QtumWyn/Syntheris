
using SyntherisML
using Random
using Printf
using LinearAlgebra
using Test

const CONTEXT_LENGTH = 8
const EMBEDDING_DIM = 32
const HIDDEN_UNITS = 128
const BATCH_SIZE = 4
const TRAINING_STEPS = 100
const LEARNING_RATE = 0.1f0

dataset_path = normpath(joinpath(
    @__DIR__, "..", "..",
    "datasets", "raw", "physics",
    "galactic_evolution.txt"
))

text = read(dataset_path, String)

vocab = SyntherisML.build_vocabulary(text)
tokens = Int32.(SyntherisML.encode(text, vocab))

contexts, targets =
SyntherisML.build_context_windows(
    tokens, CONTEXT_LENGTH
)

X = contexts[:, 1:BATCH_SIZE]
y = targets[1:BATCH_SIZE]

rng = MersenneTwister(42)

V = length(vocab)
D = EMBEDDING_DIM
C = CONTEXT_LENGTH
F = HIDDEN_UNITS

E = 0.05f0 .* randn(rng, Float32, V, D)
W1 = 0.05f0 .* randn(rng, Float32, F, C * D)
b1 = zeros(Float32, F)
W2 = 0.05f0 .* randn(rng, Float32, V, F)
b2 = zeros(Float32, V)

params = (E, W1, b1, W2, b2)
originals = deepcopy(params)

function evaluate_loss(params, X, y)
    E, W1, b1, W2, b2 = params

    H = SyntherisML.gather_context_embeddings(E, X)

    Q = SyntherisML.context_hidden_activations(
        H, W1, b1
    )

    Z = SyntherisML.context_output_logits(
        Q, W2, b2
    )

    return SyntherisML.batch_cross_entropy_loss(Z, y)
end

initial_loss = evaluate_loss(params, X, y)

losses = Float32[]

println("=== SYNTHERIS-0.2 TRAINING STEP 017 ===")

println("Vocabulary size: ", V)
println("Context length: ", C)
println("Embedding dimension: ", D)
println("Hidden neurons: ", F)
println("Batch size: ", BATCH_SIZE)
println("Training steps: ", TRAINING_STEPS)
println("Learning rate: ", LEARNING_RATE)

@printf("\nInitial loss: %.8f\n", initial_loss)

println("\n=== TRAINING ===")

for step in 1:TRAINING_STEPS

    loss = SyntherisML.context_train_step!(
        params..., X, y, LEARNING_RATE
    )

    push!(losses, loss)

    if step == 1 || step % 10 == 0
        @printf(
        "Step %3d | Pre-update loss: %.8f | Perplexity: %.6f\n",
        step,
        loss,
        exp(loss)
        )
    end
end

final_loss = evaluate_loss(params, X, y)

reduction = 100 * (
initial_loss - final_loss
) / initial_loss

println("\n=== TRAINING RESULTS ===")

@printf("Initial loss: %.8f\n", initial_loss)
@printf("Final loss: %.8f\n", final_loss)
@printf("Loss reduction: %.4f%%\n", reduction)

@printf(
"Initial perplexity: %.6f\n",
exp(initial_loss)
)

@printf(
"Final perplexity: %.6f\n",
exp(final_loss)
)

println("\n=== PARAMETER MOVEMENT ===")

names = (
"Embeddings",
"Hidden weights",
"Hidden biases",
"Output weights",
"Output biases"
)

for (name, parameter, original) in zip(
    names, params, originals
)
    @printf(
    "%-16s | Change norm: %.8f\n",
    name,
    norm(parameter - original)
    )
end

# ==========================================
# Verification
# ==========================================

@testset "Real-corpus training · 017" begin

    @test length(losses) == TRAINING_STEPS
    @test all(isfinite, losses)
    @test isfinite(final_loss)

    @test first(losses) ≈ initial_loss

    @test final_loss < initial_loss
    @test final_loss < initial_loss * 0.5f0

    @test exp(final_loss) < exp(initial_loss)

    for (parameter, original) in zip(
        params, originals
    )
        @test all(isfinite, parameter)
        @test parameter != original
        @test size(parameter) == size(original)
        @test eltype(parameter) == Float32
    end

    # Verify that unused embeddings remain unchanged.
    active_rows = Set(Int.(vec(X)) .+ 1)

    inactive_rows = [
        row for row in 1:V
        if row ∉ active_rows
    ]

    @test E[inactive_rows, :] ==
    originals[1][inactive_rows, :]
end

println("\nSyntheris has learned! 🦇💜")
