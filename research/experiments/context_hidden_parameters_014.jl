
using SyntherisML
using Random
using Printf
using LinearAlgebra
using Test

const CONTEXT_LENGTH = 8
const EMBEDDING_DIM = 32
const HIDDEN_UNITS = 128
const BATCH_SIZE = 4

# ==========================================
# Load real corpus
# ==========================================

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

# ==========================================
# Initialize model
# ==========================================

rng = MersenneTwister(42)

V = length(vocab)
D = EMBEDDING_DIM
C = CONTEXT_LENGTH
F = HIDDEN_UNITS
B = BATCH_SIZE

E = 0.05f0 .* randn(rng, Float32, V, D)
W1 = 0.05f0 .* randn(rng, Float32, F, C * D)
b1 = zeros(Float32, F)
W2 = 0.05f0 .* randn(rng, Float32, V, F)
b2 = zeros(Float32, V)

# ==========================================
# Forward propagation
# ==========================================

H = SyntherisML.gather_context_embeddings(E, X)

Q = SyntherisML.context_hidden_activations(
    H, W1, b1
)

Z = SyntherisML.context_output_logits(
    Q, W2, b2
)

loss = SyntherisML.batch_cross_entropy_loss(
    Z, y
)

# ==========================================
# Backward propagation
# ==========================================

G = SyntherisML.batch_logit_gradients(Z, y)

Δ = SyntherisML.context_hidden_gradients(
    Q, W2, G
)

grads =
SyntherisML.context_hidden_parameter_gradients(
    H, W1, Δ
)

# Independent algebraic references.
expected_W1 = Δ * H'
expected_b1 = vec(sum(Δ; dims=2))
expected_H = W1' * Δ

# ==========================================
# Report
# ==========================================

println("=== SYNTHERIS-0.2 HIDDEN GRADIENTS 014 ===")

println("Vocabulary size: ", V)
println("Context length: ", C)
println("Embedding dimension: ", D)
println("Hidden neurons: ", F)
println("Batch size: ", B)

println("\nInput features: ", size(H))
println("Hidden gradients: ", size(Δ))
println("Weight gradients: ", size(grads.weight_grads))
println("Bias gradients: ", size(grads.bias_grads))
println("Context gradients: ", size(grads.context_grads))

@printf("\nPre-update loss: %.8f\n", loss)

@printf(
"Hidden weight gradient norm: %.8f\n",
norm(grads.weight_grads)
)

@printf(
"Hidden bias gradient norm: %.8f\n",
norm(grads.bias_grads)
)

@printf(
"Context gradient norm: %.8f\n",
norm(grads.context_grads)
)

println("\n=== NUMERICAL PARITY ===")

@printf(
"Maximum weight-gradient error: %.10g\n",
maximum(abs.(grads.weight_grads .- expected_W1))
)

@printf(
"Maximum bias-gradient error: %.10g\n",
maximum(abs.(grads.bias_grads .- expected_b1))
)

@printf(
"Maximum context-gradient error: %.10g\n",
maximum(abs.(grads.context_grads .- expected_H))
)

# ==========================================
# Assertions
# ==========================================

@testset "Real-corpus hidden gradients · 014" begin
    @test size(grads.weight_grads) == size(W1)
    @test size(grads.bias_grads) == size(b1)
    @test size(grads.context_grads) == size(H)

    @test isapprox(
        grads.weight_grads, expected_W1;
            atol=1e-6, rtol=1e-6
    )

    @test isapprox(
        grads.bias_grads, expected_b1;
            atol=1e-6, rtol=1e-6
    )

    @test isapprox(
        grads.context_grads, expected_H;
            atol=1e-6, rtol=1e-6
    )

    @test all(isfinite, grads.weight_grads)
    @test all(isfinite, grads.bias_grads)
    @test all(isfinite, grads.context_grads)

    @test isfinite(loss)
end

println("\nHidden parameter gradients verified! 🦇💜")
