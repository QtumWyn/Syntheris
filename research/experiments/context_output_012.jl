
using SyntherisML
using Random
using Statistics
using Printf
using Test

const CONTEXT_LENGTH = 8
const EMBEDDING_DIM = 32
const HIDDEN_UNITS = 128
const BATCH_SIZE = 4

path = normpath(joinpath(
    @__DIR__, "..", "..",
    "datasets", "raw", "physics",
    "galactic_evolution.txt"
))

text = read(path, String)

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
F = HIDDEN_UNITS
C = CONTEXT_LENGTH
B = size(X, 2)

# Model parameters
E = 0.05f0 .* randn(rng, Float32, V, D)

W1 = 0.05f0 .* randn(
    rng, Float32, F, C * D
)

b1 = zeros(Float32, F)

W2 = 0.05f0 .* randn(
    rng, Float32, V, F
)

b2 = zeros(Float32, V)

# Complete MLP forward pass
H = SyntherisML.gather_context_embeddings(E, X)

Q = SyntherisML.context_hidden_activations(
    H, W1, b1
)

Z = SyntherisML.context_output_logits(
    Q, W2, b2
)

# Stable softmax for inspecting probabilities
shifted = Z .- maximum(Z; dims=1)
exps = exp.(shifted)
P = exps ./ sum(exps; dims=1)

loss = SyntherisML.batch_cross_entropy_loss(Z, y)

parameter_count =
length(E) + length(W1) + length(b1) +
length(W2) + length(b2)

println("=== SYNTHERIS-0.2 FORWARD EXPERIMENT 012 ===")

println("Vocabulary: ", V)
println("Context length: ", C)
println("Embedding dimension: ", D)
println("Hidden neurons: ", F)
println("Trainable parameters: ", parameter_count)

println("\nContext matrix: ", size(X))
println("Embedding features: ", size(H))
println("Hidden activations: ", size(Q))
println("Vocabulary logits: ", size(Z))

@printf("Initial batch loss: %.8f\n", loss)

reverse_vocab = Dict(
    id => ch for (ch, id) in vocab
)

predicted_id = argmax(P[:, 1]) - 1
target_id = y[1]

println("\nFirst example:")
println("Context: ", repr(join(
    reverse_vocab[id] for id in X[:, 1]
)))
println("Target: ", repr(reverse_vocab[target_id]))
println("Prediction: ", repr(reverse_vocab[predicted_id]))

@testset "Real-corpus MLP forward pass" begin
    @test size(H) == (C * D, B)
    @test size(Q) == (F, B)
    @test size(Z) == (V, B)

    @test all(isfinite, Z)
    @test isfinite(loss)
    @test all(abs.(sum(P; dims=1) .- 1f0) .< 1e-5)
end

println("\nSyntheris-0.2 forward pass verified! 🦇💜")
