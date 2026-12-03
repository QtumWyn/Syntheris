
using SyntherisML
using Random
using Printf
using Test

const CONTEXT_LENGTH = 8
const EMBEDDING_DIM = 32
const HIDDEN_UNITS = 128
const BATCH_SIZE = 4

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
B = size(X, 2)

E = 0.05f0 .* randn(rng, Float32, V, D)
W1 = 0.05f0 .* randn(rng, Float32, F, C * D)
b1 = zeros(Float32, F)
W2 = 0.05f0 .* randn(rng, Float32, V, F)
b2 = zeros(Float32, V)

# Forward propagation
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

# Backpropagation
G = SyntherisML.batch_logit_gradients(Z, y)

dA = SyntherisML.context_hidden_gradients(
    Q, W2, G
)

# Independent algebraic reference
expected = (
W2' * G ./ Float32(B)
) .* (1f0 .- Q .^ 2)

println("=== SYNTHERIS-0.2 BACKPROP EXPERIMENT 013 ===")

println("Vocabulary size: ", V)
println("Hidden neurons: ", F)
println("Batch size: ", B)

println("\nLogit gradients: ", size(G))
println("Hidden gradients: ", size(dA))

@printf("Initial loss: %.8f\n", loss)
@printf("Maximum |dA|: %.8f\n", maximum(abs.(dA)))
@printf(
"Maximum reference error: %.10g\n",
maximum(abs.(dA .- expected))
)

@testset "Real-corpus hidden backpropagation" begin
    @test size(dA) == (F, B)
    @test eltype(dA) == Float32
    @test isapprox(dA, expected; atol=1e-6)
    @test all(isfinite, dA)
    @test isfinite(loss)
end

println("\nHidden backpropagation verified! 🦇💜")
