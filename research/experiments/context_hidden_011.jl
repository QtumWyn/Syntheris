
using SyntherisML
using Random
using Statistics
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

contexts, targets = SyntherisML.build_context_windows(
    tokens, CONTEXT_LENGTH
)

X = contexts[:, 1:BATCH_SIZE]

rng = MersenneTwister(42)

V = length(vocab)
D = EMBEDDING_DIM
F = HIDDEN_UNITS
B = size(X, 2)

E = 0.05f0 .* randn(rng, Float32, V, D)
W1 = 0.05f0 .* randn(
    rng, Float32, F, CONTEXT_LENGTH * D
)

b1 = zeros(Float32, F)

# Context embeddings
H = SyntherisML.gather_context_embeddings(E, X)

# Your hidden-layer implementation
Q = SyntherisML.context_hidden_activations(
    H, W1, b1
)

expected = tanh.(W1 * H .+ reshape(b1, :, 1))

println("=== SYNTHERIS-0.2 HIDDEN LAYER 011 ===")
println("Vocabulary size: ", V)
println("Context length: ", CONTEXT_LENGTH)
println("Embedding dimension: ", D)
println("Hidden neurons: ", F)
println("Batch size: ", B)

println("\nContext matrix: ", size(X))
println("Embedding features: ", size(H))
println("Hidden activations: ", size(Q))

@printf("Minimum activation: %.6f\n", minimum(Q))
@printf("Maximum activation: %.6f\n", maximum(Q))
@printf("Mean activation: %.6f\n", mean(Q))

println("\nFirst eight activations, example 1:")
display(Q[1:8, 1])

@testset "Real-corpus hidden-layer parity" begin
    @test size(H) == (CONTEXT_LENGTH * D, B)
    @test size(Q) == (F, B)
    @test isapprox(Q, expected; atol=1e-5, rtol=1e-5)
    @test all(isfinite, Q)
    @test all(abs.(Q) .<= 1f0)
end

println("\nHidden-layer experiment passed! 🦇💜")
