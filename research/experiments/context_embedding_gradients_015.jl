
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

context_grads = grads.context_grads

embedding_grads =
SyntherisML.context_embedding_gradients(
    context_grads, X, V
)

# ==========================================
# Independent matrix-based reference
# ==========================================

# Construct a token-selection matrix.
# Each column represents one token occurrence.

selection = zeros(Float32, V, C * B)

for j in 1:(C * B)
    selection[Int(X[j]) + 1, j] = 1.0f0
end

# Recover individual embedding gradients.
#
# (C * D, B) -> (D, C * B)

occurrence_grads = reshape(
    context_grads, D, C * B
)

# Independent scatter-add reference:
#
# (V, C * B) * (C * B, D) -> (V, D)

expected_E = selection * occurrence_grads'

# ==========================================
# Token occurrence analysis
# ==========================================

token_counts = zeros(Int, V)

for token_id in X
    token_counts[Int(token_id) + 1] += 1
end

active_rows = findall(>(0), token_counts)
inactive_rows = findall(iszero, token_counts)
repeated_rows = findall(>(1), token_counts)

# ==========================================
# Gradient conservation
# ==========================================

source_totals = vec(sum(
    occurrence_grads; dims=2
))

destination_totals = vec(sum(
    embedding_grads; dims=1
))

parity_error = maximum(
    abs.(embedding_grads .- expected_E)
)

conservation_error = maximum(
    abs.(source_totals .- destination_totals)
)

# ==========================================
# Report
# ==========================================

println(
    "=== SYNTHERIS-0.2 EMBEDDING GRADIENTS 015 ==="
)

println("Vocabulary size: ", V)
println("Context length: ", C)
println("Embedding dimension: ", D)
println("Hidden neurons: ", F)
println("Batch size: ", B)

println("\nEmbedding parameters: ", size(E))
println("Context gradients: ", size(context_grads))
println("Occurrence gradients: ", size(occurrence_grads))
println("Embedding gradients: ", size(embedding_grads))

@printf("\nPre-update loss: %.8f\n", loss)

@printf(
"Context gradient norm: %.8f\n",
norm(context_grads)
)

@printf(
"Embedding gradient norm: %.8f\n",
norm(embedding_grads)
)

# ==========================================
# Vocabulary coverage report
# ==========================================

println("\n=== VOCABULARY COVERAGE ===")

println("Total token occurrences: ", length(X))
println("Unique tokens in batch: ", length(active_rows))
println("Absent tokens: ", length(inactive_rows))
println("Repeated token types: ", length(repeated_rows))
println("Maximum token frequency: ", maximum(token_counts))

@printf(
"Vocabulary coverage: %.2f%%\n",
100 * length(active_rows) / V
)

println("\nRepeated token gradients:")

for row in repeated_rows
    @printf(
    "Token ID: %3d | Occurrences: %2d | Gradient norm: %.8f\n",
    row - 1,
    token_counts[row],
    norm(@view embedding_grads[row, :])
    )
end

# ==========================================
# Numerical parity report
# ==========================================

println("\n=== NUMERICAL PARITY ===")

@printf(
"Maximum embedding-gradient error: %.10g\n",
parity_error
)

@printf(
"Maximum gradient conservation error: %.10g\n",
conservation_error
)

# ==========================================
# Assertions
# ==========================================

@testset "Real-corpus embedding gradients · 015" begin

    @testset "Shape and type" begin
        @test size(embedding_grads) == size(E)
        @test size(embedding_grads) == (V, D)
        @test eltype(embedding_grads) == Float32
        @test size(occurrence_grads) == (D, C * B)
    end

    @testset "Numerical parity" begin
        @test isapprox(
            embedding_grads, expected_E;
                atol=1e-6, rtol=1e-6
        )

        @test parity_error <= 1e-6
    end

    @testset "Gradient conservation" begin
        @test isapprox(
            source_totals, destination_totals;
                atol=1e-6, rtol=1e-6
        )

        @test conservation_error <= 1e-6
    end

    @testset "Vocabulary coverage" begin
        @test sum(token_counts) == C * B

        @test length(active_rows) ==
        length(unique(X))

        @test length(active_rows) +
        length(inactive_rows) == V

        @test !isempty(repeated_rows)

        @test all(
            iszero,
            embedding_grads[inactive_rows, :]
        )
    end

    @testset "Repeated token accumulation" begin
        for row in repeated_rows

            occurrence_indices = findall(
                t -> t == row - 1,
                vec(X)
            )

            expected_row = vec(sum(
                occurrence_grads[:, occurrence_indices];
                    dims=2
            ))

            @test isapprox(
                embedding_grads[row, :],
                expected_row;
                    atol=1e-6, rtol=1e-6
            )
        end
    end

    @testset "Numerical stability" begin
        @test all(isfinite, context_grads)
        @test all(isfinite, embedding_grads)
        @test isfinite(loss)
        @test norm(embedding_grads) > 0
    end
end

println("\nEmbedding parameter gradients verified! 🦇💜")
