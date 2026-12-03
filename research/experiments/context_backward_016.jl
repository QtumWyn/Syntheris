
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
# Complete backward pass
# ==========================================

result = SyntherisML.context_backward(
    E, W1, b1, W2, b2, X, y
)

println("=== SYNTHERIS-0.2 BACKWARD PASS 016 ===")

parameter_count =
length(E) +
length(W1) +
length(b1) +
length(W2) +
length(b2)

println("Trainable parameters: ", parameter_count)

@printf("Pre-update loss: %.8f\n", result.loss)

println("\n=== GRADIENT REPORT ===")

groups32 = (
("Embeddings", E, result.embedding_grads),
("Hidden weights", W1, result.hidden_weight_grads),
("Hidden biases", b1, result.hidden_bias_grads),
("Output weights", W2, result.output_weight_grads),
("Output biases", b2, result.output_bias_grads)
)

for (name, parameter, gradient) in groups32
    @printf(
    "%-16s | %6d parameters | Norm: %.8f\n",
    name,
    length(parameter),
    norm(gradient)
    )
end

# ==========================================
# Real-corpus integration verification
# ==========================================

@testset "Real-corpus backward pass · 016" begin

    @test parameter_count == 43361

    @test isapprox(
        result.loss, 4.17317474;
            atol=1e-6, rtol=1e-6
    )

    @test isapprox(
        norm(result.embedding_grads), 0.25234926;
            atol=1e-6, rtol=1e-6
    )

    @test isapprox(
        norm(result.hidden_weight_grads), 0.23904721;
            atol=1e-6, rtol=1e-6
    )

    @test isapprox(
        norm(result.hidden_bias_grads), 0.29644543;
            atol=1e-6, rtol=1e-6
    )

    for (_, parameter, gradient) in groups32
        @test size(parameter) == size(gradient)
        @test eltype(parameter) == eltype(gradient)
        @test all(isfinite, gradient)
        @test norm(gradient) > 0
    end

    @test abs(sum(result.output_bias_grads)) <= 1e-6
end

# ==========================================
# Float64 numerical verification
# ==========================================

E64 = Float64.(E)
W164 = Float64.(W1)
b164 = Float64.(b1)
W264 = Float64.(W2)
b264 = Float64.(b2)

analytic = SyntherisML.context_backward(
    E64, W164, b164, W264, b264, X, y
)

# Forward-only loss evaluation.
# Does not use context_backward.

function evaluate_loss(E, W1, b1, W2, b2, X, y)
    H = SyntherisML.gather_context_embeddings(E, X)

    Q = SyntherisML.context_hidden_activations(
        H, W1, b1
    )

    Z = SyntherisML.context_output_logits(
        Q, W2, b2
    )

    return SyntherisML.batch_cross_entropy_loss(Z, y)
end

loss_fn = () -> evaluate_loss(
    E64, W164, b164, W264, b264, X, y
)

# ==========================================
# Central finite difference
# ==========================================

function numerical_gradient!(
parameter::AbstractArray{T},
index::Integer,
loss_fn;
h::T=T(1e-5)
) where {T<:AbstractFloat}

    original = parameter[index]

    try
        parameter[index] = original + h
        positive_loss = loss_fn()

        parameter[index] = original - h
        negative_loss = loss_fn()

        return (positive_loss - negative_loss) / (2h)
    finally
        parameter[index] = original
    end
end

# ==========================================
# Parameter groups
# ==========================================

groups64 = (
("Embeddings", E64, analytic.embedding_grads),
("Hidden weights", W164, analytic.hidden_weight_grads),
("Hidden biases", b164, analytic.hidden_bias_grads),
("Output weights", W264, analytic.output_weight_grads),
("Output biases", b264, analytic.output_bias_grads)
)

const SAMPLES_PER_GROUP = 32

check_rng = MersenneTwister(2026)

println("\n=== NUMERICAL GRADIENT VERIFICATION ===")

@testset "Central finite differences · 26.10" begin

    for (name, parameter, gradient) in groups64

        original = copy(parameter)

        # Randomly sample distinct parameters.
        sample_count = min(
            SAMPLES_PER_GROUP,
            length(parameter)
        )

        indices = randperm(
            check_rng, length(parameter)
        )[1:sample_count]

        # Also verify the largest-magnitude gradient.
        push!(
            indices,
            argmax(abs.(vec(gradient)))
        )

        unique!(indices)

        absolute_errors = Float64[]
        relative_errors = Float64[]

        @testset "$name" begin

            for index in indices

                numerical = numerical_gradient!(
                    parameter,
                    index,
                    loss_fn
                )

                analytical = gradient[index]

                absolute_error = abs(
                    numerical - analytical
                )

                relative_error = absolute_error /
                max(
                    abs(numerical) + abs(analytical),
                    1e-12
                )

                push!(
                    absolute_errors,
                    absolute_error
                )

                push!(
                    relative_errors,
                    relative_error
                )

                @test isapprox(
                    numerical,
                    analytical;
                        atol=1e-8,
                        rtol=1e-5
                )
            end

            @test parameter == original

        end

        @printf(
        "%-16s | %2d samples | Max abs: %.4e | Max rel: %.4e\n",
        name,
        length(indices),
        maximum(absolute_errors),
        maximum(relative_errors)
        )
    end

    # Ensure all perturbations were restored.
    @test loss_fn() == analytic.loss
end

println(
    "\nComplete backward pass verified! 🦇💜"
)
