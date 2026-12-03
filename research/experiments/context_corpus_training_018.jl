
using SyntherisML
using Random
using Printf
using LinearAlgebra
using Test

const CONTEXT_LENGTH = 8
const EMBEDDING_DIM = 32
const HIDDEN_UNITS = 128
const BATCH_SIZE = 32
const EPOCHS = 100
const LEARNING_RATE = 0.1f0
const TRAIN_RATIO = 0.8
const REPORT_INTERVAL = 10

# ==========================================
# Load corpus
# ==========================================

dataset_path = normpath(joinpath(
    @__DIR__, "..", "..",
    "datasets", "raw", "physics",
    "galactic_evolution.txt"
))

text = read(dataset_path, String)

vocab = SyntherisML.build_vocabulary(text)
tokens = Int32.(SyntherisML.encode(text, vocab))

# ==========================================
# Contiguous corpus split
# ==========================================

split_index = floor(
    Int, length(tokens) * TRAIN_RATIO
)

train_tokens = tokens[1:split_index]
validation_tokens = tokens[(split_index + 1):end]

train_X, train_y =
SyntherisML.build_context_windows(
    train_tokens,
    CONTEXT_LENGTH
)

validation_X, validation_y =
SyntherisML.build_context_windows(
    validation_tokens,
    CONTEXT_LENGTH
)

# ==========================================
# Initialize model
# ==========================================

rng = MersenneTwister(42)
training_rng = MersenneTwister(2026)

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

parameter_count = sum(length, params)

# ==========================================
# Forward-only evaluation
# ==========================================

function evaluate_model(params, X, y)
    E, W1, b1, W2, b2 = params

    H = SyntherisML.gather_context_embeddings(
        E, X
    )

    Q = SyntherisML.context_hidden_activations(
        H, W1, b1
    )

    Z = SyntherisML.context_output_logits(
        Q, W2, b2
    )

    loss = SyntherisML.batch_cross_entropy_loss(
        Z, y
    )

    correct = 0

    for b in axes(Z, 2)
        prediction = argmax(
            @view Z[:, b]
        ) - 1

        correct += prediction == y[b]
    end

    accuracy = correct / length(y)

    return (;
    loss,
    perplexity=exp(loss),
    accuracy
    )
end

# ==========================================
# Baseline evaluation
# ==========================================

initial_train = evaluate_model(
    params, train_X, train_y
)

initial_validation = evaluate_model(
    params, validation_X, validation_y
)

println("=== SYNTHERIS-0.2 CORPUS TRAINING 018 ===")

println("Vocabulary size: ", V)
println("Trainable parameters: ", parameter_count)
println("Corpus tokens: ", length(tokens))
println("Training tokens: ", length(train_tokens))
println("Validation tokens: ", length(validation_tokens))
println("Training examples: ", length(train_y))
println("Validation examples: ", length(validation_y))
println("Context length: ", C)
println("Embedding dimension: ", D)
println("Hidden neurons: ", F)
println("Batch size: ", BATCH_SIZE)
println("Epochs: ", EPOCHS)
println("Learning rate: ", LEARNING_RATE)

println(
    "Updates per epoch: ",
    cld(length(train_y), BATCH_SIZE)
)

println("\n=== BASELINE ===")

@printf(
"Training loss: %.8f\n",
initial_train.loss
)

@printf(
"Validation loss: %.8f\n",
initial_validation.loss
)

@printf(
"Training perplexity: %.6f\n",
initial_train.perplexity
)

@printf(
"Validation perplexity: %.6f\n",
initial_validation.perplexity
)

@printf(
"Training accuracy: %.2f%%\n",
100 * initial_train.accuracy
)

@printf(
"Validation accuracy: %.2f%%\n",
100 * initial_validation.accuracy
)

# ==========================================
# Training history
# ==========================================

training_history = zeros(Float32, EPOCHS)
validation_history = zeros(Float64, EPOCHS)
evaluation_history = zeros(Float64, EPOCHS)

println("\n=== CORPUS TRAINING ===")

# Warm up relevant functions using copies.
# Do not mutate the actual training parameters.

let warmup_params = deepcopy(params)
    SyntherisML.context_train!(
        warmup_params...,
        train_X[:, 1:BATCH_SIZE],
        train_y[1:BATCH_SIZE];
        epochs=1,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        shuffle=false
    )
end

# ==========================================
# Multi-epoch training
# ==========================================

elapsed = @elapsed begin

    for epoch in 1:EPOCHS

        epoch_losses = SyntherisML.context_train!(
            params...,
            train_X,
            train_y;
                epochs=1,
                batch_size=BATCH_SIZE,
                learning_rate=LEARNING_RATE,
                shuffle=true,
                rng=training_rng
        )

        training_history[epoch] = only(epoch_losses)

        train_metrics = evaluate_model(
            params, train_X, train_y
        )

        validation_metrics = evaluate_model(
            params, validation_X, validation_y
        )

        evaluation_history[epoch] =
        train_metrics.loss

        validation_history[epoch] =
        validation_metrics.loss

        if epoch == 1 || epoch % REPORT_INTERVAL == 0

            @printf(
            "Epoch %3d | Train: %.6f | Val: %.6f | Train PPL: %.3f | Val PPL: %.3f | Val Acc: %.2f%%\n",
            epoch,
            train_metrics.loss,
            validation_metrics.loss,
            train_metrics.perplexity,
            validation_metrics.perplexity,
            100 * validation_metrics.accuracy
            )

        end
    end
end

# ==========================================
# Final evaluation
# ==========================================

final_train = evaluate_model(
    params, train_X, train_y
)

final_validation = evaluate_model(
    params, validation_X, validation_y
)

best_epoch = argmin(validation_history)
best_validation_loss = validation_history[best_epoch]

total_updates =
EPOCHS * cld(length(train_y), BATCH_SIZE)

total_examples = EPOCHS * length(train_y)

println("\n=== FINAL TRAINING RESULTS ===")

@printf(
"Initial training loss: %.8f\n",
initial_train.loss
)

@printf(
"Final training loss: %.8f\n",
final_train.loss
)

@printf(
"Training loss reduction: %.4f%%\n",
100 * (
initial_train.loss - final_train.loss
) / initial_train.loss
)

@printf(
"Initial validation loss: %.8f\n",
initial_validation.loss
)

@printf(
"Final validation loss: %.8f\n",
final_validation.loss
)

@printf(
"Validation loss reduction: %.4f%%\n",
100 * (
initial_validation.loss -
final_validation.loss
) / initial_validation.loss
)

println("\n=== PERPLEXITY ===")

@printf(
"Training: %.6f -> %.6f\n",
initial_train.perplexity,
final_train.perplexity
)

@printf(
"Validation: %.6f -> %.6f\n",
initial_validation.perplexity,
final_validation.perplexity
)

println("\n=== NEXT-TOKEN ACCURACY ===")

@printf(
"Training: %.2f%% -> %.2f%%\n",
100 * initial_train.accuracy,
100 * final_train.accuracy
)

@printf(
"Validation: %.2f%% -> %.2f%%\n",
100 * initial_validation.accuracy,
100 * final_validation.accuracy
)

println("\n=== GENERALIZATION ===")

println("Best validation epoch: ", best_epoch)

@printf(
"Best validation loss: %.8f\n",
best_validation_loss
)

@printf(
"Final generalization gap: %.8f\n",
final_validation.loss - final_train.loss
)

println("\n=== PERFORMANCE ===")

println("Total parameter updates: ", total_updates)
println("Total examples processed: ", total_examples)

@printf("Elapsed time: %.4f seconds\n", elapsed)

@printf(
"Updates per second: %.2f\n",
total_updates / elapsed
)

@printf(
"Training examples per second: %.2f\n",
total_examples / elapsed
)

# ==========================================
# Verification
# ==========================================

@testset "Corpus training · 018" begin

    @test parameter_count == 43361

    @test length(train_tokens) +
    length(validation_tokens) == length(tokens)

    @test length(train_y) ==
    length(train_tokens) - C

    @test length(validation_y) ==
    length(validation_tokens) - C

    @test length(training_history) == EPOCHS

    @test all(isfinite, training_history)
    @test all(isfinite, evaluation_history)
    @test all(isfinite, validation_history)

    @test final_train.loss < initial_train.loss
    @test final_train.perplexity <
    initial_train.perplexity

    @test isfinite(final_validation.loss)
    @test isfinite(final_validation.perplexity)

    @test 0 <= final_train.accuracy <= 1
    @test 0 <= final_validation.accuracy <= 1

    for (parameter, original) in zip(
        params, originals
    )
        @test all(isfinite, parameter)
        @test parameter != original
        @test size(parameter) == size(original)
        @test eltype(parameter) == Float32
    end

end

println("\nSyntheris corpus training complete! 🦇💜")
