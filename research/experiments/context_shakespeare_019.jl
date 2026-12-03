
using SyntherisML
using Random
using Printf
using LinearAlgebra
using Serialization
using Test

const CONTEXT_LENGTH = 8
const EMBEDDING_DIM = 32
const HIDDEN_UNITS = 128
const BATCH_SIZE = 256
const EVAL_BATCH_SIZE = 2048
const MAX_EPOCHS = 30
const LEARNING_RATE = 0.1f0
const TRAIN_RATIO = 0.8
const PATIENCE = 5
const GENERATION_LENGTH = 500

function evaluate_model(
params,
X,
y;
batch_size=EVAL_BATCH_SIZE
)
    E, W1, b1, W2, b2 = params

    N = length(y)
    total_loss = 0.0
    correct = 0

    for start in 1:batch_size:N

        stop = min(start + batch_size - 1, N)

        batch_X = @view X[:, start:stop]
        batch_y = @view y[start:stop]

        H = SyntherisML.gather_context_embeddings(
            E, batch_X
        )

        Q = SyntherisML.context_hidden_activations(
            H, W1, b1
        )

        Z = SyntherisML.context_output_logits(
            Q, W2, b2
        )

        batch_loss =
        SyntherisML.batch_cross_entropy_loss(
            Z, batch_y
        )

        total_loss += Float64(batch_loss) *
        length(batch_y)

        for column in axes(Z, 2)

            prediction = argmax(
                @view Z[:, column]
            ) - 1

            correct += prediction == batch_y[column]
        end
    end

    loss = total_loss / N

    return (;
    loss,
    perplexity=exp(loss),
    accuracy=correct / N
    )
end

function print_metrics(name, metrics)

    @printf(
    "%-12s | Loss: %.6f | PPL: %.4f | Accuracy: %.2f%%\n",
    name,
    metrics.loss,
    metrics.perplexity,
    100 * metrics.accuracy
    )
end

function main()

    # ======================================
    # Dataset
    # ======================================

    root = normpath(joinpath(
        @__DIR__, "..", ".."
    ))

    dataset_path = joinpath(
        root,
        "datasets", "raw", "general",
        "tiny_shakespeare.txt"
    )

    metadata = SyntherisML.inspect_dataset(
        dataset_path
    )

    text = read(dataset_path, String)

    vocab = SyntherisML.build_vocabulary(text)

    tokens = Int32.(
        SyntherisML.encode(text, vocab)
    )

    split_index = floor(
        Int, length(tokens) * TRAIN_RATIO
    )

    train_tokens = tokens[1:split_index]

    validation_tokens =
    tokens[(split_index + 1):end]

    train_X, train_y =
    SyntherisML.build_context_windows(
        train_tokens,
        CONTEXT_LENGTH
    )

    val_X, val_y =
    SyntherisML.build_context_windows(
        validation_tokens,
        CONTEXT_LENGTH
    )

    # ======================================
    # Model initialization
    # ======================================

    rng = MersenneTwister(42)
    training_rng = MersenneTwister(2026)

    V = length(vocab)
    D = EMBEDDING_DIM
    C = CONTEXT_LENGTH
    F = HIDDEN_UNITS

    E = 0.05f0 .* randn(
        rng, Float32, V, D
    )

    W1 = 0.05f0 .* randn(
        rng, Float32, F, C * D
    )

    b1 = zeros(Float32, F)

    W2 = 0.05f0 .* randn(
        rng, Float32, V, F
    )

    b2 = zeros(Float32, V)

    params = (E, W1, b1, W2, b2)

    parameter_count = sum(length, params)

    println(
        "=== SYNTHERIS-0.2 SHAKESPEARE 019 ==="
    )

    println("Dataset bytes: ", metadata.bytes)
    println("Dataset SHA-256: ", metadata.sha256)
    println("Vocabulary size: ", V)
    println("Trainable parameters: ", parameter_count)
    println("Corpus tokens: ", length(tokens))
    println("Training examples: ", length(train_y))
    println("Validation examples: ", length(val_y))
    println("Context length: ", C)
    println("Embedding dimension: ", D)
    println("Hidden neurons: ", F)
    println("Batch size: ", BATCH_SIZE)
    println("Maximum epochs: ", MAX_EPOCHS)
    println("Learning rate: ", LEARNING_RATE)
    println("Early stopping patience: ", PATIENCE)

    updates_per_epoch = cld(
        length(train_y), BATCH_SIZE
    )

    println(
        "Updates per epoch: ",
        updates_per_epoch
    )

    @printf(
    "Raw parameter storage: %.3f KiB\n",
    parameter_count * sizeof(Float32) / 1024
    )

    # ======================================
    # Baseline
    # ======================================

    initial_train = evaluate_model(
        params, train_X, train_y
    )

    initial_val = evaluate_model(
        params, val_X, val_y
    )

    println("\n=== BASELINE ===")

    print_metrics("Training", initial_train)
    print_metrics("Validation", initial_val)

    # ======================================
    # Best-model tracking
    # ======================================

    best_params = deepcopy(params)
    best_val_loss = initial_val.loss
    best_epoch = 0
    stale_epochs = 0
    completed_epochs = 0

    training_history = Float64[]
    validation_history = Float64[]
    epoch_history = Float64[]

    training_seconds = 0.0
    evaluation_seconds = 0.0

    # ======================================
    # Compilation warmup
    # ======================================

    warmup = deepcopy(params)

    SyntherisML.context_train!(
        warmup...,
        train_X[:, 1:BATCH_SIZE],
        train_y[1:BATCH_SIZE];
        epochs=1,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        shuffle=false
    )

    # ======================================
    # Training
    # ======================================

    println("\n=== TRAINING ===")

    for epoch in 1:MAX_EPOCHS

        training_seconds += @elapsed begin

            history = SyntherisML.context_train!(
                params...,
                train_X,
                train_y;
                    epochs=1,
                    batch_size=BATCH_SIZE,
                    learning_rate=LEARNING_RATE,
                    shuffle=true,
                    rng=training_rng
            )

            push!(epoch_history, only(history))
        end

        evaluation_seconds += @elapsed begin

            train_metrics = evaluate_model(
                params, train_X, train_y
            )

            val_metrics = evaluate_model(
                params, val_X, val_y
            )
        end

        push!(
            training_history,
            train_metrics.loss
        )

        push!(
            validation_history,
            val_metrics.loss
        )

        completed_epochs = epoch

        improved = val_metrics.loss < best_val_loss

        if improved

            best_val_loss = val_metrics.loss
            best_epoch = epoch
            stale_epochs = 0

            for (destination, source) in zip(
                best_params, params
            )
                copyto!(destination, source)
            end

        else

            stale_epochs += 1

        end

        @printf(
        "Epoch %2d | Train: %.6f | Val: %.6f | Val PPL: %.3f | Val Acc: %.2f%% %s\n",
        epoch,
        train_metrics.loss,
        val_metrics.loss,
        val_metrics.perplexity,
        100 * val_metrics.accuracy,
        improved ? "*" : ""
        )

        if stale_epochs >= PATIENCE

            println(
                "\nEarly stopping at epoch ",
                epoch
            )

            break
        end
    end

    # ======================================
    # Restore best model
    # ======================================

    for (destination, source) in zip(
        params, best_params
    )
        copyto!(destination, source)
    end

    final_train = evaluate_model(
        params, train_X, train_y
    )

    final_val = evaluate_model(
        params, val_X, val_y
    )

    println("\n=== BEST MODEL ===")

    println("Completed epochs: ", completed_epochs)
    println("Best validation epoch: ", best_epoch)

    print_metrics("Training", final_train)
    print_metrics("Validation", final_val)

    @printf(
    "Generalization gap: %.6f\n",
    final_val.loss - final_train.loss
    )

    # ======================================
    # Performance
    # ======================================

    total_updates =
    completed_epochs * updates_per_epoch

    total_examples =
    completed_epochs * length(train_y)

    println("\n=== PERFORMANCE ===")

    println("Parameter updates: ", total_updates)
    println("Examples processed: ", total_examples)

    @printf(
    "Training time: %.4f seconds\n",
    training_seconds
    )

    @printf(
    "Evaluation time: %.4f seconds\n",
    evaluation_seconds
    )

    @printf(
    "Training-only examples/sec: %.2f\n",
    total_examples / training_seconds
    )

    @printf(
    "Training-only updates/sec: %.2f\n",
    total_updates / training_seconds
    )

    @printf(
    "End-to-end examples/sec: %.2f\n",
    total_examples /
    (training_seconds + evaluation_seconds)
    )

    # ======================================
    # Autoregressive generation
    # ======================================

    prompts = (
    "First Citizen:\n",
    "The king ",
    "My lord, ",
    "To be, or not to be"
    )

    temperatures = (
    0.2f0,
    0.5f0,
    0.8f0,
    1.0f0,
    1.5f0
    )

    println("\n=== TEMPERATURE COMPARISON ===")

    prompt = prompts[1]

    prompt_tokens = Int32.(
        SyntherisML.encode(prompt, vocab)
    )

    for temperature in temperatures

        generated = SyntherisML.context_generate(
            params...,
            prompt_tokens;
                new_tokens=GENERATION_LENGTH,
                temperature=temperature,
                rng=MersenneTwister(42)
        )

        generated_text = SyntherisML.decode(
            generated, vocab
        )

        println("\n--- Temperature: ", temperature)
        println(generated_text)
        println()
    end

    println("\n=== PROMPT COMPARISON ===")

    for prompt in prompts

        if !all(c -> haskey(vocab, c), prompt)
            println("Skipping unsupported prompt: ", prompt)
            continue
        end

        prompt_tokens = Int32.(
            SyntherisML.encode(prompt, vocab)
        )

        generated = SyntherisML.context_generate(
            params...,
            prompt_tokens;
                new_tokens=GENERATION_LENGTH,
                temperature=0.8f0,
                rng=MersenneTwister(2026)
        )

        println("\n--- Prompt: ", repr(prompt))

        println(
            SyntherisML.decode(generated, vocab)
        )
    end

    # ======================================
    # Save best model checkpoint
    # ======================================

    checkpoint_dir = joinpath(
        root,
        "artifacts",
        "models"
    )

    mkpath(checkpoint_dir)

    checkpoint_path = joinpath(
        checkpoint_dir,
        "syntheris_0_2_shakespeare.jls"
    )

    checkpoint = (;
    schema_version=1,
    model_version="0.2",
    architecture="context_mlp",
    vocabulary=copy(vocab),

    embeddings=copy(E),
    hidden_weights=copy(W1),
    hidden_bias=copy(b1),
    output_weights=copy(W2),
    output_bias=copy(b2),

    context_length=C,
    embedding_dim=D,
    hidden_units=F,

    dataset_id="general/tiny_shakespeare.txt",
    dataset_sha256=metadata.sha256,

    best_epoch,
    completed_epochs,

    batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    train_ratio=TRAIN_RATIO,

    training_loss=final_train.loss,
    validation_loss=final_val.loss,

    training_history,
    validation_history,
    epoch_history
    )

    serialize(checkpoint_path, checkpoint)

    restored = deserialize(checkpoint_path)

    restored_params = (
    restored.embeddings,
    restored.hidden_weights,
    restored.hidden_bias,
    restored.output_weights,
    restored.output_bias
    )

    println("\n=== CHECKPOINT ===")

    println("Saved: ", checkpoint_path)

    @printf(
    "Checkpoint size: %.3f KiB\n",
    filesize(checkpoint_path) / 1024
    )

    # ======================================
    # Regression assertions
    # ======================================

    @testset "Shakespeare training · 019" begin

        @test parameter_count ==
        V * D + F * C * D + F + V * F + V

        @test completed_epochs > 0
        @test completed_epochs <= MAX_EPOCHS

        @test 0 <= best_epoch <= completed_epochs

        @test length(training_history) ==
        completed_epochs

        @test length(validation_history) ==
        completed_epochs

        @test all(isfinite, training_history)
        @test all(isfinite, validation_history)

        @test final_train.loss < initial_train.loss
        @test final_val.loss < initial_val.loss

        @test final_val.loss ≈ best_val_loss

        @test final_val.loss ≈ min(
            initial_val.loss,
            minimum(validation_history)
        )

        @test all(
            p -> all(isfinite, p),
            params
        )

        @test isfile(checkpoint_path)

        @test restored.vocabulary == vocab

        @test restored.dataset_sha256 ==
        metadata.sha256

        @test restored.model_version == "0.2"
        @test restored.context_length == C

        for i in eachindex(params)
            @test restored_params[i] == params[i]
        end

        prompt_tokens = Int32.(
            SyntherisML.encode(
                "First Citizen:\n", vocab
            )
        )

        original_generation =
        SyntherisML.context_generate(
            params...,
            prompt_tokens;
            new_tokens=100,
            rng=MersenneTwister(42)
        )

        restored_generation =
        SyntherisML.context_generate(
            restored_params...,
            prompt_tokens;
            new_tokens=100,
            rng=MersenneTwister(42)
        )

        @test original_generation ==
        restored_generation

    end

    println(
        "\nSyntheris speaks Shakespeare! 🦇💜"
    )

end

main()
