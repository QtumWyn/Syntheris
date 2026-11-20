
using SyntherisML
using Random
using Dates

# Experiment configuration
seed = 42
embedding_dim = 16
epochs = 5
learning_rate = 0.01f0
generation_length = 200

corpus_path = joinpath(@__DIR__, "first_bigram.jl")

include(corpus_path)

# Tokenization and training data
vocabulary = SyntherisML.build_vocabulary(corpus)
input_tokens, target_tokens =
SyntherisML.build_training_pairs(corpus, vocabulary)

isempty(input_tokens) && error("Corpus must contain at least two characters.")

vocab_size = length(vocabulary)
start_char = haskey(vocabulary, 'W') ? 'W' : first(corpus)

# Initialize reproducibly
Random.seed!(seed)

embeddings = SyntherisML.initialize_embeddings(
    vocab_size, embedding_dim
)

weights, bias = SyntherisML.initialize_output_layer(
    embedding_dim, vocab_size
)

# Fixed-parameter corpus evaluation
function corpus_loss(embeddings, weights, bias, inputs, targets)
    total = sum(
        Float64(SyntherisML.cross_entropy_loss(
            SyntherisML.forward_logits(
                embeddings, weights, bias, input_id
            ),
            target_id
        ))
        for (input_id, target_id) in zip(inputs, targets)
    )
    return total / length(inputs)
end

initial_loss = corpus_loss(
    embeddings, weights, bias, input_tokens, target_tokens
)

println("Training Syntheris-0.1...")
println("Vocabulary: $vocab_size characters")
println("Training pairs: $(length(input_tokens))")
println("Initial corpus loss: $initial_loss")

# Train neural model
embeddings, weights, bias, loss_history =
SyntherisML.train_epochs(
    embeddings,
    weights,
    bias,
    input_tokens,
    target_tokens,
    epochs,
    learning_rate
)

final_loss = corpus_loss(
    embeddings, weights, bias, input_tokens, target_tokens
)

for (epoch, loss) in enumerate(loss_history)
    println("Epoch $epoch | Online loss: $loss")
end

println("Final corpus loss: $final_loss")

# Generate text
sampling_rng = MersenneTwister(seed + 1)

generated_tokens = SyntherisML.generate_neural_tokens(
    embeddings,
    weights,
    bias,
    vocabulary[start_char],
    generation_length,
    sampling_rng
)

generated_text = SyntherisML.decode(
    generated_tokens, vocabulary
)

println("\n=== SYNTHERIS-0.1 FIRST GENERATION ===\n")
println(generated_text)
println("\n=======================================\n")

# Preserve the historical first generation
original_generation = """Whinje
torm el-f thest nifof stheve.
ond
thes f tifitheve Eve a trest g be l paroe. o gaieconde sel. conaram?
ct, okeve obed iese pr att f gexples ts ing ccucow an mofont geracthed
gers owirion, er tho"""

# Create the historical experiment record
history_dir = joinpath(@__DIR__, "history")
mkpath(history_dir)

report_path = joinpath(
    history_dir,
    "syntheris-0.1-first-neural-generation.md"
)

open(report_path, "w") do io
    println(io, "# Syntheris-0.1: First Neural Generation\n")
    println(io, "- Date: $(Dates.now())")
    println(io, "- Julia version: $(VERSION)")
    println(io, "- Architecture: Neural character-level bigram")
    println(io, "- Corpus: `$(corpus_path)`")
    println(io, "- Vocabulary size: $vocab_size")
    println(io, "- Embedding dimension: $embedding_dim")
    println(io, "- Parameter count: $(length(embeddings) + length(weights) + length(bias))")
    println(io, "- Training examples: $(length(input_tokens))")
    println(io, "- Epochs: $epochs")
    println(io, "- Learning rate: $learning_rate")
    println(io, "- Optimizer: Online SGD")
    println(io, "- Initialization seed: $seed")
    println(io, "- Sampling seed: $(seed + 1)")
    println(io, "- Start character: `$(repr(start_char))`")
    println(io, "- New tokens: $generation_length\n")

    println(io, "## Training Results\n")
    println(io, "- Initial corpus loss: $initial_loss")
    println(io, "- Final corpus loss: $final_loss")
    println(io, "- Evaluation set: Training corpus (no held-out validation)\n")

    println(io, "| Epoch | Mean online training loss |")
    println(io, "|---|---:|")
    for (epoch, loss) in enumerate(loss_history)
        println(io, "| $epoch | $loss |")
    end

    println(io, "\n## First Neural Generation\n")
    println(io, "````text")
    println(io, generated_text)
    println(io, "````")

    println(io, "\n## Original Statistical Bigram Generation\n")
    println(io, "````text")
    println(io, original_generation)
    println(io, "````")

    println(io, "\n## Comparison Notes\n")
    println(io, "- Both models use one-character context.")
    println(io, "- Neural model learns embeddings, weights, and biases with SGD.")
    println(io, "- Epoch losses are online pre-update averages; corpus losses use fixed parameters.")
    println(io, "- Compare spelling patterns, word-like fragments, and next-character prediction loss.")
    println(io, "- Validation loss and matched-seed sampling comparisons remain future work.")
end

println("Historical report saved to:")
println(report_path)
