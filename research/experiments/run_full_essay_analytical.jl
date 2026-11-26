# Syntheris-0.1 — Full-essay analytical training and historical generation
# Run from the repository root:
#   julia --threads=1 --project=core/SyntherisML research/experiments/run_full_essay_analytical.jl
#
# This script leaves raw datasets, existing experiments, and existing reports unchanged.
# It creates ONE new history report, and fails rather than overwrite that report.

using SyntherisML
using Random
using Dates

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const DATASET_PATH = joinpath(REPO_ROOT, "datasets", "raw", "physics", "galactic_evolution.txt")
const REPORT_PATH = joinpath(
    REPO_ROOT, "research", "experiments", "history",
    "syntheris-0.1-full-essay-analytical.md"
)

# Explicit experiment configuration
const MODEL_VERSION = "Syntheris-0.1"
const INITIALIZATION_SEED = 42
const SAMPLING_SEED = 43
const EMBEDDING_DIM = 16
const EPOCHS = 5
const LEARNING_RATE = 0.01f0
const START_CHAR = 'W'
const NUM_NEW_TOKENS = 200

function fixed_corpus_loss(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    inputs::AbstractVector{<:Integer},
    targets::AbstractVector{<:Integer}
)::Float64
    isempty(inputs) && throw(ArgumentError("Cannot evaluate an empty corpus"))
    length(inputs) == length(targets) || throw(ArgumentError("Input/target lengths differ"))

    total_loss = 0.0
    for (input_id, target_id) in zip(inputs, targets)
        logits = SyntherisML.forward_logits(embeddings, weights, bias, input_id)
        total_loss += Float64(SyntherisML.cross_entropy_loss(logits, target_id))
    end
    return total_loss / length(inputs)
end

function git_commit()::String
    try
        return readchomp(`git -C $REPO_ROOT rev-parse HEAD`)
    catch
        return "unavailable"
    end
end

function run_experiment()
    isfile(DATASET_PATH) || throw(ArgumentError("Missing training corpus: $DATASET_PATH"))
    ispath(REPORT_PATH) && throw(ArgumentError("History report already exists; refusing to overwrite: $REPORT_PATH"))

    corpus = read(DATASET_PATH, String)
    vocabulary = SyntherisML.build_vocabulary(corpus)
    inputs, targets = SyntherisML.build_training_pairs(corpus, vocabulary)
    isempty(inputs) && throw(ArgumentError("The corpus must have at least two characters"))
    haskey(vocabulary, START_CHAR) || throw(ArgumentError("Start character '$START_CHAR' is missing from vocabulary"))

    info = SyntherisML.inspect_dataset(DATASET_PATH)
    dataset_id = SyntherisML.dataset_identifier(
        DATASET_PATH, joinpath(REPO_ROOT, "datasets", "raw")
    )

    Random.seed!(INITIALIZATION_SEED)
    vocab_size = length(vocabulary)
    embeddings = SyntherisML.initialize_embeddings(vocab_size, EMBEDDING_DIM)
    weights, bias = SyntherisML.initialize_output_layer(EMBEDDING_DIM, vocab_size)
    parameter_count = length(embeddings) + length(weights) + length(bias)

    # Compile the full training pathway without retaining the warmup updates.
    # analytical_train_epochs returns new arrays, leaving the inputs unchanged.
    SyntherisML.analytical_train_epochs(
        embeddings, weights, bias, inputs[1:min(2, length(inputs))],
        targets[1:min(2, length(targets))], 1, LEARNING_RATE
    )

    initial_loss = fixed_corpus_loss(embeddings, weights, bias, inputs, targets)
    GC.gc()
    start_ns = time_ns()
    new_embeddings, new_weights, new_bias, history = SyntherisML.analytical_train_epochs(
        embeddings, weights, bias, inputs, targets, EPOCHS, LEARNING_RATE
    )
    training_seconds = (time_ns() - start_ns) / 1e9
    final_loss = fixed_corpus_loss(new_embeddings, new_weights, new_bias, inputs, targets)

    generated_tokens = SyntherisML.generate_neural_tokens(
        new_embeddings, new_weights, new_bias,
        vocabulary[START_CHAR], NUM_NEW_TOKENS, MersenneTwister(SAMPLING_SEED)
    )
    generated_text = SyntherisML.decode(generated_tokens, vocabulary)

    println("\n=== SYNTHERIS-0.1: FULL ESSAY, ANALYTICAL GRADIENTS ===")
    println("Dataset: ", dataset_id)
    println("SHA-256: ", info.sha256)
    println("Corpus: ", info.characters, " characters; ", info.bytes, " bytes")
    println("Vocabulary: ", vocab_size, " characters")
    println("Training pairs: ", length(inputs))
    println("Parameters: ", parameter_count)
    println("Initial fixed corpus loss: ", initial_loss)
    for (epoch, online_loss) in enumerate(history)
        println("Epoch ", epoch, " mean online loss: ", online_loss)
    end
    println("Final fixed corpus loss: ", final_loss)
    println("Training time (warm pathway, no evaluation): ", training_seconds, " seconds")
    println("Examples/sec: ", length(inputs) * EPOCHS / training_seconds)
    println("\n=== GENERATED TEXT (UNEDITED) ===\n", generated_text)

    # Historical comparison samples are faithfully retained from previous experiments.
    original_statistical = join([
        "Whinje",
        "torm el-f thest nifof stheve.",
        "ond",
        "thes f tifitheve Eve a trest g be l paroe. o gaieconde sel. conaram?",
        "ct, okeve obed iese pr att f gexples ts ing ccucow an mofont geracthed",
        "gers owirion, er tho",
    ], "\n")

    original_neural = join([
        "WE cther thif e, terervuqhogaWhy a, ienbot)E tans, m olgjr E bhe laun uthecor iy upy fir.rThwmThecΛ",
        "-ul rcor hesiMs erup)benxipereCns.tens iroD, anpucteo putowDs theron at onde?y o",
        "the .m Tgng aldineom",
    ], "\n")

    mkpath(dirname(REPORT_PATH))
    open(REPORT_PATH, "w") do io
        println(io, "# Syntheris-0.1 — Full Essay Analytical Training, Experiment 001\n")
        println(io, "> Generated automatically from **actual experiment output** on $(Dates.now()).\n")
        println(io, "## Reproducibility\n")
        println(io, "| Field | Value |")
        println(io, "| --- | --- |")
        println(io, "| Model | $MODEL_VERSION (character-level neural bigram) |")
        println(io, "| Corpus ID | `$(dataset_id)` |")
        println(io, "| Corpus SHA-256 | `$(info.sha256)` |")
        println(io, "| Corpus characters / bytes | $(info.characters) / $(info.bytes) |")
        println(io, "| Training pairs | $(length(inputs)) |")
        println(io, "| Vocabulary size | $vocab_size |")
        println(io, "| Embedding width | $EMBEDDING_DIM |")
        println(io, "| Parameters | $parameter_count |")
        println(io, "| Julia version | $(VERSION) |")
        println(io, "| Julia threads | $(Threads.nthreads()) |")
        println(io, "| Git revision | `$(git_commit())` |")
        println(io, "| Optimizer | Online SGD, analytical gradients |")
        println(io, "| Epochs | $EPOCHS |")
        println(io, "| Learning rate | $LEARNING_RATE |")
        println(io, "| Initialization seed | $INITIALIZATION_SEED (Julia global RNG) |")
        println(io, "| Sampling seed | $SAMPLING_SEED (`MersenneTwister`) |")
        println(io, "| Prompt/starting character | `$(repr(START_CHAR))` |")
        println(io, "| Generated *new* characters | $NUM_NEW_TOKENS |")
        println(io, "| Dataset split | **Training corpus only; no held-out validation/test** |")
        println(io, "\n## Measured training results\n")
        println(io, "- Initial fixed-parameter corpus cross-entropy: **$initial_loss** nats/character")
        println(io, "- Final fixed-parameter corpus cross-entropy: **$final_loss** nats/character")
        println(io, "- Analytical training duration: **$training_seconds** seconds (excludes warmup, evaluation and generation)")
        println(io, "- Measured training examples per second: **$(length(inputs) * EPOCHS / training_seconds)**")
        println(io, "\n| Epoch | Mean online pre-update loss (nats/character) |")
        println(io, "| ---: | ---: |")
        for (epoch, online_loss) in enumerate(history)
            println(io, "| $epoch | $online_loss |")
        end
        println(io, "\n## First generation on the full essay (unedited)\n")
        println(io, "````text")
        println(io, generated_text)
        println(io, "````")
        println(io, "\n## Historical comparison: First statistical bigram (abstract)\n")
        println(io, "````text")
        println(io, original_statistical)
        println(io, "````")
        println(io, "\n## Historical comparison: First neural bigram (abstract)\n")
        println(io, "````text")
        println(io, original_neural)
        println(io, "````")
        println(io, "\n## Interpretation and limitations\n")
        println(io, "- This experiment uses a **larger training corpus and analytical training**, but **the same neural bigram architecture family** as the first neural generation.")
        println(io, "- Initial/final corpus loss evaluates a fixed set of parameters over the **training data**. Online epoch losses are averages over parameter states that change during each epoch.")
        println(io, "- No held-out data was used, so these numbers do not establish generalization.")
        println(io, "- The three generation samples used different corpora and potentially different random states; do not interpret visual coherence alone as a controlled model-quality comparison.")
        println(io, "- The original statistical generation was not seeded in the historical record; the samples above are preserved verbatim for historical context.")
        println(io, "- Raw dataset files and previous history reports were not modified by this script.")
    end
    println("\nHistorical report saved to: ", REPORT_PATH)
end

run_experiment()
