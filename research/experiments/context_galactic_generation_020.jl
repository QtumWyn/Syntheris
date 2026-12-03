# Syntheris-0.2: Experiment 020 — galactic evolution generation
# Run from the repository root.
# Writes one new history report; does not modify the corpus or existing checkpoints.
using SyntherisML
using Random
using Dates
using Printf
using LinearAlgebra

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const DATASET = joinpath(ROOT, "datasets", "raw", "physics", "galactic_evolution.txt")
const REPORT = joinpath(@__DIR__, "history", "syntheris-0.2-galactic-evolution-generation-020.md")
const C = 8
const D = 32
const F = 128
const BATCH = 32
const MAX_EPOCHS = 100
const PATIENCE = 5
const LR = 0.1f0
const TRAIN_RATIO = 0.8
const INIT_SEED = 42
const TRAIN_SEED = 2026
const SAMPLE_SEED = 43
const NEW_TOKENS = 200
const TEMPERATURES = (0.5f0, 0.8f0, 1.0f0)

function evaluate(params, X, y)
    E, W1, b1, W2, b2 = params
    total = 0.0
    correct = 0
    for start in 1:2048:length(y)
        stop = min(start + 2047, length(y))
        bx = @view X[:, start:stop]
        by = @view y[start:stop]
        H = SyntherisML.gather_context_embeddings(E, bx)
        Q = SyntherisML.context_hidden_activations(H, W1, b1)
        Z = SyntherisML.context_output_logits(Q, W2, b2)
        total += Float64(SyntherisML.batch_cross_entropy_loss(Z, by)) * length(by)
        for j in axes(Z, 2)
            correct += argmax(@view Z[:, j]) - 1 == by[j]
        end
    end
    loss = total / length(y)
    return (; loss, perplexity=exp(loss), accuracy=correct / length(y))
end

function git_revision()
    try
        return readchomp(`git -C $ROOT rev-parse HEAD`)
    catch
        return "unavailable"
    end
end

function main()
    ispath(REPORT) && error("History report already exists: $REPORT")
    metadata = SyntherisML.inspect_dataset(DATASET)
    text = read(DATASET, String)
    vocab = SyntherisML.build_vocabulary(text)
    tokens = Int32.(SyntherisML.encode(text, vocab))
    split = floor(Int, length(tokens) * TRAIN_RATIO)
    train_X, train_y = SyntherisML.build_context_windows(tokens[1:split], C)
    val_X, val_y = SyntherisML.build_context_windows(tokens[split+1:end], C)

    # Match the old starting character as closely as the eight-character
    # context permits: use the first eight characters of the original abstract.
    prompt = "When peo"
    all(c -> haskey(vocab, c), prompt) || error("Prompt contains unknown characters")
    prompt_tokens = Int32.(SyntherisML.encode(prompt, vocab))

    V = length(vocab)
    rng = MersenneTwister(INIT_SEED)
    train_rng = MersenneTwister(TRAIN_SEED)
    params = (
        0.05f0 .* randn(rng, Float32, V, D),
        0.05f0 .* randn(rng, Float32, F, C * D),
        zeros(Float32, F),
        0.05f0 .* randn(rng, Float32, V, F),
        zeros(Float32, V)
    )
    initial_train = evaluate(params, train_X, train_y)
    initial_val = evaluate(params, val_X, val_y)
    best = deepcopy(params)
    best_loss = initial_val.loss
    best_epoch = 0
    stale = 0
    history = NamedTuple[]
    train_seconds = 0.0
    eval_seconds = 0.0

    # Warm up on copies, leaving the actual model and training RNG untouched.
    warmup = deepcopy(params)
    SyntherisML.context_train!(
        warmup..., train_X[:, 1:min(BATCH, length(train_y))],
        train_y[1:min(BATCH, length(train_y))];
        epochs=1, batch_size=BATCH, learning_rate=LR, shuffle=true,
        rng=MersenneTwister(TRAIN_SEED)
    )

    println("=== SYNTHERIS-0.2 GALACTIC EVOLUTION 020 ===")
    for epoch in 1:MAX_EPOCHS
        train_seconds += @elapsed begin
            online = only(SyntherisML.context_train!(
                params..., train_X, train_y;
                epochs=1, batch_size=BATCH, learning_rate=LR,
                shuffle=true, rng=train_rng
            ))
        end
        eval_seconds += @elapsed begin
            train = evaluate(params, train_X, train_y)
            val = evaluate(params, val_X, val_y)
        end
        all(isfinite, (online, train.loss, val.loss)) || error("Nonfinite loss")
        push!(history, (; epoch, online, train=train.loss,
                        validation=val.loss, accuracy=val.accuracy))
        if val.loss < best_loss
            best_loss = val.loss
            best_epoch = epoch
            stale = 0
            for (dst, src) in zip(best, params)
                copyto!(dst, src)
            end
        else
            stale += 1
        end
        @printf("Epoch %3d | Train %.6f | Val %.6f | Val Acc %.2f%%\n",
                epoch, train.loss, val.loss, 100 * val.accuracy)
        stale >= PATIENCE && break
    end
    final_train = evaluate(best, train_X, train_y)
    final_val = evaluate(best, val_X, val_y)
    @assert isapprox(final_val.loss, best_loss)
    @assert best_epoch > 0 "No validation improvement; inspect the training run"

    samples = map(TEMPERATURES) do temperature
        generated = SyntherisML.context_generate(
            best..., prompt_tokens; new_tokens=NEW_TOKENS,
            temperature=temperature, rng=MersenneTwister(SAMPLE_SEED)
        )
        @assert length(generated) == length(prompt_tokens) + NEW_TOKENS
        @assert generated[1:length(prompt_tokens)] == prompt_tokens
        continuation = SyntherisML.decode(generated[length(prompt_tokens)+1:end], vocab)
        output = SyntherisML.decode(generated, vocab)
        println("\n=== Temperature $temperature ===\n", output)
        return (; temperature, output, continuation)
    end

    mkpath(dirname(REPORT))
    ispath(REPORT) && error("History report already exists: $REPORT")
    open(REPORT, "w") do io
        println(io, "# Syntheris-0.2: Galactic Evolution Generation, Experiment 020\n")
        println(io, "> Generated from actual local experiment output on $(Dates.now()).\n")
        println(io, "## Reproducibility\n")
        println(io, "| Field | Value |")
        println(io, "| --- | --- |")
        for (key, value) in (
            ("Corpus", "`physics/galactic_evolution.txt`"),
            ("SHA-256", metadata.sha256),
            ("Characters / bytes", "$(metadata.characters) / $(metadata.bytes)"),
            ("Julia / threads / BLAS threads", "$VERSION / $(Threads.nthreads()) / $(BLAS.get_num_threads())"),
            ("Git revision", git_revision()),
            ("Working tree", "Not recorded; revision alone does not prove clean source"),
            ("Architecture", "Context MLP, tanh, FP32"),
            ("Vocabulary / C / D / F", "$V / $C / $D / $F"),
            ("Parameters", sum(length, params)),
            ("Train / validation examples", "$(length(train_y)) / $(length(val_y))"),
            ("Split", "Contiguous 80/20 before window construction; full-corpus vocabulary"),
            ("Batch / learning rate", "$BATCH / $LR"),
            ("Epoch limit / patience", "$MAX_EPOCHS / $PATIENCE"),
            ("Completed / best epoch", "$(length(history)) / $best_epoch"),
            ("Initialization / training / sampling seeds", "$INIT_SEED / $TRAIN_SEED / $SAMPLE_SEED"),
            ("Prompt", repr(prompt)),
            ("New characters per sample", NEW_TOKENS)
        )
            println(io, "| $key | $value |")
        end
        println(io, "\n## Measured results\n")
        println(io, "| Metric | Initial | Best model |")
        println(io, "| --- | ---: | ---: |")
        for (name, a, b) in (
            ("Train loss", initial_train.loss, final_train.loss),
            ("Validation loss", initial_val.loss, final_val.loss),
            ("Train perplexity", initial_train.perplexity, final_train.perplexity),
            ("Validation perplexity", initial_val.perplexity, final_val.perplexity),
            ("Train accuracy", initial_train.accuracy, final_train.accuracy),
            ("Validation accuracy", initial_val.accuracy, final_val.accuracy)
        )
            println(io, "| $name | $a | $b |")
        end
        println(io, "\nTraining time: $train_seconds s; evaluation time: $eval_seconds s.")
        println(io, "Training examples/s: $(length(history)*length(train_y)/train_seconds).")
        println(io, "\n| Epoch | Online loss | Fixed train loss | Validation loss | Validation accuracy |")
        println(io, "| ---: | ---: | ---: | ---: | ---: |")
        for h in history
            println(io, "| $(h.epoch) | $(h.online) | $(h.train) | $(h.validation) | $(h.accuracy) |")
        end
        println(io, "\n## Syntheris-0.2 generation (unedited)\n")
        for s in samples
            println(io, "### Temperature $(s.temperature)\n")
            println(io, "````text\n", s.output, "\n````\n")
        end
        println(io, "## Historical generations (unedited)\n")
        println(io, "### Syntheris-0.1 analytical bigram (full essay)\n")
        println(io, "````text")
        println(io, raw"""Whe theo the Thasthennuticthe owe The nder s tenreng pemto aland octh trje or muntiveanodingyo indy ave then laticr. sur2nbly s. inginsblod&;e  (;ers the tourted thenin. t sind the the Co aly & eathend""")
        println(io, "````\n")
        println(io, "### Statistical bigram (abstract)\n")
        println(io, "````text")
        println(io, raw"""Whinje
torm el-f thest nifof stheve.
ond
thes f tifitheve Eve a trest g be l paroe. o gaieconde sel. conaram?
ct, okeve obed iese pr att f gexples ts ing ccucow an mofont geracthed
gers owirion, er tho""")
        println(io, "````\n")
        println(io, "### First neural bigram (abstract)\n")
        println(io, "````text")
        println(io, raw"""WE cther thif e, terervuqhogaWhy a, ienbot)E tans, m olgjr E bhe laun uthecor iy upy fir.rThwmThecΛ
-ul rcor hesiMs erup)benxipereCns.tens iroD, anpucteo putowDs theron at onde?y o
the .m Tgng aldineom""")
        println(io, "````\n")

        println(io, "## Interpretation and limitations\n")
        println(io, "- New samples contain an eight-character prompt and 200 generated characters; historical samples start with one character and generate 200 more.")
        println(io, "- Temperature 1.0 is the closest sampling-setting comparison; lower temperatures are exploratory.")
        println(io, "- The old abstract-only models and full-essay bigram used different data and training schedules. This is a historical qualitative comparison, not a controlled architecture benchmark.")
        println(io, "- The new model was trained from scratch on the essay training partition, not fine-tuned from the Shakespeare checkpoint.")
        println(io, "- Validation selects the best epoch; no independent test set was used. Generated continuations do not establish factual or semantic understanding.")
    end
    println("\nBest validation epoch: ", best_epoch)
    println("Best validation loss: ", final_val.loss)
    println("History report saved: ", REPORT)
end

main()
