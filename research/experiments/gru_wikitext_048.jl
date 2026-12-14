using SyntherisML
using Random, LinearAlgebra
using Printf, Dates, SHA, TOML
using Serialization

const SML = SyntherisML

const ROOT = normpath(
    joinpath(@__DIR__, "..", "..")
)


function load_gru_split(
directory,
name,
smoke
)
    path = joinpath(directory, name * ".txt")

    isfile(path) ||
    error("Missing corpus: $path")

    corpus = if smoke

        open(io -> read(io, 8193), path)

    else

        read(path)

    end

    length(corpus) >= 2 ||
    error("Corpus split is too short")

    smoke && length(corpus) != 8193 &&
    error("Incomplete smoke fixture")

    return corpus
end


function make_tail_workspace(
T,
V,
D,
H,
L,
corpus
)
    remaining = (length(corpus) - 1) % L

    return remaining == 0 ?
    nothing :
    SML.GRULanguageForwardWorkspace(
        T, V, D, H, remaining
    )
end


function evaluate_gru!(
workspace,
tail_workspace,
parameters,
corpus,
initial_hidden
)
    started = time_ns()

    result = SML.gru_evaluate_corpus!(
        workspace,
        parameters,
        corpus,
        initial_hidden;
            tail_workspace=tail_workspace
    )

    elapsed = (time_ns() - started) / 1e9

    isfinite(result.mean_loss) ||
    error("Nonfinite evaluation loss")

    @assert result.processed_pairs ==
    length(corpus) - 1

    return result, elapsed
end


function gru_metrics(result::NamedTuple)

    return Dict{String,Any}(
        string(key) => getproperty(result, key)
        for key in keys(result)
    )
end


function write_gru_record(path, record)

    temporary, io = mktemp(dirname(path))

    try

        TOML.print(io, record; sorted=true)

        close(io)

        Base.Filesystem.rename(
            temporary,
            path
        )

    finally

        isopen(io) && close(io)

        ispath(temporary) && rm(temporary)

    end
end


function save_provisional_parameters(path, parameters)

    temporary, io = mktemp(dirname(path))

    try

        serialize(io, parameters)

        close(io)

        Base.Filesystem.rename(
            temporary,
            path
        )

    finally

        isopen(io) && close(io)

        ispath(temporary) && rm(temporary)

    end
end


function main(args=ARGS)

    smoke = "--smoke" in args

    epochs = smoke ? 2 : 10

    T = Float32

    V, D, H, L = 256, 32, 128, 128

    learning_rate = 0.1
    max_norm = 5.0

    seed = 320

    BLAS.set_num_threads(1)

    directory = joinpath(
        ROOT,
        "datasets",
        "raw",
        "general",
        "wikitext-2-raw-v1"
    )

    train = load_gru_split(
        directory,
        "train",
        smoke
    )

    validation = load_gru_split(
        directory,
        "validation",
        smoke
    )

    if !smoke

        length(train) == 10_927_796 ||
        error("Unexpected full training corpus size")

        length(validation) == 1_145_547 ||
        error("Unexpected full validation corpus size")

    end

    train_hash = bytes2hex(sha256(train))
    validation_hash = bytes2hex(sha256(validation))

    train_hash != validation_hash ||
    error("Training and validation splits are identical")

    stamp = Dates.format(
        now(UTC),
        "yyyymmdd-HHMMSS"
    )

    name = smoke ? "smoke-048" : "wikitext-048"

    output_directory = joinpath(
        ROOT,
        "artifacts",
        "models",
        "$name-$stamp"
    )

    ispath(output_directory) &&
    error("Run directory already exists")

    mkpath(dirname(output_directory))
    mkdir(output_directory)

    record_path = joinpath(
        output_directory,
        "results.toml"
    )

    parameter_path = joinpath(
        output_directory,
        "best-parameters.jls"
    )

    parameters =
    SML.initialize_gru_language_model(
        T, V, D, H;
        rng=MersenneTwister(seed)
    )

    workspace =
    SML.GRUTrainingWorkspace(
        T, V, D, H, L
    )

    train_tail = make_tail_workspace(
        T, V, D, H, L, train
    )

    validation_tail = make_tail_workspace(
        T, V, D, H, L, validation
    )

    initial_hidden = zeros(T, H)

    record = Dict{String,Any}(
        "experiment" => "048",
        "model_version" => "Syntheris-0.4",
        "status" => "running",
        "smoke" => smoke,
        "seed" => seed,
        "precision" => string(T),
        "vocabulary_size" => V,
        "embedding_dim" => D,
        "hidden_dim" => H,
        "sequence_length" => L,
        "parameter_count" =>
        SML.gru_language_model_parameter_count(V, D, H),
        "parameter_bytes" =>
        SML.gru_language_model_parameter_bytes(T, V, D, H),
        "training_workspace_bytes" =>
        SML.workspace_buffer_bytes(workspace),
        "learning_rate" => learning_rate,
        "max_norm" => max_norm,
        "train_bytes" => length(train),
        "validation_bytes" => length(validation),
        "train_sha256" => train_hash,
        "validation_sha256" => validation_hash,
        "julia_version" => string(VERSION),
        "julia_threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
        "blas_config" => string(BLAS.get_config()),
        "cpu" => string(Sys.CPU_NAME),
        "hidden_state_policy" => "reset-to-zero-per-chunk",
        "training_tail_policy" => "omit-incomplete-sequence",
        "evaluation_tail_policy" => "include-all-pairs",
        "order" => "sequential",
        "selection" => "lowest-validation-loss",
        "parameter_format" => "provisional-julia-serialization",
        "epochs" => Dict{String,Any}[]
    )

    # Warm the computational paths using a separate
    # parameter copy so the actual model stays untrained.

    warm_corpus = @view train[1:(L+1)]

    SML.gru_train_epoch!(
        workspace,
        deepcopy(parameters),
        warm_corpus,
        initial_hidden;
        learning_rate=learning_rate,
        max_norm=max_norm
    )

    SML.gru_evaluate_corpus!(
        workspace.forward_workspace,
        parameters,
        warm_corpus,
        initial_hidden
    )

    best_loss = Inf
    best_epoch = -1

    println("==========================================")
    println("SYNTHERIS-0.4 :: NEURAL EVOLUTION")
    println("Experiment 048")
    println(smoke ? "SMOKE RUN" : "FULL WIKITEXT-2")
    println("==========================================")

    println("Output: ", output_directory)
    println("Training bytes: ", length(train))
    println("Validation bytes: ", length(validation))
    println("Epochs: ", epochs)

    for epoch in 0:epochs

        row = Dict{String,Any}(
            "epoch" => epoch
        )

        # Epoch zero measures the untrained model.

        if epoch > 0

            started = time_ns()

            online = SML.gru_train_epoch!(
                workspace,
                parameters,
                train,
                initial_hidden;
                    learning_rate=learning_rate,
                    max_norm=max_norm
            )

            elapsed = (time_ns() - started) / 1e9

            @assert online.processed_pairs +
            online.remaining_pairs ==
            length(train) - 1

            row["online_training"] = gru_metrics(online)

            row["training_seconds"] = elapsed

            row["tokens_per_second"] =
            online.processed_pairs / elapsed

        end

        train_metrics, train_seconds = evaluate_gru!(
            workspace.forward_workspace,
            train_tail,
            parameters,
            train,
            initial_hidden
        )

        validation_metrics, validation_seconds =
        evaluate_gru!(
            workspace.forward_workspace,
            validation_tail,
            parameters,
            validation,
            initial_hidden
        )

        row["fixed_train"] =
        gru_metrics(train_metrics)

        row["fixed_validation"] =
        gru_metrics(validation_metrics)

        row["train_evaluation_seconds"] =
        train_seconds

        row["validation_seconds"] =
        validation_seconds

        row["generalization_gap"] =
        validation_metrics.mean_loss -
        train_metrics.mean_loss

        improved =
        validation_metrics.mean_loss < best_loss

        if improved

            best_loss = validation_metrics.mean_loss
            best_epoch = epoch

            save_provisional_parameters(
                parameter_path,
                parameters
            )

        end

        row["new_best"] = improved

        push!(record["epochs"], row)

        record["best_epoch"] = best_epoch
        record["best_validation_loss"] = best_loss

        write_gru_record(record_path, record)

        @printf(
        "Epoch %2d | Train %.6f | Val %.6f | PPL %.4f | BPB %.6f | Acc %.2f%%\n",
        epoch,
        train_metrics.mean_loss,
        validation_metrics.mean_loss,
        validation_metrics.perplexity,
        validation_metrics.bits_per_byte,
        100 * validation_metrics.accuracy
        )

        if epoch > 0

            online = row["online_training"]

            @printf(
            "         | %.2fs | %.0f tokens/s | Clipped %d/%d\n",
            row["training_seconds"],
            row["tokens_per_second"],
            online["clipped_steps"],
            online["sequence_count"]
            )

        end

        improved && println(
            "         | New best validation model saved"
        )

    end

    record["status"] = smoke ?
    "smoke-complete" :
    "training-complete"

    record["finished_utc"] = string(now(UTC))

    record["best_parameter_sha256"] =
    bytes2hex(open(sha256, parameter_path))

    write_gru_record(record_path, record)

    println("==========================================")
    println("NEURAL EVOLUTION COMPLETE")
    println("Best epoch: ", best_epoch)
    println("Best validation loss: ", best_loss)
    println("Parameters: ", parameter_path)
    println("Results: ", record_path)
    println("==========================================")

    return nothing
end

main()