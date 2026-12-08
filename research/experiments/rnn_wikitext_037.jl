# Reproducible Syntheris-0.3 release baseline.
using SyntherisML, Random, LinearAlgebra, Printf, TOML, SHA, Dates
const SML = SyntherisML
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))

function options(args)
    smoke = false
    opts = Dict("epochs" => "10", "patience" => "0", "seed" => "320",
        "blas-threads" => "1", "output" => "")
    for arg in args
        if arg == "--smoke"
            smoke = true
            continue
        end
        startswith(arg, "--") && occursin('=', arg) || error("Expected --key=value or --smoke: $arg")
        key, value = split(arg[3:end], '='; limit=2)
        haskey(opts, key) || error("Unknown option $key")
        opts[key] = value
    end
    epochs = smoke ? 2 : parse(Int, opts["epochs"])
    patience = parse(Int, opts["patience"])
    seed = parse(Int, opts["seed"])
    threads = parse(Int, opts["blas-threads"])
    epochs > 0 && patience >= 0 && seed >= 0 && threads > 0 || error("Invalid experiment options")
    stamp = Dates.format(now(UTC), "yyyymmdd-HHMMSS")
    name = smoke ? "smoke-037" : "wikitext-037"
    output = isempty(opts["output"]) ? joinpath(ROOT, "artifacts", "models", "$name-$stamp") : abspath(opts["output"])
    return (; smoke, epochs, patience, seed, threads, output)
end

function git_value(cmd, fallback="unavailable")
    try
        return readchomp(Cmd(cmd; dir=ROOT))
    catch
        return fallback
    end
end

# A new run directory is required. Never overwrite the results of a previous run.
function write_record(path, record)
    temporary, io = mktemp(dirname(path))
    try
        TOML.print(io, record; sorted=true)
        close(io)
        # Same-filesystem rename; previous complete record remains until replacement.
        Base.Filesystem.rename(temporary, path)
    finally
        isopen(io) && close(io)
        ispath(temporary) && rm(temporary)
    end
end

function load_split(dir, name, smoke)
    path = joinpath(dir, name * ".txt")
    isfile(path) || error("Missing corpus: $path")
    bytes = smoke ? open(io -> read(io, 8193), path) : read(path)
    length(bytes) >= 2 || error("Empty corpus split $name")
    smoke && length(bytes) != 8193 && error("Smoke fixture must be 8193 bytes")
    return bytes, Dict("path" => relpath(path, ROOT), "bytes" => length(bytes),
        "sha256" => bytes2hex(sha256(bytes)), "prefix_only" => smoke)
end

function metrics(result)
    return Dict{String,Any}(string(key) => getproperty(result, key) for key in keys(result))
end

function timed_evaluation(workspace, p, corpus, h0)
    start = time_ns()
    result = SML.rnn_evaluate_corpus!(workspace, p, corpus, h0)
    elapsed = (time_ns() - start) / 1e9
    isfinite(result.mean_loss) && isfinite(result.perplexity) && isfinite(result.bits_per_byte) ||
        error("Nonfinite evaluation metrics")
    return result, elapsed
end

function main(args=ARGS)
    cfg = options(args)
    BLAS.set_num_threads(cfg.threads)
    V, D, H, L = 256, 32, 128, 128
    rate, threshold = 0.1, 5.0
    T = Float32
    data_dir = joinpath(ROOT, "datasets", "raw", "general", "wikitext-2-raw-v1")
    train, train_info = load_split(data_dir, "train", cfg.smoke)
    validation, val_info = load_split(data_dir, "validation", cfg.smoke)
    train_info["sha256"] != val_info["sha256"] || error("Training and validation fixtures are identical")
    if !cfg.smoke
        isfile(joinpath(data_dir, "test.txt")) || error("Missing held-out test split")
        # Refuse accidentally truncated full-corpus fixtures.
        length(train) == 10_927_796 || error("Unexpected full training byte count")
        length(validation) == 1_145_547 || error("Unexpected full validation byte count")
    end
    ispath(cfg.output) && error("Run directory already exists: $(cfg.output)")
    mkpath(dirname(cfg.output))
    mkdir(cfg.output)
    record_path = joinpath(cfg.output, "results.toml")

    p = SML.rnn_initialize_parameters(MersenneTwister(cfg.seed), T, V, D, H)
    workspace = SML.RNNTrainingWorkspace(T, V, D, H, L)
    h0 = zeros(T, H)
    revision = git_value(`git rev-parse HEAD`)
    dirty = git_value(`git status --porcelain`) != ""
    metadata = Dict{String,Any}("seed" => cfg.seed, "git_revision" => revision,
        "git_dirty" => dirty, "train_sha256" => train_info["sha256"],
        "validation_sha256" => val_info["sha256"], "learning_rate" => rate,
        "max_norm" => threshold, "smoke" => cfg.smoke)
    record = Dict{String,Any}(
        "experiment" => "037", "model_version" => "Syntheris-0.3",
        "status" => "running", "smoke" => cfg.smoke,
        "started_utc" => string(now(UTC)), "seed" => cfg.seed,
        "precision" => string(T), "vocab_size" => V, "embedding_dim" => D,
        "hidden_dim" => H, "sequence_length" => L,
        "parameter_count" => sum(length, values(p)), "learning_rate" => rate,
        "max_norm" => threshold, "requested_epochs" => cfg.epochs,
        "patience" => cfg.patience, "julia_version" => string(VERSION),
        "julia_threads" => Threads.nthreads(), "blas_threads" => BLAS.get_num_threads(),
        "blas_config" => string(BLAS.get_config()), "cpu" => string(Sys.CPU_NAME),
        "git_revision" => revision, "git_dirty" => dirty,
        "hidden_state_policy" => "reset-to-zero-per-chunk",
        "training_tail_policy" => "omit-incomplete-sequence",
        "evaluation_tail_policy" => "include-all-pairs",
        "order" => "sequential", "selection" => "strictly-lowest-validation-loss",
        "train" => train_info, "validation" => val_info,
        "epochs" => Dict{String,Any}[])

    # Warm the complete and partial evaluation paths and training path without
    # updating the experiment's model. Excluded from reported epoch times.
    warm = @view train[1:(L + 1)]
    SML.rnn_evaluate_corpus!(workspace, p, warm, h0)
    SML.rnn_evaluate_corpus!(workspace, p, @view(train[1:L]), h0)
    SML.rnn_train_epoch!(workspace, deepcopy(p), warm, h0; learning_rate=rate, max_norm=threshold)

    best_loss = Inf
    best_epoch = -1
    best_path = ""
    stale = 0
    println("Syntheris-0.3 | ", cfg.smoke ? "SMOKE ONLY" : "FULL WIKITEXT-2")
    println("Run directory: ", cfg.output)
    println("Git revision: ", revision, " | dirty: ", dirty)
    for epoch in 0:cfg.epochs
        row = Dict{String,Any}("epoch" => epoch)
        if epoch > 0
            started = time_ns()
            online = SML.rnn_train_epoch!(workspace, p, train, h0; learning_rate=rate, max_norm=threshold)
            seconds = (time_ns() - started) / 1e9
            row["online_training"] = metrics(online)
            row["train_seconds"] = seconds
            row["tokens_per_second"] = online.processed_pairs / seconds
            @assert online.processed_pairs + online.remaining_pairs == length(train) - 1
        end
        train_metrics, train_eval_seconds = timed_evaluation(workspace, p, train, h0)
        val_metrics, val_eval_seconds = timed_evaluation(workspace, p, validation, h0)
        @assert train_metrics.processed_pairs == length(train) - 1
        @assert val_metrics.processed_pairs == length(validation) - 1
        row["fixed_train"] = metrics(train_metrics)
        row["fixed_validation"] = metrics(val_metrics)
        row["train_eval_seconds"] = train_eval_seconds
        row["validation_eval_seconds"] = val_eval_seconds
        row["generalization_gap"] = val_metrics.mean_loss - train_metrics.mean_loss
        if val_metrics.mean_loss < best_loss
            path = joinpath(cfg.output, "epoch-$(lpad(string(epoch), 3, '0')).s03")
            SML.rnn_save_checkpoint(path, p; sequence_length=L, epoch=epoch,
                validation_loss=val_metrics.mean_loss, metadata=metadata)
            best_path = path
            best_loss = val_metrics.mean_loss
            best_epoch = epoch
            stale = 0
            row["new_best"] = true
        else
            stale += 1
            row["new_best"] = false
        end
        push!(record["epochs"], row)
        record["best_epoch"] = best_epoch
        record["best_validation_loss"] = best_loss
        record["best_checkpoint"] = basename(best_path)
        write_record(record_path, record)
        @printf("Epoch %2d | Train %.6f | Val %.6f | Val BPB %.6f | Val acc %.2f%% | Gap %+.6f\n",
            epoch, train_metrics.mean_loss, val_metrics.mean_loss, val_metrics.bits_per_byte,
            100 * val_metrics.accuracy, row["generalization_gap"])
        if epoch > 0
            @printf("         | Train %.3fs | %.0f tokens/s | Clipped %d/%d\n",
                row["train_seconds"], row["tokens_per_second"], row["online_training"]["clipped_steps"],
                row["online_training"]["sequence_count"])
        end
        if cfg.patience > 0 && stale >= cfg.patience
            println("Early stopping: no validation improvement in $(cfg.patience) epochs")
            break
        end
    end

    # Restore the lowest-validation-loss checkpoint. Do not tune against test.
    restored = SML.rnn_load_checkpoint(best_path)
    best = restored.parameters
    best_validation, _ = timed_evaluation(workspace, best, validation, h0)
    @assert restored.header["epoch"] == best_epoch
    @assert isapprox(best_validation.mean_loss, best_loss; atol=1e-10, rtol=1e-10)
    record["restored_validation"] = metrics(best_validation)
    record["best_checkpoint_sha256"] = bytes2hex(open(sha256, best_path))
    if !cfg.smoke
        test, test_info = load_split(data_dir, "test", false)
        length(test) == 1_289_123 || error("Unexpected full test byte count")
        test_info["sha256"] ∉ (train_info["sha256"], val_info["sha256"]) || error("Test split is identical to another split")
        result, elapsed = timed_evaluation(workspace, best, test, h0)
        @assert result.processed_pairs == length(test) - 1
        record["test"] = test_info
        record["held_out_test"] = metrics(result)
        record["test_seconds"] = elapsed
        @printf("Held-out test | Loss %.6f | BPB %.6f | Accuracy %.2f%%\n", result.mean_loss, result.bits_per_byte, 100 * result.accuracy)
    end

    prompt = collect(codeunits("The history of"))
    samples = Dict{String,Any}[]
    for (i, temp) in enumerate((0.0, 0.7, 1.0))
        output = SML.rnn_generate_bytes(best, prompt, h0, 256;
            rng=MersenneTwister(cfg.seed + i), temperature=temp)
        filename = "sample-$i.bin"
        write(joinpath(cfg.output, filename), output)
        display_text = SML.rnn_display_bytes(vcat(prompt, output))
        # repr prevents control sequences generated by the model from affecting the terminal.
        println("Temperature $temp: ", repr(display_text))
        push!(samples, Dict("temperature" => temp, "seed" => cfg.seed + i,
            "prompt" => String(copy(prompt)), "continuation_bytes" => length(output),
            "raw_file" => filename, "display_escaped" => repr(display_text)))
    end
    record["generation_samples"] = samples
    record["completed_utc"] = string(now(UTC))
    record["status"] = cfg.smoke ? "smoke-complete" : "full-run-complete"
    record["learning_gate"] = best_epoch > 0 && best_loss < record["epochs"][1]["fixed_validation"]["mean_loss"]
    write_record(record_path, record)
    println("Best checkpoint: ", best_path)
    println("Best epoch: ", best_epoch)
    println("Results: ", record_path)
    record["learning_gate"] || error("No validation improvement over untrained baseline; review before release")
    println(cfg.smoke ? "SMOKE COMPLETE (not a release)" : "FULL RUN COMPLETE (review results before tagging release)")
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
