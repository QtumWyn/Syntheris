using SyntherisML

using Random
using LinearAlgebra
using Serialization
using SHA
using TOML
using Printf
using Dates

const SML = SyntherisML

const ROOT = normpath(
    joinpath(@__DIR__, "..", "..")
)


function release_metrics(
result::NamedTuple
)::Dict{String,Any}

    return Dict{String,Any}(
        string(key) => getproperty(result, key)
        for key in keys(result)
    )
end


function write_release_record(
path::AbstractString,
record::AbstractDict
)::Nothing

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

    return nothing
end


function main(args=ARGS)

    length(args) == 1 ||
    error("Provide the Experiment 048 output directory")

    directory = abspath(args[1])

    isdir(directory) ||
    error("Training output directory does not exist")

    record_path = joinpath(
        directory,
        "results.toml"
    )

    record = TOML.parsefile(record_path)

    record["status"] == "training-complete" ||
    error("Full corpus training has not completed")

    record["model_version"] == "Syntheris-0.4" ||
    error("Unexpected model version")

    record["smoke"] == false ||
    error("Cannot release a smoke-test model")

    BLAS.set_num_threads(1)

    # =============================================
    # PHASE 1: LOAD TRUSTED EXPERIMENT PARAMETERS
    # =============================================

    provisional_path = joinpath(
        directory,
        "best-parameters.jls"
    )

    actual_hash = bytes2hex(
        open(sha256, provisional_path)
    )

    actual_hash == record["best_parameter_sha256"] ||
    error("Provisional checkpoint checksum mismatch")

    # Only deserialize the trusted local file created
    # by our own Experiment 048 training process.

    parameters = open(
        deserialize,
        provisional_path
    )

    V = record["vocabulary_size"]
    D = record["embedding_dim"]
    H = record["hidden_dim"]
    L = record["sequence_length"]

    T = eltype(parameters.embeddings)

    actual_T, actual_V, actual_D, actual_H =
    SML._gru_checkpoint_dimensions(parameters)

    (
    actual_T === T &&
    actual_V == V &&
    actual_D == D &&
    actual_H == H &&
    string(T) == record["precision"]
    ) || error("Training metadata does not match parameters")

    # =============================================
    # PHASE 2: PORTABLE CHECKPOINT CREATION
    # =============================================

    checkpoint_path = joinpath(
        directory,
        "syntheris-0.4.s04"
    )

    if !ispath(checkpoint_path)

        SML.gru_save_checkpoint(
            checkpoint_path,
            parameters;
            sequence_length=L,
            epoch=record["best_epoch"],
            validation_loss=record["best_validation_loss"],
            metadata=Dict(
                "experiment" => "048",
                "train_sha256" => record["train_sha256"],
                "validation_sha256" =>
                record["validation_sha256"],
                "provisional_sha256" => actual_hash
            )
        )

    else

        println("Existing portable checkpoint found.")

    end

    # =============================================
    # PHASE 3: CHECKPOINT RESTORATION
    # =============================================

    restored = SML.gru_load_checkpoint(
        checkpoint_path
    )

    original_arrays =
    SML._gru_language_parameter_arrays(parameters)

    restored_arrays =
    SML._gru_language_parameter_arrays(
        restored.parameters
    )

    U = T === Float32 ? UInt32 : UInt64

    for (a, b) in zip(
        original_arrays,
        restored_arrays
    )

        size(a) == size(b) ||
        error("Checkpoint shape mismatch")

        eltype(a) === eltype(b) ||
        error("Checkpoint precision mismatch")

        reinterpret(U, vec(a)) ==
        reinterpret(U, vec(b)) ||
        error("Checkpoint parameter mismatch")

    end

    header = restored.header

    header["epoch"] == record["best_epoch"] ||
    error("Checkpoint epoch mismatch")

    header["sequence_length"] == L ||
    error("Checkpoint sequence length mismatch")

    header["validation_loss"] ==
    record["best_validation_loss"] ||
    error("Checkpoint validation loss mismatch")

    header["metadata"]["train_sha256"] ==
    record["train_sha256"] ||
    error("Checkpoint training corpus mismatch")

    header["metadata"]["validation_sha256"] ==
    record["validation_sha256"] ||
    error("Checkpoint validation corpus mismatch")

    parameters = restored.parameters

    println("==========================================")
    println("SYNTHERIS-0.4 :: NEURAL AWAKENING")
    println("Experiment 049")
    println("==========================================")

    println("Checkpoint: ", checkpoint_path)

    println("Best epoch: ", record["best_epoch"])

    println("Checkpoint bytes: ", filesize(checkpoint_path))

    println("Parameter restoration: BITWISE IDENTICAL")

    # =============================================
    # PHASE 4: HELD-OUT TEST EVALUATION
    # =============================================

    test_path = joinpath(
        ROOT,
        "datasets",
        "raw",
        "general",
        "wikitext-2-raw-v1",
        "test.txt"
    )

    test = read(test_path)

    length(test) == 1_289_123 ||
    error("Unexpected test corpus length")

    test_hash = bytes2hex(sha256(test))

    test_hash != record["train_sha256"] ||
    error("Test and training splits are identical")

    test_hash != record["validation_sha256"] ||
    error("Test and validation splits are identical")

    evaluation_workspace =
    SML.GRULanguageForwardWorkspace(
        T, V, D, H, L
    )

    remaining = (length(test) - 1) % L

    tail_workspace = remaining == 0 ?
    nothing :
    SML.GRULanguageForwardWorkspace(
        T, V, D, H, remaining
    )

    initial_hidden = zeros(T, H)

    # Warm evaluation before measuring the full split.

    warm_corpus = @view test[1:(L+1)]

    SML.gru_evaluate_corpus!(
        evaluation_workspace,
        parameters,
        warm_corpus,
        initial_hidden
    )

    started = time_ns()

    metrics = SML.gru_evaluate_corpus!(
        evaluation_workspace,
        parameters,
        test,
        initial_hidden;
            tail_workspace=tail_workspace
    )

    evaluation_seconds =
    (time_ns() - started) / 1e9

    @assert metrics.processed_pairs ==
    length(test) - 1

    println()
    println("=== HELD-OUT TEST RESULTS ===")

    @printf(
    "Loss: %.8f\n",
    metrics.mean_loss
    )

    @printf(
    "Perplexity: %.6f\n",
    metrics.perplexity
    )

    @printf(
    "Bits per byte: %.6f\n",
    metrics.bits_per_byte
    )

    @printf(
    "Accuracy: %.4f%%\n",
    100 * metrics.accuracy
    )

    @printf(
    "Evaluation time: %.3fs\n",
    evaluation_seconds
    )

    println(
        "Processed pairs: ",
        metrics.processed_pairs
    )

    # =============================================
    # PHASE 5: STATEFUL LANGUAGE GENERATION
    # =============================================

    generation_workspace =
    SML.GRUGenerationWorkspace(
        T, V, D, H
    )

    continuation = Vector{UInt8}(undef, 512)

    prompts = (
    "The universe is ",
    "In the beginning ",
    "The history of ",
    "Scientists discovered that "
    )

    generation_records = Dict{String,Any}[]

    println()
    println("=== GENERATED LANGUAGE ===")

    for (i, text) in enumerate(prompts)

        prompt = SML.byte_encode(text)

        seed = 600 + i

        temperature = 0.8

        top_k = 20

        SML.gru_generate_bytes!(
            continuation,
            generation_workspace,
            parameters,
            prompt,
            initial_hidden;
            rng=MersenneTwister(seed),
            temperature=temperature,
            top_k=top_k
        )

        generated = SML.rnn_display_bytes(
            continuation
        )

        println()
        println("PROMPT: ", text)
        println("OUTPUT: ", repr(generated))

        output_name = "generation-$i.bin"

        write(
            joinpath(directory, output_name),
            continuation
        )

        push!(
            generation_records,
            Dict{String,Any}(
                "prompt" => text,
                "output" => generated,
                "raw_file" => output_name,
                "sha256" => bytes2hex(
                    sha256(continuation)
                ),
                "generated_bytes" =>
                length(continuation),
                "temperature" => temperature,
                "top_k" => top_k,
                "seed" => seed
            )
        )

    end

    # =============================================
    # PHASE 6: MEMORY ACCOUNTING
    # =============================================

    parameter_bytes =
    SML.gru_language_model_parameter_bytes(
        T, V, D, H
    )

    generation_workspace_bytes =
    SML.workspace_buffer_bytes(
        generation_workspace
    )

    inference_payload_bytes =
    parameter_bytes + generation_workspace_bytes

    println()
    println("=== INFERENCE NUMERICAL PAYLOAD ===")

    println(
        "Parameter bytes: ",
        parameter_bytes
    )

    println(
        "Generation workspace bytes: ",
        generation_workspace_bytes
    )

    println(
        "Total numerical payload: ",
        inference_payload_bytes
    )

    # =============================================
    # PHASE 7: RELEASE RECORD
    # =============================================

    release_record = Dict{String,Any}(
        "model_version" => "Syntheris-0.4",
        "architecture" => "gru",
        "experiment" => "049",
        "status" => "release-complete",
        "checkpoint" => basename(checkpoint_path),
        "checkpoint_bytes" => filesize(checkpoint_path),
        "checkpoint_sha256" =>
        bytes2hex(open(sha256, checkpoint_path)),
        "best_epoch" => record["best_epoch"],
        "best_validation_loss" =>
        record["best_validation_loss"],
        "precision" => string(T),
        "vocabulary_size" => V,
        "embedding_dim" => D,
        "hidden_dim" => H,
        "sequence_length" => L,
        "parameter_bytes" => parameter_bytes,
        "generation_workspace_bytes" =>
        generation_workspace_bytes,
        "inference_payload_bytes" =>
        inference_payload_bytes,
        "test_sha256" => test_hash,
        "test_metrics" => release_metrics(metrics),
        "test_evaluation_seconds" =>
        evaluation_seconds,
        "generation" => generation_records,
        "julia_version" => string(VERSION),
        "julia_threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
        "finished_utc" => string(now(UTC))
    )

    write_release_record(
        joinpath(directory, "release.toml"),
        release_record
    )

    println()
    println("==========================================")
    println("SYNTHERIS-0.4 RELEASE COMPLETE")
    println("==========================================")

    return nothing
end


main()