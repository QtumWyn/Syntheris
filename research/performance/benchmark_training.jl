#!/usr/bin/env julia
# Collect same-session BenchmarkTools samples and record them immutably.
# Run from project root:
# julia --project=core/SyntherisML research/performance/benchmark_training.jl
# Optional: --batches=1,8,32,128,256 --epochs=5 --samples=12

include(joinpath(@__DIR__, "PerformanceObservatory.jl"))
using .PerformanceObservatory
using BenchmarkTools
using SyntherisML
using Dates
using Printf
using Random
using SHA
using Statistics

const PROJECT_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const DATASET = joinpath(PROJECT_ROOT, "datasets", "raw", "physics", "galactic_evolution.txt")

function option(name::String, fallback::String)
    prefix = "--" * name * "="
    for a in ARGS
        startswith(a, prefix) && return a[length(prefix)+1:end]
    end
    return fallback
end

batch_sizes = parse.(Int, split(option("batches", "1,8,32,128,256"), ","))
epochs = parse(Int, option("epochs", "5"))
samples = parse(Int, option("samples", "12"))
learning_rate = parse(Float32, option("learning-rate", "0.01"))
embedding_dim = parse(Int, option("embedding-dim", "16"))

all(x -> x > 0, batch_sizes) || error("All batch sizes must be positive")
epochs > 0 || error("epochs must be positive")
samples > 0 || error("samples must be positive")
embedding_dim > 0 || error("embedding-dim must be positive")
isfile(DATASET) || error("Dataset missing: $DATASET")

text = read(DATASET, String)
vocabulary = SyntherisML.build_vocabulary(text)
inputs, targets = SyntherisML.build_training_pairs(text, vocabulary)
Random.seed!(42)
V = length(vocabulary)
e0 = SyntherisML.initialize_embeddings(V, embedding_dim)
w0, b0 = SyntherisML.initialize_output_layer(embedding_dim, V)

function fixed_loss(e, w, b, inputs, targets)
    total = 0.0
    for (i, t) in zip(inputs, targets)
        total += SyntherisML.neural_token_loss(e, w, b, i, t)
    end
    return total / length(inputs)
end

function git_rev()
    try
        readchomp(pipeline(`git -C $PROJECT_ROOT rev-parse HEAD`, stderr=devnull))
    catch
        "unknown"
    end
end

# Independent measurement functions avoid a dynamic dispatch branch inside the timed expression.
function measure_fused(e0, w0, b0, inputs, targets, epochs, batch_size, lr, samples)
    bench = @benchmarkable SyntherisML.vectorized_batch_train_epochs!(
        e, w, b, $inputs, $targets, $epochs, $batch_size, $lr
    ) setup=(
        e = copy($e0);
        w = copy($w0);
        b = copy($b0)
    ) evals=1
    return median(BenchmarkTools.run(bench; samples=samples, evals=1))
end

function measure_workspace(e0, w0, b0, inputs, targets, epochs, batch_size, lr, samples)
    bench = @benchmarkable SyntherisML.workspace_train_epochs!(
        ws, e, w, b, $inputs, $targets, $epochs, $batch_size, $lr
    ) setup=(
        e = copy($e0);
        w = copy($w0);
        b = copy($b0);
        ws = SyntherisML.TrainingWorkspace(e, w, b, $batch_size)
    ) evals=1
    return median(BenchmarkTools.run(bench; samples=samples, evals=1))
end

function measurement(engine, batch, estimate, final_loss)
    return Dict{String,Any}(
        "engine" => engine,
        "batch_size" => batch,
        "median_ms" => estimate.time / 1e6,
        "allocated_mib" => estimate.memory / 1024^2,
        "allocations" => Int(estimate.allocs),
        "final_loss" => Float64(final_loss),
        "parity_passed" => true)
end

measurements = Dict{String,Any}[]
println("SYNTHERIS PERFORMANCE OBSERVATORY / LIVE BENCHMARK")
println("Julia: ", VERSION, " | threads: ", Threads.nthreads(),
        " | CPU: ", Sys.CPU_NAME)
println("Dataset: ", basename(DATASET), " | examples: ", length(inputs),
        " | epochs: ", epochs, " | samples: ", samples)

for batch in batch_sizes
    e1, w1, b1 = copy(e0), copy(w0), copy(b0)
    e2, w2, b2 = copy(e0), copy(w0), copy(b0)
    ws = SyntherisML.TrainingWorkspace(e2, w2, b2, batch)
    h1 = SyntherisML.vectorized_batch_train_epochs!(e1, w1, b1, inputs, targets, epochs, batch, learning_rate)
    h2 = SyntherisML.workspace_train_epochs!(ws, e2, w2, b2, inputs, targets, epochs, batch, learning_rate)
    for (a,b) in zip((e1, w1, b1, h1), (e2, w2, b2, h2))
        isapprox(a, b; atol=1e-4, rtol=1e-4) || error("PARITY FAILED at batch_size=$batch")
    end
    loss1, loss2 = fixed_loss(e1, w1, b1, inputs, targets), fixed_loss(e2, w2, b2, inputs, targets)
    isapprox(loss1, loss2; atol=1e-4, rtol=1e-4) || error("FINAL LOSS PARITY FAILED at batch_size=$batch")
    @printf("Batch %3d | loss %.6f | benchmarking...\n", batch, loss1)
    a = measure_fused(e0, w0, b0, inputs, targets, epochs, batch, learning_rate, samples)
    b = measure_workspace(e0, w0, b0, inputs, targets, epochs, batch, learning_rate, samples)
    push!(measurements, measurement("fused_vectorized", batch, a, loss1))
    push!(measurements, measurement("workspace", batch, b, loss2))
    @printf("  fused %.3f ms, %d allocs | workspace %.3f ms, %d allocs\n",
            a.time/1e6, a.allocs, b.time/1e6, b.allocs)
end

now_utc = Dates.now(Dates.UTC)
run_id = "syntheris-cpu-" * Dates.format(now_utc, dateformat"yyyymmdd-HHMMSS")
record = Dict{String,Any}(
    "schema_version" => 1,
    "run_id" => run_id,
    "recorded_on" => Dates.format(now_utc, dateformat"yyyy-mm-dd"),
    "origin" => "measured",
    "source" => "Julia BenchmarkTools; fresh model and workspace initialized outside the timed expression",
    "notes" => "Five sequential epochs, no shuffle; median samples; identical train corpus and starting parameters; workspace startup excluded.",
    "workload" => Dict{String,Any}(
        "model" => "Syntheris-0.1 neural bigram",
        "dataset" => "galactic_evolution.txt",
        "dataset_sha256" => bytes2hex(sha256(read(DATASET))),
        "train_examples" => length(inputs),
        "vocab_size" => V,
        "embedding_dim" => embedding_dim,
        "epochs" => epochs,
        "learning_rate" => Float64(learning_rate),
        "sample_count" => samples),
    "environment" => Dict{String,Any}(
        "julia_version" => string(VERSION),
        "threads" => Threads.nthreads(),
        "cpu" => string(Sys.CPU_NAME),
        "os" => string(Sys.KERNEL),
        "git_commit" => git_rev()),
    "measurements" => measurements)

path = save_run(record)
println("Saved immutable benchmark run: ", path)
println("To regenerate the dashboard:")
println("  julia research/performance/observatory.jl dashboard")
