
using SyntherisML
using BenchmarkTools
using Random
using LinearAlgebra
using Statistics
using Printf
using Dates
using TOML
using Test

const REPO_ROOT = normpath(
    joinpath(@__DIR__, "..", "..")
)

const WORKLOADS = (
(65, 32),
(65, 256),
(256, 512),
(4096, 256),
(32768, 128),
(65536, 128)
)

const PRECISIONS = (Float32, Float64)

const SEED = 42
const BENCHMARK_SAMPLES = 100
const BENCHMARK_SECONDS = 2.0

# ==========================================
# Benchmark result extraction
# ==========================================

function benchmark_metrics(
trial,
examples::Integer,
elements::Integer
)::Dict{String, Any}

    median_ns = median(trial.times)
    minimum_ns = minimum(trial.times)
    p95_ns = quantile(trial.times, 0.95)

    median_seconds = median_ns / 1e9

    return Dict{String, Any}(
        "minimum_ns" => minimum_ns,
        "median_ns" => median_ns,
        "p95_ns" => p95_ns,
        "maximum_ns" => maximum(trial.times),
        "allocated_bytes" => trial.memory,
        "allocations" => trial.allocs,
        "median_gc_ns" => median(trial.gctimes),
        "samples" => length(trial.times),
        "examples_per_second" =>
        examples / median_seconds,
        "elements_per_second" =>
        elements / median_seconds
    )
end

function print_metrics(name, metrics)

    @printf("\n%s\n", name)

    @printf(
    "  Minimum latency:   %12.3f us\n",
    metrics["minimum_ns"] / 1000
    )

    @printf(
    "  Median latency:    %12.3f us\n",
    metrics["median_ns"] / 1000
    )

    @printf(
    "  P95 latency:       %12.3f us\n",
    metrics["p95_ns"] / 1000
    )

    @printf(
    "  Allocations:       %12d\n",
    metrics["allocations"]
    )

    @printf(
    "  Allocated memory:  %12.3f KiB\n",
    metrics["allocated_bytes"] / 1024
    )

    @printf(
    "  Median GC time:    %12.3f us\n",
    metrics["median_gc_ns"] / 1000
    )

    @printf(
    "  Examples/sec:      %12.2f\n",
    metrics["examples_per_second"]
    )

    @printf(
    "  Elements/sec:      %12.2f\n",
    metrics["elements_per_second"]
    )

    println(
        "  Samples:           ",
        metrics["samples"]
    )
end

# ==========================================
# System metadata
# ==========================================

function git_revision()
    try
        return readchomp(
            `git -C $REPO_ROOT rev-parse HEAD`
        )
    catch
        return "unavailable"
    end
end

function git_dirty()
    try
        status = readchomp(
            `git -C $REPO_ROOT status --porcelain`
        )

        return !isempty(status)
    catch
        return true
    end
end

function system_metadata()

    return Dict{String, Any}(
        "timestamp" => string(Dates.now()),
        "julia_version" => string(VERSION),
        "cpu" => Sys.CPU_NAME,
        "cpu_threads" => Sys.CPU_THREADS,
        "julia_threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
        "blas_vendor" => string(BLAS.vendor()),
        "system_memory_bytes" => Int(Sys.total_memory()),
        "architecture" => string(Sys.ARCH),
        "operating_system" => string(Sys.KERNEL),
        "git_revision" => git_revision(),
        "git_dirty" => git_dirty(),
        "random_seed" => SEED,
        "benchmarktools_version" =>
        string(Base.pkgversion(BenchmarkTools))
    )
end

# ==========================================
# Isolated softmax benchmark
# ==========================================

function benchmark_softmax(
::Type{T},
V::Int,
B::Int
) where {T<:AbstractFloat}

    rng = MersenneTwister(SEED)

    logits = randn(rng, T, V, B)

    targets = Int32.(
        rand(rng, 0:(V - 1), B)
    )

    gradient_buffer = similar(logits)
    original_logits = copy(logits)

    allocating =
    SyntherisML.batch_softmax_loss_and_gradients

    buffered =
    SyntherisML.batch_softmax_loss_and_gradients!

    # --------------------------------------
    # Warmup and numerical parity
    # --------------------------------------

    reference = allocating(
        logits,
        targets
    )

    buffered_loss = buffered(
        gradient_buffer,
        logits,
        targets
    )

    tolerance = T === Float32 ? 1e-6 : 1e-12

    max_gradient_error = maximum(
        abs,
        gradient_buffer .- reference.logit_grads
    )

    loss_error = abs(
        buffered_loss - reference.loss
    )

    @test isapprox(
        buffered_loss,
        reference.loss;
            atol=tolerance,
            rtol=tolerance
    )

    @test isapprox(
        gradient_buffer,
        reference.logit_grads;
            atol=tolerance,
            rtol=tolerance
    )

    @test logits == original_logits

    # --------------------------------------
    # Benchmark allocating implementation
    # --------------------------------------

    GC.gc()

    allocating_trial = @benchmark $allocating(
        $logits,
        $targets
    ) samples=BENCHMARK_SAMPLES seconds=BENCHMARK_SECONDS evals=1

    # --------------------------------------
    # Benchmark reusable-buffer implementation
    # --------------------------------------

    GC.gc()

    buffered_trial = @benchmark $buffered(
        $gradient_buffer,
        $logits,
        $targets
    ) samples=BENCHMARK_SAMPLES seconds=BENCHMARK_SECONDS evals=1

    allocating_metrics = benchmark_metrics(
        allocating_trial, B, V * B
    )

    buffered_metrics = benchmark_metrics(
        buffered_trial, B, V * B
    )

    @test logits == original_logits

    speedup =
    allocating_metrics["median_ns"] /
    buffered_metrics["median_ns"]

    allocation_reduction = 1.0 -
    buffered_metrics["allocated_bytes"] /
    max(1, allocating_metrics["allocated_bytes"])

    println("\n==========================================")
    println("SOFTMAX WORKLOAD")
    println("==========================================")

    println("Precision: ", T)
    println("Vocabulary: ", V)
    println("Batch size: ", B)
    println("Logit elements: ", V * B)

    @printf(
    "Input storage: %.3f KiB\n",
    sizeof(T) * V * B / 1024
    )

    print_metrics(
        "ALLOCATING REFERENCE",
        allocating_metrics
    )

    print_metrics(
        "REUSABLE BUFFER",
        buffered_metrics
    )

    println("\nCOMPARISON")

    @printf(
    "  Buffered speedup: %.4fx\n",
    speedup
    )

    @printf(
    "  Allocated bytes reduction: %.2f%%\n",
    100 * allocation_reduction
    )

    @printf(
    "  Maximum gradient error: %.12e\n",
    max_gradient_error
    )

    @printf(
    "  Loss error: %.12e\n",
    loss_error
    )

    return Dict{String, Any}(
        "precision" => string(T),
        "vocab_size" => V,
        "batch_size" => B,
        "elements" => V * B,
        "input_bytes" => sizeof(T) * V * B,
        "allocating" => allocating_metrics,
        "buffered" => buffered_metrics,
        "buffered_speedup" => speedup,
        "allocated_bytes_reduction" =>
        allocation_reduction,
        "maximum_gradient_error" =>
        Float64(max_gradient_error),
        "loss_error" => Float64(loss_error)
    )
end

# ==========================================
# Complete context model benchmark
# ==========================================

function benchmark_context_model(B::Int)

    rng = MersenneTwister(SEED)

    V = 65
    D = 32
    C = 8
    F = 128

    learning_rate = 0.1f0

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

    X = Int32.(
        rand(rng, 0:(V - 1), C, B)
    )

    y = Int32.(
        rand(rng, 0:(V - 1), B)
    )

    parameter_count = sum(length, params)

    @test parameter_count == 43361

    original = deepcopy(params)

    # Warmup backward propagation.

    result = SyntherisML.context_backward(
        params..., X, y
    )

    @test isfinite(result.loss)

    # Warmup training without mutating
    # our benchmark's original parameters.

    warmup_params = deepcopy(params)

    warmup_loss = SyntherisML.context_train_step!(
        warmup_params..., X, y, learning_rate
    )

    @test isfinite(warmup_loss)
    @test params == original

    # --------------------------------------
    # Complete forward/backward propagation
    # --------------------------------------

    GC.gc()

    backward_trial = @benchmark SyntherisML.context_backward(
        $params..., $X, $y
    ) samples=BENCHMARK_SAMPLES seconds=BENCHMARK_SECONDS evals=1

    # --------------------------------------
    # Complete training step
    #
    # Reset parameters before each sample.
    # Setup time is excluded from timing.
    # --------------------------------------

    GC.gc()

    training_trial = @benchmark SyntherisML.context_train_step!(
        working_params..., $X, $y, $learning_rate
    ) setup=(working_params=deepcopy($params)) samples=BENCHMARK_SAMPLES seconds=BENCHMARK_SECONDS evals=1

    backward_metrics = benchmark_metrics(
        backward_trial, B, V * B
    )

    training_metrics = benchmark_metrics(
        training_trial, B, V * B
    )

    @test params == original

    println("\n==========================================")
    println("COMPLETE SYNTHERIS-0.2 MODEL")
    println("==========================================")

    println("Parameters: ", parameter_count)
    println("Batch size: ", B)
    println("Precision: Float32")

    print_metrics(
        "COMPLETE FORWARD/BACKWARD",
        backward_metrics
    )

    print_metrics(
        "COMPLETE TRAINING STEP",
        training_metrics
    )

    return Dict{String, Any}(
        "architecture" => "context_mlp",
        "precision" => "Float32",
        "parameter_count" => parameter_count,
        "vocab_size" => V,
        "embedding_dim" => D,
        "context_length" => C,
        "hidden_units" => F,
        "batch_size" => B,
        "learning_rate" => Float64(learning_rate),
        "backward" => backward_metrics,
        "training" => training_metrics
    )
end

# ==========================================
# Experiment runner
# ==========================================

function main()

    metadata = system_metadata()

    println("=== SYNTHERIS EXPERIMENT 021A ===")
    println("PRE-OPTIMIZATION PERFORMANCE BASELINE")

    println("\nSYSTEM CONFIGURATION")

    for key in sort(collect(keys(metadata)))
        println(key, ": ", metadata[key])
    end

    kernel_results = Dict{String, Any}[]
    model_results = Dict{String, Any}[]

    @testset "Softmax baseline · 021A" begin

        for T in PRECISIONS
            for (V, B) in WORKLOADS

                result = benchmark_softmax(
                    T, V, B
                )

                push!(kernel_results, result)
            end
        end

        for B in (32, 256)

            result = benchmark_context_model(B)

            push!(model_results, result)
        end
    end

    # --------------------------------------
    # Persist original benchmark results
    # --------------------------------------

    history_dir = joinpath(
        REPO_ROOT,
        "research",
        "performance",
        "kernel_history"
    )

    mkpath(history_dir)

    timestamp = Dates.format(
        Dates.now(),
        "yyyymmdd-HHMMSS"
    )

    result_path = joinpath(
        history_dir,
        "$timestamp-softmax-baseline-021a.toml"
    )

    ispath(result_path) && error(
        "Refusing to overwrite baseline: $result_path"
    )

    report = Dict{String, Any}(
        "schema_version" => 1,
        "experiment" => "021A",
        "model_version" => "0.2",
        "description" =>
        "Pre-optimization softmax and context model baseline",
        "system" => metadata,
        "kernel_benchmarks" => kernel_results,
        "model_benchmarks" => model_results
    )

    open(result_path, "w") do io
        TOML.print(io, report; sorted=true)
    end

    println("\n==========================================")
    println("BASELINE PRESERVED")
    println("==========================================")

    println("Kernel configurations: ", length(kernel_results))
    println("Model configurations: ", length(model_results))
    println("Saved to: ", result_path)

    println("\nLet the optimization begin! 🦇")
end

main()
