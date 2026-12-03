
using SyntherisML
using BenchmarkTools
using Random
using LinearAlgebra
using Statistics
using Printf
using Dates
using TOML
using SHA
using Test

BLAS.set_num_threads(10)

const SEED = 42

const CONFIGURATIONS = (
(65, 32),
(65, 256),
(256, 512),
(4096, 256),
(32768, 128),
(65536, 128)
)

const PRECISIONS = (Float32, Float64)

const REPO_ROOT = normpath(
    joinpath(@__DIR__, "..", "..")
)

const OUTPUT_DIR = joinpath(
    REPO_ROOT,
    "research",
    "performance",
    "kernel_history"
)

const KERNEL_SOURCE = joinpath(
    REPO_ROOT,
    "core",
    "SyntherisML",
    "src",
    "kernels",
    "softmax.jl"
)

const allocating =
SyntherisML.batch_softmax_loss_and_gradients

const buffered =
SyntherisML.batch_softmax_loss_and_gradients!

const optimized =
SyntherisML.fused_softmax_cross_entropy!


# ==================================================
# Benchmark statistics
# ==================================================

function summarize_trial(trial, V, B)

    estimate = median(trial)

    median_ns = estimate.time

    return Dict{String, Any}(
        "samples" => length(trial.times),
        "minimum_ns" => minimum(trial.times),
        "median_ns" => median_ns,
        "mean_ns" => mean(trial.times),
        "maximum_ns" => maximum(trial.times),
        "stddev_ns" => std(trial.times; corrected=false),
        "p95_ns" => quantile(trial.times, 0.95),
        "allocated_bytes" => estimate.memory,
        "allocations" => estimate.allocs,
        "median_gc_ns" => estimate.gctime,
        "examples_per_second" => B * 1e9 / median_ns,
        "elements_per_second" => V * B * 1e9 / median_ns
    )

end


# ==================================================
# Numerical verification
# ==================================================

function numerical_metrics(
loss,
gradients,
reference_loss,
reference_gradients
)

    difference =
    Float64.(gradients) .- reference_gradients

    column_sums = vec(
        sum(Float64.(gradients); dims=1)
    )

    return Dict{String, Any}(
        "loss" => Float64(loss),
        "absolute_loss_error" =>
        abs(loss - reference_loss),
        "maximum_gradient_error" =>
        maximum(abs, difference),
        "mean_gradient_error" =>
        mean(abs, difference),
        "maximum_conservation_error" =>
        maximum(abs, column_sums),
        "finite_loss" => isfinite(loss),
        "finite_gradients" => all(isfinite, gradients)
    )

end


function verify_optimized(metrics, T, reference_loss)

    tolerance = T === Float32 ? 1e-6 : 1e-12

    @test metrics["finite_loss"]
    @test metrics["finite_gradients"]

    @test isapprox(
        metrics["loss"],
        reference_loss;
            atol=tolerance,
            rtol=tolerance
    )

    @test metrics["maximum_gradient_error"] <= tolerance

    @test metrics["maximum_conservation_error"] <= tolerance

end


# ==================================================
# Terminal reporting
# ==================================================

function print_metrics(name, metrics)

    @printf(
    "  %-13s %12.3f μs  %12d B  %5d allocs\n",
    name,
    metrics["median_ns"] / 1000,
    metrics["allocated_bytes"],
    metrics["allocations"]
    )

end


function print_accuracy(name, metrics)

    @printf(
    "  %-13s loss error=%10.3e  grad error=%10.3e  sum error=%10.3e\n",
    name,
    metrics["absolute_loss_error"],
    metrics["maximum_gradient_error"],
    metrics["maximum_conservation_error"]
    )

end


# ==================================================
# Individual configuration
# ==================================================

function benchmark_configuration(T, V, B, config_id)

    rng = MersenneTwister(SEED)

    logits = randn(rng, T, V, B)

    targets = Int32.(
        rand(rng, 0:(V - 1), B)
    )

    buffered_destination = similar(logits)
    optimized_destination = similar(logits)

    original_logits = copy(logits)

    println()
    println("=" ^ 72)

    println(
        "Precision: ", T,
        " | Vocabulary: ", V,
        " | Batch: ", B
    )

    println("Elements: ", V * B)

    # ----------------------------------------------
    # High-precision numerical reference
    # ----------------------------------------------

    reference = allocating(
        Float64.(logits),
        targets
    )

    # ----------------------------------------------
    # Warm-up and numerical comparison
    # ----------------------------------------------

    allocating_result = allocating(
        logits,
        targets
    )

    buffered_loss = buffered(
        buffered_destination,
        logits,
        targets
    )

    optimized_loss = optimized(
        optimized_destination,
        logits,
        targets
    )

    allocating_accuracy = numerical_metrics(
        allocating_result.loss,
        allocating_result.logit_grads,
        reference.loss,
        reference.logit_grads
    )

    buffered_accuracy = numerical_metrics(
        buffered_loss,
        buffered_destination,
        reference.loss,
        reference.logit_grads
    )

    optimized_accuracy = numerical_metrics(
        optimized_loss,
        optimized_destination,
        reference.loss,
        reference.logit_grads
    )

    @testset "Numerical verification: $T $V x $B" begin

        verify_optimized(
            optimized_accuracy,
            T,
            reference.loss
        )

        @test logits == original_logits

    end

    println("\nNumerical accuracy:")

    print_accuracy(
        "Allocating",
        allocating_accuracy
    )

    print_accuracy(
        "Buffered",
        buffered_accuracy
    )

    print_accuracy(
        "Optimized",
        optimized_accuracy
    )

    # Release large reference arrays before timing.

    reference = nothing
    allocating_result = nothing
    original_logits = nothing

    GC.gc()

    # ----------------------------------------------
    # Construct benchmark definitions
    # ----------------------------------------------

    benchmarks = Dict(
        "allocating" => @benchmarkable(
        $allocating($logits, $targets)
        ),
        "buffered" => @benchmarkable(
        $buffered(
            $buffered_destination,
            $logits,
            $targets
        )
        ),
        "optimized" => @benchmarkable(
        $optimized(
            $optimized_destination,
            $logits,
            $targets
        )
        )
    )

    # Rotate execution order to reduce systematic
    # first-run and last-run measurement bias.

    names = ("allocating", "buffered", "optimized")

    rotation = mod(config_id - 1, 3)

    order = [
        names[mod1(i + rotation, 3)]
        for i in 1:3
    ]

    results = Dict{String, Any}()

    println("\nPerformance measurements:")

    for name in order

        GC.gc()

        trial = BenchmarkTools.run(
            benchmarks[name];
                samples=1000,
                seconds=10.0,
                evals=1
        )

        results[name] = summarize_trial(
            trial,
            V,
            B
        )

        print_metrics(
            name,
            results[name]
        )

    end

    allocating_time =
    results["allocating"]["median_ns"]

    buffered_time =
    results["buffered"]["median_ns"]

    optimized_time =
    results["optimized"]["median_ns"]

    allocating_speedup =
    allocating_time / optimized_time

    buffered_speedup =
    buffered_time / optimized_time

    @printf(
    "\nOptimized vs allocating: %.3fx\n",
    allocating_speedup
    )

    @printf(
    "Optimized vs buffered:   %.3fx\n",
    buffered_speedup
    )

    @test results["optimized"]["allocated_bytes"] == 0

    @test results["optimized"]["allocations"] == 0

    return Dict{String, Any}(
        "precision" => string(T),
        "vocabulary_size" => V,
        "batch_size" => B,
        "elements" => V * B,
        "matrix_bytes" => V * B * sizeof(T),
        "execution_order" => order,
        "performance" => results,
        "numerical_accuracy" => Dict(
            "allocating" => allocating_accuracy,
            "buffered" => buffered_accuracy,
            "optimized" => optimized_accuracy
        ),
        "speedup_vs_allocating" =>
        allocating_speedup,
        "speedup_vs_buffered" =>
        buffered_speedup
    )

end


# ==================================================
# Experiment metadata
# ==================================================

function git_revision()

    try
        return readchomp(
            `git -C $REPO_ROOT rev-parse HEAD`
        )
    catch
        return "unknown"
    end

end


function git_dirty()

    try
        return !isempty(
            readchomp(
                `git -C $REPO_ROOT status --porcelain`
            )
        )
    catch
        return true
    end

end


# ==================================================
# Main experiment
# ==================================================

function main()

    mkpath(OUTPUT_DIR)

    started_at = now()

    println("=== SYNTHERIS SOFTMAX COMPARISON 021B ===")
    println("Julia: ", VERSION)
    println("CPU: ", Sys.CPU_NAME)
    println("Architecture: ", Sys.ARCH)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads: ", BLAS.get_num_threads())
    println("BLAS vendor: ", BLAS.vendor())
    println("Random seed: ", SEED)
    println("Git revision: ", git_revision())
    println("Git dirty: ", git_dirty())

    results = Dict{String, Any}(
        "experiment_id" => "021B",
        "experiment_name" =>
        "softmax-comparison",
        "model_version" => "0.2",
        "kernel" =>
        "fused_softmax_cross_entropy!",
        "started_at" => string(started_at),
        "julia_version" => string(VERSION),
        "benchmarktools_version" =>
        string(Base.pkgversion(BenchmarkTools)),
        "cpu" => string(Sys.CPU_NAME),
        "architecture" => string(Sys.ARCH),
        "operating_system" => string(Sys.KERNEL),
        "hardware_threads" => Sys.CPU_THREADS,
        "julia_threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
        "blas_vendor" => string(BLAS.vendor()),
        "git_revision" => git_revision(),
        "git_dirty" => git_dirty(),
        "kernel_sha256" =>
        bytes2hex(sha256(read(KERNEL_SOURCE))),
        "seed" => SEED,
        "requested_samples" => 1000,
        "seconds_per_trial" => 10.0,
        "evaluations_per_sample" => 1
    )

    configurations = Dict{String, Any}[]

    @testset "Syntheris softmax comparison 021B" begin

        config_id = 0

        for T in PRECISIONS

            for (V, B) in CONFIGURATIONS

                config_id += 1

                result = benchmark_configuration(
                    T,
                    V,
                    B,
                    config_id
                )

                push!(configurations, result)

            end

        end

    end

    results["configurations"] = configurations

    results["completed_at"] = string(now())

    results["elapsed_seconds"] =
    Dates.value(now() - started_at) / 1000

    timestamp = Dates.format(
        started_at,
        "yyyymmdd-HHMMSS"
    )

    output_path = joinpath(
        OUTPUT_DIR,
        "$timestamp-softmax-comparison-021b.toml"
    )

    open(output_path, "w") do io
        TOML.print(io, results)
    end

    println()
    println("=" ^ 72)
    println("FINAL COMPARATIVE SUMMARY")
    println("=" ^ 72)

    @printf(
    "%-10s %8s %6s %12s %12s %12s %10s %10s\n",
    "Precision",
    "Vocab",
    "Batch",
    "Alloc μs",
    "Buffer μs",
    "Optim μs",
    "vs Alloc",
    "vs Buffer"
    )

    for result in configurations

        perf = result["performance"]

        @printf(
        "%-10s %8d %6d %12.3f %12.3f %12.3f %9.3fx %9.3fx\n",
        result["precision"],
        result["vocabulary_size"],
        result["batch_size"],
        perf["allocating"]["median_ns"] / 1000,
        perf["buffered"]["median_ns"] / 1000,
        perf["optimized"]["median_ns"] / 1000,
        result["speedup_vs_allocating"],
        result["speedup_vs_buffered"]
        )

    end

    println()
    println("Results saved to:")
    println(output_path)

end

main()
