
using SyntherisML
using BenchmarkTools
using Random
using LinearAlgebra
using Statistics
using Printf
using Dates
using TOML
using Test

const SML = SyntherisML

const V = 65
const C = 8
const D = 32
const F = 128

const BATCH_SIZES = (32, 256)
const PRECISIONS = (Float32, Float64)

const SAMPLES = 100
const SECONDS = 3

function make_fixture(
::Type{T}, B::Integer
) where {T<:AbstractFloat}

    rng = MersenneTwister(42)

    params = (
    T(0.05) .* randn(rng, T, V, D),
    T(0.05) .* randn(rng, T, F, C * D),
    zeros(T, F),
    T(0.05) .* randn(rng, T, V, F),
    zeros(T, V)
    )

    X = Int32.(
        rand(rng, 0:(V - 1), C, B)
    )

    y = Int32.(
        rand(rng, 0:(V - 1), B)
    )

    workspace = SML.ContextWorkspace(
        T, V, C, D, F, B
    )

    return workspace, params, X, y

end

function trial_statistics(trial)

    med = median(trial)
    best = minimum(trial)

    return Dict(
        "samples" => length(trial.times),
        "minimum_ns" => Float64(best.time),
        "median_ns" => Float64(med.time),
        "p95_ns" => Float64(
            quantile(trial.times, 0.95)
        ),
        "memory_bytes" => med.memory,
        "allocations" => med.allocs
    )

end

function print_comparison(
title,
reference,
optimized,
examples
)

    ref_time = reference["median_ns"]
    opt_time = optimized["median_ns"]

    speedup = ref_time / opt_time

    ref_bytes = reference["memory_bytes"]
    opt_bytes = optimized["memory_bytes"]

    ref_allocs = reference["allocations"]
    opt_allocs = optimized["allocations"]

    time_reduction = 100 * (
    1 - opt_time / ref_time
    )

    memory_reduction = ref_bytes == 0 ? 0.0 : (
    100 * (1 - opt_bytes / ref_bytes)
    )

    println()
    println(title)
    println(repeat("-", 65))

    @printf(
    "%-25s %17s %17s\n",
    "Metric", "Allocating", "Workspace"
    )

    @printf(
    "%-25s %17.3f %17.3f\n",
    "Median (μs)",
    ref_time / 1e3,
    opt_time / 1e3
    )

    @printf(
    "%-25s %17.3f %17.3f\n",
    "P95 (μs)",
    reference["p95_ns"] / 1e3,
    optimized["p95_ns"] / 1e3
    )

    @printf(
    "%-25s %17d %17d\n",
    "Allocated bytes",
    ref_bytes,
    opt_bytes
    )

    @printf(
    "%-25s %17d %17d\n",
    "Allocations",
    ref_allocs,
    opt_allocs
    )

    @printf(
    "%-25s %17.2f %17.2f\n",
    "Examples/second",
    examples * 1e9 / ref_time,
    examples * 1e9 / opt_time
    )

    @printf("Speedup:          %.3fx\n", speedup)
    @printf("Time reduction:   %.2f%%\n", time_reduction)
    @printf("Memory reduction: %.2f%%\n", memory_reduction)

    return Dict(
        "speedup" => speedup,
        "time_reduction_percent" => time_reduction,
        "memory_reduction_percent" => memory_reduction,
        "bytes_eliminated" => ref_bytes - opt_bytes,
        "allocations_eliminated" => ref_allocs - opt_allocs,
        "reference_examples_per_second" =>
        examples * 1e9 / ref_time,
        "workspace_examples_per_second" =>
        examples * 1e9 / opt_time
    )

end

function verify_parity(w, params, X, y)

    T = eltype(params[1])

    tolerance = T === Float32 ? 5e-6 : 1e-12

    reference = SML.context_backward(
        params..., X, y
    )

    loss = SML.context_backward!(
        w, params..., X, y
    )

    expected = (
    reference.embedding_grads,
    reference.hidden_weight_grads,
    reference.hidden_bias_grads,
    reference.output_weight_grads,
    reference.output_bias_grads
    )

    actual = (
    w.embedding_grads,
    w.hidden_weight_grads,
    w.hidden_bias_grads,
    w.output_weight_grads,
    w.output_bias_grads
    )

    @test isapprox(
        loss, reference.loss;
            atol=tolerance, rtol=tolerance
    )

    errors = Float64[]

    for i in eachindex(actual)

        @test isapprox(
            actual[i], expected[i];
                atol=tolerance, rtol=tolerance
        )

        push!(
            errors,
            maximum(abs.(actual[i] .- expected[i]))
        )

    end

    reference_params = deepcopy(params)
    workspace_params = deepcopy(params)

    reference_loss = SML.context_train_step!(
        reference_params..., X, y, T(0.1)
    )

    workspace_loss = SML.context_train_step!(
        w, workspace_params..., X, y, T(0.1)
    )

    @test isapprox(
        reference_loss, workspace_loss;
            atol=tolerance, rtol=tolerance
    )

    for i in eachindex(params)

        @test isapprox(
            reference_params[i],
            workspace_params[i];
                atol=tolerance, rtol=tolerance
        )

    end

    return Dict(
        "loss_absolute_error" =>
        abs(Float64(loss - reference.loss)),
        "maximum_gradient_absolute_error" =>
        maximum(errors),
        "gradient_absolute_errors" => errors
    )

end

function benchmark_configuration(
::Type{T}, B::Integer
) where {T<:AbstractFloat}

    w, params, X, y = make_fixture(T, B)

    η = T(0.1)

    println()
    println(repeat("=", 70))
    println("Precision: $T | Batch size: $B")
    println(repeat("=", 70))

    parity = verify_parity(w, params, X, y)

    # Explicit warmup.

    SML.context_backward(params..., X, y)

    SML.context_backward!(
        w, params..., X, y
    )

    SML.context_train_step!(
        deepcopy(params)..., X, y, η
    )

    SML.context_train_step!(
        w, deepcopy(params)..., X, y, η
    )

    # Backpropagation benchmarks.

    backward_reference = @benchmark SML.context_backward(
        $params..., $X, $y
    ) samples=SAMPLES seconds=SECONDS evals=1

    backward_workspace = @benchmark SML.context_backward!(
        $w, $params..., $X, $y
    ) samples=SAMPLES seconds=SECONDS evals=1

    # Training-step benchmarks.
    #
    # Parameter copies are created in setup, outside
    # the measured region. Each sample begins with
    # identical model parameters.

    train_reference = @benchmark SML.context_train_step!(
        p..., $X, $y, $η
    ) setup=(p=deepcopy($params)) samples=SAMPLES seconds=SECONDS evals=1

    train_workspace = @benchmark SML.context_train_step!(
        $w, p..., $X, $y, $η
    ) setup=(p=deepcopy($params)) samples=SAMPLES seconds=SECONDS evals=1

    backward_ref_stats = trial_statistics(
        backward_reference
    )

    backward_ws_stats = trial_statistics(
        backward_workspace
    )

    train_ref_stats = trial_statistics(
        train_reference
    )

    train_ws_stats = trial_statistics(
        train_workspace
    )

    backward_comparison = print_comparison(
        "Backward pass",
        backward_ref_stats,
        backward_ws_stats,
        B
    )

    train_comparison = print_comparison(
        "Training step",
        train_ref_stats,
        train_ws_stats,
        B
    )

    workspace_bytes = SML.workspace_buffer_bytes(w)

    parameter_bytes = sum(
        length, params
    ) * sizeof(T)

    println()
    println("Persistent memory:")

    @printf(
    "Parameters: %.3f KiB\n",
    parameter_bytes / 1024
    )

    @printf(
    "Workspace:  %.3f KiB\n",
    workspace_bytes / 1024
    )

    @printf(
    "Combined:   %.3f KiB\n",
    (parameter_bytes + workspace_bytes) / 1024
    )

    @printf(
    "Max gradient error: %.8e\n",
    parity["maximum_gradient_absolute_error"]
    )

    return Dict(
        "precision" => string(T),
        "batch_size" => B,
        "parameter_bytes" => parameter_bytes,
        "workspace_bytes" => workspace_bytes,
        "workspace_summary_bytes" => Base.summarysize(w),
        "parity" => parity,
        "backward" => Dict(
            "reference" => backward_ref_stats,
            "workspace" => backward_ws_stats,
            "comparison" => backward_comparison
        ),
        "training_step" => Dict(
            "reference" => train_ref_stats,
            "workspace" => train_ws_stats,
            "comparison" => train_comparison
        )
    )

end

function benchmark_multi_epoch()

    println()
    println(repeat("=", 70))
    println("Multi-epoch training benchmark")
    println(repeat("=", 70))

    T = Float32

    capacity = 256
    examples = 4103
    epochs = 3

    w, params, _, _ = make_fixture(T, capacity)

    rng = MersenneTwister(2725)

    X = Int32.(
        rand(rng, 0:(V - 1), C, examples)
    )

    y = Int32.(
        rand(rng, 0:(V - 1), examples)
    )

    η = T(0.1)

    reference_params = deepcopy(params)
    workspace_params = deepcopy(params)

    reference_history = SML.context_train!(
        reference_params..., X, y;
            epochs=epochs,
            batch_size=capacity,
            learning_rate=η,
            shuffle=true,
            rng=MersenneTwister(42)
    )

    workspace_history = SML.context_train!(
        w, workspace_params..., X, y;
            epochs=epochs,
            batch_size=capacity,
            learning_rate=η,
            shuffle=true,
            rng=MersenneTwister(42)
    )

    @test isapprox(
        reference_history, workspace_history;
            atol=5e-6, rtol=5e-6
    )

    for i in eachindex(params)

        @test isapprox(
            reference_params[i],
            workspace_params[i];
                atol=5e-6, rtol=5e-6
        )

    end

    reference = @benchmark SML.context_train!(
        p..., $X, $y;
            epochs=$epochs,
            batch_size=$capacity,
            learning_rate=$η,
            shuffle=true,
            rng=r
    ) setup=(
    p=deepcopy($params);
    r=MersenneTwister(42)
    ) samples=10 seconds=5 evals=1

    optimized = @benchmark SML.context_train!(
        $w, p..., $X, $y;
            epochs=$epochs,
            batch_size=$capacity,
            learning_rate=$η,
            shuffle=true,
            rng=r
    ) setup=(
    p=deepcopy($params);
    r=MersenneTwister(42)
    ) samples=10 seconds=5 evals=1

    ref_stats = trial_statistics(reference)
    opt_stats = trial_statistics(optimized)

    comparison = print_comparison(
        "Complete multi-epoch training",
        ref_stats,
        opt_stats,
        examples * epochs
    )

    return Dict(
        "precision" => string(T),
        "examples" => examples,
        "epochs" => epochs,
        "batch_size" => capacity,
        "final_batch_size" => mod(examples, capacity),
        "updates_per_epoch" => cld(examples, capacity),
        "total_updates" =>
        epochs * cld(examples, capacity),
        "reference_history" =>
        Float64.(reference_history),
        "workspace_history" =>
        Float64.(workspace_history),
        "reference" => ref_stats,
        "workspace" => opt_stats,
        "comparison" => comparison
    )

end

function git_information()

    try

        revision = readchomp(`git rev-parse HEAD`)

        dirty = !isempty(
            readchomp(`git status --porcelain`)
        )

        return Dict(
            "revision" => revision,
            "dirty" => dirty
        )

    catch

        return Dict(
            "revision" => "unknown",
            "dirty" => "unknown"
        )

    end

end

function main()

    started = time()

    println("=== SYNTHERIS WORKSPACE BENCHMARK 023 ===")

    println("Julia: ", VERSION)
    println("CPU: ", Sys.CPU_NAME)
    println("Architecture: ", Sys.ARCH)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads: ", BLAS.get_num_threads())
    println("BLAS config: ", BLAS.get_config())

    results = Dict{String, Any}(
        "experiment" => "023",
        "name" => "Context workspace optimization",
        "model_version" => "0.2",
        "timestamp" => string(now(UTC)),
        "environment" => Dict(
            "julia_version" => string(VERSION),
            "benchmarktools_version" =>
            string(Base.pkgversion(BenchmarkTools)),
            "cpu" => Sys.CPU_NAME,
            "architecture" => string(Sys.ARCH),
            "kernel" => string(Sys.KERNEL),
            "julia_threads" => Threads.nthreads(),
            "blas_threads" => BLAS.get_num_threads(),
            "blas_config" => string(BLAS.get_config())
        ),
        "architecture" => Dict(
            "vocabulary_size" => V,
            "context_length" => C,
            "embedding_dimension" => D,
            "hidden_units" => F,
            "trainable_parameters" =>
            V * D + F * C * D + F + V * F + V
        ),
        "git" => git_information(),
        "benchmark_settings" => Dict(
            "requested_samples" => SAMPLES,
            "seconds_per_trial" => SECONDS,
            "evaluations_per_sample" => 1,
            "seed" => 42
        )
    )

    configurations = Dict{String, Any}[]

    @testset "Experiment 023 numerical parity" begin

        for T in PRECISIONS
            for B in BATCH_SIZES

                result = benchmark_configuration(T, B)

                push!(configurations, result)

            end
        end

        results["multi_epoch"] = benchmark_multi_epoch()

    end

    results["configurations"] = configurations

    results["elapsed_seconds"] = time() - started

    history_directory = normpath(
        joinpath(
            @__DIR__,
            "..",
            "performance",
            "kernel_history"
        )
    )

    mkpath(history_directory)

    timestamp = Dates.format(
        now(UTC),
        "yyyymmdd-HHMMSS"
    )

    output_path = joinpath(
        history_directory,
        "$timestamp-context-workspace-023.toml"
    )

    open(output_path, "w") do io
        TOML.print(io, results; sorted=true)
    end

    println()
    println(repeat("=", 70))
    println("EXPERIMENT 023 COMPLETE")
    println(repeat("=", 70))

    @printf(
    "Elapsed: %.3f seconds\n",
    results["elapsed_seconds"]
    )

    println("Results saved to:")
    println(output_path)

end

main()
