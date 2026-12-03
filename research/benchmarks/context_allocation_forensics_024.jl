
using SyntherisML
using BenchmarkTools
using Random
using LinearAlgebra
using Statistics
using Printf
using Profile
using InteractiveUtils
using Dates
using TOML
using Test

const SML = SyntherisML

const V = 65
const C = 8
const D = 32
const F = 128

const SAMPLES = 100
const SECONDS = 2

const PROFILE_REPETITIONS = 10

const THREAD_COUNTS = (1, 2, 4, 8, 10, 20)

function fixture(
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

    w = SML.ContextWorkspace(
        T, V, C, D, F, B
    )

    return w, params, X, y

end

function trial_statistics(trial)

    med = median(trial)

    return Dict(
        "samples" => length(trial.times),
        "median_ns" => Float64(med.time),
        "minimum_ns" => Float64(minimum(trial).time),
        "p95_ns" => Float64(
            quantile(trial.times, 0.95)
        ),
        "memory_bytes" => med.memory,
        "allocations" => med.allocs
    )

end

function measure_operation(name, operation::O) where {O}

    # Compile and warm up before measuring.
    operation()
    operation()

    trial = @benchmark $operation() samples=SAMPLES seconds=SECONDS evals=1

    stats = trial_statistics(trial)

    @printf(
    "%-36s %12.3f %10d %10d\n",
    name,
    stats["median_ns"] / 1e3,
    stats["memory_bytes"],
    stats["allocations"]
    )

    return stats

end

# ==========================================================
# EXPERIMENT 024A
# Isolate individual computational primitives.
# ==========================================================

function benchmark_primitives(B::Integer)

    T = Float32

    w, params, X, y = fixture(T, B)

    E, W1, b1, W2, b2 = params

    η = T(0.1)

    H = @view w.context_features[:, 1:B]
    Q = @view w.hidden_representations[:, 1:B]
    Z = @view w.logits[:, 1:B]
    G = @view w.logit_grads[:, 1:B]
    Δ = @view w.hidden_grads[:, 1:B]
    dH = @view w.context_grads[:, 1:B]

    # Initialize all computational buffers.

    SML.context_backward!(
        w, params..., X, y
    )

    grads = (
    embedding_grads = w.embedding_grads,
    hidden_weight_grads = w.hidden_weight_grads,
    hidden_bias_grads = w.hidden_bias_grads,
    output_weight_grads = w.output_weight_grads,
    output_bias_grads = w.output_bias_grads
    )

    println()
    println(repeat("=", 78))
    println("024A: Primitive allocation analysis | B=$B")
    println(repeat("=", 78))

    @printf(
    "%-36s %12s %10s %10s\n",
    "Operation",
    "Median μs",
    "Bytes",
    "Allocs"
    )

    results = Dict{String, Any}()

    operations = (
    (
    "embedding_gather",
    () -> SML.gather_context_embeddings!(
        H, E, X
    )
    ),
    (
    "hidden_activations",
    () -> SML.context_hidden_activations!(
        Q, H, W1, b1
    )
    ),
    (
    "output_logits",
    () -> SML.context_output_logits!(
        Z, Q, W2, b2
    )
    ),
    (
    "fused_softmax",
    () -> SML.fused_softmax_cross_entropy!(
        G, Z, y
    )
    ),
    (
    "hidden_gradients",
    () -> SML.context_hidden_gradients!(
        Δ, Q, W2, G
    )
    ),
    (
    "hidden_parameter_gradients",
    () -> SML.context_hidden_parameter_gradients!(
        w.hidden_weight_grads,
        w.hidden_bias_grads,
        dH,
        H,
        W1,
        Δ
    )
    ),
    (
    "embedding_gradients",
    () -> SML.context_embedding_gradients!(
        w.embedding_grads,
        dH,
        X
    )
    ),
    (
    "output_parameter_gradients",
    () -> SML.context_output_parameter_gradients!(
        w.output_weight_grads,
        w.output_bias_grads,
        Q,
        G
    )
    )
    )

    primitive_allocations = 0
    primitive_bytes = 0

    for (name, operation) in operations

        stats = measure_operation(name, operation)

        results[name] = stats

        primitive_allocations += stats["allocations"]
        primitive_bytes += stats["memory_bytes"]

    end

    # Complete backward orchestration.

    backward_stats = measure_operation(
        "complete_backward",
        () -> SML.context_backward!(
            w, params..., X, y
        )
    )

    results["complete_backward"] = backward_stats

    # Parameter update.
    #
    # Reset parameters for each measured sample.

    update_trial = @benchmark SML.context_update!(
        p..., $grads, $η
    ) setup=(p=deepcopy($params)) samples=SAMPLES seconds=SECONDS evals=1

    update_stats = trial_statistics(update_trial)

    results["parameter_update"] = update_stats

    @printf(
    "%-36s %12.3f %10d %10d\n",
    "parameter_update",
    update_stats["median_ns"] / 1e3,
    update_stats["memory_bytes"],
    update_stats["allocations"]
    )

    # Full training step.

    training_trial = @benchmark SML.context_train_step!(
        $w, p..., $X, $y, $η
    ) setup=(p=deepcopy($params)) samples=SAMPLES seconds=SECONDS evals=1

    training_stats = trial_statistics(training_trial)

    results["complete_training_step"] = training_stats

    @printf(
    "%-36s %12.3f %10d %10d\n",
    "complete_training_step",
    training_stats["median_ns"] / 1e3,
    training_stats["memory_bytes"],
    training_stats["allocations"]
    )

    # Compare isolated operations against orchestration.

    allocation_difference =
    backward_stats["allocations"] -
    primitive_allocations

    byte_difference =
    backward_stats["memory_bytes"] -
    primitive_bytes

    println()
    println("Primitive allocation totals:")
    println("Allocations: ", primitive_allocations)
    println("Bytes:       ", primitive_bytes)

    println()
    println("Complete backward minus isolated primitives:")
    println("Allocations: ", allocation_difference)
    println("Bytes:       ", byte_difference)

    results["primitive_totals"] = Dict(
        "allocations" => primitive_allocations,
        "memory_bytes" => primitive_bytes
    )

    results["orchestration_difference"] = Dict(
        "allocations" => allocation_difference,
        "memory_bytes" => byte_difference
    )

    return results

end

# ==========================================================
# EXPERIMENT 024B
# Exact allocation-site profiling.
# ==========================================================

function repeat_operation(
operation::O,
repetitions::Integer
) where {O}

    for _ in 1:repetitions
        operation()
    end

    return nothing

end

function allocation_source(stacktrace)

    # Find the innermost identifiable Syntheris source frame.

    for frame in stacktrace

        file = string(frame.file)

        if occursin("/SyntherisML/src/", file)

            return string(
                frame.func,
                " at ",
                basename(file),
                ":",
                frame.line
            )

        end

    end

    # Fall back to the innermost recorded frame.

    if !isempty(stacktrace)

        frame = first(stacktrace)

        return string(
            frame.func,
            " at ",
            basename(string(frame.file)),
            ":",
            frame.line
        )

    end

    return "unknown"

end

function profile_operation(
name,
operation::O;
repetitions=PROFILE_REPETITIONS,
output_directory
) where {O}

    # Warm both the operation and repetition wrapper.

    repeat_operation(operation, 2)

    GC.gc()

    Profile.Allocs.clear()

    Profile.Allocs.@profile sample_rate=1.0 repeat_operation(
        operation, repetitions
    )

    results = Profile.Allocs.fetch()

    grouped = Dict{
    Tuple{String, String},
    Tuple{Int, Int}
    }()

    total_bytes = 0

    for allocation in results.allocs

        source = allocation_source(
            allocation.stacktrace
        )

        allocation_type = string(
            allocation.type
        )

        key = (source, allocation_type)

        count, bytes = get(
            grouped, key, (0, 0)
        )

        grouped[key] = (
        count + 1,
        bytes + allocation.size
        )

        total_bytes += allocation.size

    end

    ranked = sort!(
        collect(grouped);
            by = item -> last(item)[2],
            rev = true
    )

    println()
    println(repeat("=", 78))
    println("024B: Allocation profile | $name")
    println(repeat("=", 78))

    println("Profiled calls: ", repetitions)
    println("Recorded allocations: ", length(results.allocs))
    println("Recorded bytes: ", total_bytes)

    @printf(
    "Allocations per call: %.2f\n",
    length(results.allocs) / repetitions
    )

    @printf(
    "Bytes per call: %.2f\n",
    total_bytes / repetitions
    )

    println()
    println("Top allocation sources:")

    records = Dict{String, Any}[]

    for ((source, allocation_type), (count, bytes)) in ranked

        push!(
            records,
            Dict(
                "source" => source,
                "type" => allocation_type,
                "count" => count,
                "bytes" => bytes,
                "count_per_call" => count / repetitions,
                "bytes_per_call" => bytes / repetitions
            )
        )

    end

    for record in Iterators.take(records, 15)

        println()
        println(record["source"])
        println("  Type:  ", record["type"])

        @printf(
        "  Count/call: %.2f | Bytes/call: %.2f\n",
        record["count_per_call"],
        record["bytes_per_call"]
        )

    end

    # Preserve complete stack traces for further analysis.

    output_path = joinpath(
        output_directory,
        "$name-allocation-profile.txt"
    )

    open(output_path, "w") do io

        println(io, "Operation: ", name)
        println(io, "Repetitions: ", repetitions)
        println(io, "Julia version: ", VERSION)

        for allocation in results.allocs

            println(io)
            println(io, "TYPE: ", allocation.type)
            println(io, "SIZE: ", allocation.size)

            for frame in allocation.stacktrace
                println(io, "  ", frame)
            end

        end

    end

    println()
    println("Full allocation trace: ", output_path)

    Profile.Allocs.clear()

    return Dict(
        "repetitions" => repetitions,
        "recorded_allocations" => length(results.allocs),
        "recorded_bytes" => total_bytes,
        "allocations_per_call" =>
        length(results.allocs) / repetitions,
        "bytes_per_call" =>
        total_bytes / repetitions,
        "sources" => records,
        "trace_file" => basename(output_path)
    )

end

function run_allocation_profiles(output_directory)

    w, params, X, y = fixture(Float32, 256)

    η = 0.1f0

    # Use a separate parameter tuple for each profile.

    training_params = deepcopy(params)

    backward_operation = () -> SML.context_backward!(
        w, params..., X, y
    )

    training_operation = () -> SML.context_train_step!(
        w, training_params..., X, y, η
    )

    backward = profile_operation(
        "backward",
        backward_operation;
            output_directory=output_directory
    )

    training = profile_operation(
        "training_step",
        training_operation;
            output_directory=output_directory
    )

    return Dict(
        "backward" => backward,
        "training_step" => training
    )

end

# ==========================================================
# EXPERIMENT 024C
# BLAS thread-count sensitivity.
# ==========================================================

function benchmark_blas_threads()

    original_threads = BLAS.get_num_threads()

    results = Dict{String, Any}[]

    println()
    println(repeat("=", 78))
    println("024C: BLAS thread-count sensitivity")
    println(repeat("=", 78))

    @printf(
    "%8s %8s %14s %14s %14s\n",
    "Batch",
    "Threads",
    "Backward μs",
    "Training μs",
    "Examples/s"
    )

    try

        for B in (32, 256)

            w, params, X, y = fixture(Float32, B)

            η = 0.1f0

            reference = SML.context_backward(
                params..., X, y
            )

            for requested_threads in THREAD_COUNTS

                BLAS.set_num_threads(requested_threads)

                actual_threads = BLAS.get_num_threads()

                # Rewarm after changing the BLAS
                # thread configuration.

                loss = SML.context_backward!(
                    w, params..., X, y
                )

                @test isapprox(
                    loss,
                    reference.loss;
                        atol=5e-6, rtol=5e-6
                )

                expected_gradients = (
                reference.embedding_grads,
                reference.hidden_weight_grads,
                reference.hidden_bias_grads,
                reference.output_weight_grads,
                reference.output_bias_grads
                )

                actual_gradients = (
                w.embedding_grads,
                w.hidden_weight_grads,
                w.hidden_bias_grads,
                w.output_weight_grads,
                w.output_bias_grads
                )

                for i in eachindex(actual_gradients)

                    @test isapprox(
                        actual_gradients[i],
                        expected_gradients[i];
                            atol=5e-6, rtol=5e-6
                    )

                end

                SML.context_train_step!(
                    w, deepcopy(params)..., X, y, η
                )

                backward = @benchmark SML.context_backward!(
                    $w, $params..., $X, $y
                ) samples=SAMPLES seconds=SECONDS evals=1

                training = @benchmark SML.context_train_step!(
                    $w, p..., $X, $y, $η
                ) setup=(p=deepcopy($params)) samples=SAMPLES seconds=SECONDS evals=1

                backward_stats = trial_statistics(
                    backward
                )

                training_stats = trial_statistics(
                    training
                )

                throughput =
                B * 1e9 /
                training_stats["median_ns"]

                @printf(
                "%8d %8d %14.3f %14.3f %14.2f\n",
                B,
                actual_threads,
                backward_stats["median_ns"] / 1e3,
                training_stats["median_ns"] / 1e3,
                throughput
                )

                push!(
                    results,
                    Dict(
                        "batch_size" => B,
                        "requested_threads" =>
                        requested_threads,
                        "blas_threads" => actual_threads,
                        "backward" => backward_stats,
                        "training_step" => training_stats,
                        "examples_per_second" => throughput
                    )
                )

            end

        end

    finally

        BLAS.set_num_threads(original_threads)

    end

    println()
    println("Fastest measured configuration per batch:")

    for B in (32, 256)

        candidates = filter(
            r -> r["batch_size"] == B,
            results
        )

        best = first(
            sort!(
                candidates;
                by = r -> r["training_step"]["median_ns"]
            )
        )

        @printf(
        "B=%d: %d BLAS threads | %.3f μs | %.2f examples/s\n",
        B,
        best["blas_threads"],
        best["training_step"]["median_ns"] / 1e3,
        best["examples_per_second"]
        )

    end

    return results

end

# ==========================================================
# Main experiment.
# ==========================================================

function main()

    started = time()

    timestamp = Dates.format(
        now(UTC),
        "yyyymmdd-HHMMSS"
    )

    history_directory = normpath(
        joinpath(
            @__DIR__,
            "..",
            "performance",
            "kernel_history"
        )
    )

    profile_directory = joinpath(
        history_directory,
        "$timestamp-allocation-traces-024"
    )

    mkpath(profile_directory)

    println("=== SYNTHERIS ALLOCATION FORENSICS 024 ===")
    println("Julia: ", VERSION)
    println("CPU: ", Sys.CPU_NAME)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads: ", BLAS.get_num_threads())
    println("BLAS config: ", BLAS.get_config())

    results = Dict{String, Any}(
        "experiment" => "024",
        "name" => "Context allocation forensics",
        "timestamp" => string(now(UTC)),
        "model_version" => "0.2",
        "environment" => Dict(
            "julia_version" => string(VERSION),
            "benchmarktools_version" =>
            string(Base.pkgversion(BenchmarkTools)),
            "cpu" => Sys.CPU_NAME,
            "architecture" => string(Sys.ARCH),
            "julia_threads" => Threads.nthreads(),
            "initial_blas_threads" =>
            BLAS.get_num_threads(),
            "blas_config" => string(BLAS.get_config())
        ),
        "settings" => Dict(
            "seed" => 42,
            "samples" => SAMPLES,
            "seconds_per_trial" => SECONDS,
            "evals" => 1,
            "profile_repetitions" =>
            PROFILE_REPETITIONS,
            "profile_sample_rate" => 1.0
        )
    )

    results["primitives"] = Dict(
        "batch_32" => benchmark_primitives(32),
        "batch_256" => benchmark_primitives(256)
    )

    results["allocation_profiles"] =
    run_allocation_profiles(profile_directory)

    @testset "BLAS thread configuration parity" begin

        results["blas_threads"] =
        benchmark_blas_threads()

    end

    results["elapsed_seconds"] = time() - started

    output_path = joinpath(
        history_directory,
        "$timestamp-allocation-forensics-024.toml"
    )

    open(output_path, "w") do io
        TOML.print(io, results; sorted=true)
    end

    println()
    println(repeat("=", 78))
    println("EXPERIMENT 024 COMPLETE")
    println(repeat("=", 78))

    @printf(
    "Elapsed: %.3f seconds\n",
    results["elapsed_seconds"]
    )

    println("Results: ", output_path)
    println("Stack traces: ", profile_directory)

end

main()
