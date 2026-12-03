
using SyntherisML
using BenchmarkTools
using LinearAlgebra
using Random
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

const PRECISIONS = (Float32, Float64)
const CAPACITIES = (32, 256)
const SAMPLES = 100
const SEED = 42

function fixture(::Type{T}, capacity) where {T<:AbstractFloat}
    rng = MersenneTwister(SEED)

    params = (
    T(0.05) .* randn(rng, T, V, D),
    T(0.05) .* randn(rng, T, F, C * D),
    zeros(T, F),
    T(0.05) .* randn(rng, T, V, F),
    zeros(T, V)
    )

    N = capacity * 4 + 7

    X = Int32.(rand(rng, 0:(V - 1), C, N))
    y = Int32.(rand(rng, 0:(V - 1), N))

    w = SML.ContextWorkspace(
        T, V, C, D, F, capacity
    )

    return w, params, X, y
end

function trial_statistics(trial)
    med = median(trial)

    return Dict(
        "samples" => length(trial.times),
        "minimum_ns" => Float64(minimum(trial).time),
        "median_ns" => Float64(med.time),
        "p95_ns" => Float64(quantile(trial.times, 0.95)),
        "memory_bytes" => med.memory,
        "allocations" => med.allocs
    )
end

function workspace_gradients(w)
    return (
    w.embedding_grads,
    w.hidden_weight_grads,
    w.hidden_bias_grads,
    w.output_weight_grads,
    w.output_bias_grads
    )
end

function reference_gradients(grads)
    return (
    grads.embedding_grads,
    grads.hidden_weight_grads,
    grads.hidden_bias_grads,
    grads.output_weight_grads,
    grads.output_bias_grads
    )
end

function verify_parity(w, params, X, y)
    T = eltype(params[1])

    tolerance = T === Float32 ? 5e-6 : 1e-12

    originals = deepcopy(params)
    original_X = copy(X)
    original_y = copy(y)

    reference = SML.context_backward(
        params..., X, y
    )

    loss = SML.context_backward!(
        w, params..., X, y
    )

    expected = reference_gradients(reference)
    actual = workspace_gradients(w)

    @test isapprox(
        loss, reference.loss;
            atol=tolerance, rtol=tolerance
    )

    maximum_error = 0.0

    for i in eachindex(actual)
        @test isapprox(
            actual[i], expected[i];
                atol=tolerance, rtol=tolerance
        )

        error = maximum(abs.(actual[i] .- expected[i]))

        maximum_error = max(
            maximum_error,
            Float64(error)
        )
    end

    @test params == originals

    p_reference = deepcopy(params)
    p_workspace = deepcopy(params)

    reference_loss = SML.context_train_step!(
        p_reference..., X, y, T(0.1)
    )

    workspace_loss = SML.context_train_step!(
        w, p_workspace..., X, y, T(0.1)
    )

    @test isapprox(
        reference_loss, workspace_loss;
            atol=tolerance, rtol=tolerance
    )

    for i in eachindex(params)
        @test isapprox(
            p_reference[i], p_workspace[i];
                atol=tolerance, rtol=tolerance
        )
    end

    @test X == original_X
    @test y == original_y

    return Dict(
        "loss_absolute_error" =>
        abs(Float64(loss - reference.loss)),
        "maximum_gradient_absolute_error" =>
        maximum_error
    )
end

# Include batch-view construction in the
# measured operation, rather than benchmarking
# only previously constructed views.

function backward_from_dataset!(
w, params, X, y, indices
)
    batch_X = @view X[:, indices]
    batch_y = @view y[indices]

    return SML.context_backward!(
        w, params..., batch_X, batch_y
    )
end

function train_from_dataset!(
w, params, X, y, indices, η
)
    batch_X = @view X[:, indices]
    batch_y = @view y[indices]

    return SML.context_train_step!(
        w, params..., batch_X, batch_y, η
    )
end

function print_case(name, T, capacity, B, backward, training)
    @printf(
    "%-22s %-8s %5d %5d %11.3f %8d %8d %11.3f %8d %8d\n",
    name,
    string(T),
    capacity,
    B,
    backward["median_ns"] / 1e3,
    backward["memory_bytes"],
    backward["allocations"],
    training["median_ns"] / 1e3,
    training["memory_bytes"],
    training["allocations"]
    )
end

function certify_case(name, w, params, X, y)
    T = eltype(params[1])
    B = size(X, 2)
    η = T(0.1)

    parity = verify_parity(w, params, X, y)

    SML.context_backward!(
        w, params..., X, y
    )

    SML.context_train_step!(
        w, deepcopy(params)..., X, y, η
    )

    backward = @benchmark SML.context_backward!(
        $w, $params..., $X, $y
    ) samples=SAMPLES seconds=3 evals=1

    training = @benchmark SML.context_train_step!(
        $w, p..., $X, $y, $η
    ) setup=(p=deepcopy($params)) samples=SAMPLES seconds=3 evals=1

    backward_stats = trial_statistics(backward)
    training_stats = trial_statistics(training)

    print_case(
        name, T, w.batch_capacity, B,
        backward_stats, training_stats
    )

    zero_heap = (
    backward_stats["allocations"] == 0 &&
    backward_stats["memory_bytes"] == 0 &&
    training_stats["allocations"] == 0 &&
    training_stats["memory_bytes"] == 0
    )

    return Dict(
        "name" => name,
        "precision" => string(T),
        "capacity" => w.batch_capacity,
        "batch_size" => B,
        "context_type" => string(typeof(X)),
        "target_type" => string(typeof(y)),
        "zero_heap" => zero_heap,
        "parity" => parity,
        "backward" => backward_stats,
        "training_step" => training_stats
    )
end

function certify_dataset_case(
name, w, params, X, y, indices
)
    T = eltype(params[1])
    B = length(indices)
    η = T(0.1)

    batch_X = @view X[:, indices]
    batch_y = @view y[indices]

    parity = verify_parity(
        w, params, batch_X, batch_y
    )

    backward_from_dataset!(
        w, params, X, y, indices
    )

    train_from_dataset!(
        w, deepcopy(params), X, y, indices, η
    )

    backward = @benchmark backward_from_dataset!(
        $w, $params, $X, $y, $indices
    ) samples=SAMPLES seconds=3 evals=1

    training = @benchmark train_from_dataset!(
        $w, p, $X, $y, $indices, $η
    ) setup=(p=deepcopy($params)) samples=SAMPLES seconds=3 evals=1

    backward_stats = trial_statistics(backward)
    training_stats = trial_statistics(training)

    print_case(
        name, T, w.batch_capacity, B,
        backward_stats, training_stats
    )

    zero_heap = (
    backward_stats["allocations"] == 0 &&
    backward_stats["memory_bytes"] == 0 &&
    training_stats["allocations"] == 0 &&
    training_stats["memory_bytes"] == 0
    )

    return Dict(
        "name" => name,
        "precision" => string(T),
        "capacity" => w.batch_capacity,
        "batch_size" => B,
        "index_type" => string(typeof(indices)),
        "includes_view_construction" => true,
        "zero_heap" => zero_heap,
        "parity" => parity,
        "backward" => backward_stats,
        "training_step" => training_stats
    )
end

function certify_configuration(::Type{T}, capacity) where {T}
    w, params, X, y = fixture(T, capacity)

    rng = MersenneTwister(2726)
    order = randperm(rng, size(X, 2))

    results = Dict{String, Any}[]

    # Includes singleton batches and incomplete
    # final batches using the same workspace.

    for B in (capacity, capacity - 1, 7, 1)
        dense_X = X[:, 1:B]
        dense_y = y[1:B]

        push!(
            results,
            certify_case(
                "dense",
                w, params, dense_X, dense_y
            )
        )

        contiguous = 2:(B + 1)

        push!(
            results,
            certify_dataset_case(
                "contiguous_view",
                w, params, X, y, contiguous
            )
        )

        shuffled = @view order[1:B]

        push!(
            results,
            certify_dataset_case(
                "shuffled_view",
                w, params, X, y, shuffled
            )
        )
    end

    return results
end

# ==========================================================
# Complete multi-epoch benchmark
# ==========================================================

function benchmark_multi_epoch(
::Type{T}, capacity, should_shuffle;
N=4103,
epochs=3
) where {T<:AbstractFloat}

    w, params, _, _ = fixture(T, capacity)

    rng = MersenneTwister(2725)

    X = Int32.(rand(rng, 0:(V - 1), C, N))
    y = Int32.(rand(rng, 0:(V - 1), N))

    η = T(0.1)

    tolerance = T === Float32 ? 5e-6 : 1e-12

    p_reference = deepcopy(params)
    p_workspace = deepcopy(params)

    reference_history = SML.context_train!(
        p_reference..., X, y;
            epochs=epochs,
            batch_size=capacity,
            learning_rate=η,
            shuffle=should_shuffle,
            rng=MersenneTwister(SEED)
    )

    workspace_history = SML.context_train!(
        w, p_workspace..., X, y;
            epochs=epochs,
            batch_size=capacity,
            learning_rate=η,
            shuffle=should_shuffle,
            rng=MersenneTwister(SEED)
    )

    @test isapprox(
        reference_history,
        workspace_history;
            atol=tolerance, rtol=tolerance
    )

    for i in eachindex(params)
        @test isapprox(
            p_reference[i],
            p_workspace[i];
                atol=tolerance, rtol=tolerance
        )
    end

    reference = @benchmark SML.context_train!(
        p..., $X, $y;
            epochs=$epochs,
            batch_size=$capacity,
            learning_rate=$η,
            shuffle=$should_shuffle,
            rng=r
    ) setup=(
    p=deepcopy($params);
    r=MersenneTwister(SEED)
    ) samples=10 seconds=5 evals=1

    optimized = @benchmark SML.context_train!(
        $w, p..., $X, $y;
            epochs=$epochs,
            batch_size=$capacity,
            learning_rate=$η,
            shuffle=$should_shuffle,
            rng=r
    ) setup=(
    p=deepcopy($params);
    r=MersenneTwister(SEED)
    ) samples=10 seconds=5 evals=1

    ref = trial_statistics(reference)
    opt = trial_statistics(optimized)

    updates = epochs * cld(N, capacity)
    examples = N * epochs

    speedup = ref["median_ns"] / opt["median_ns"]

    bytes_removed = ref["memory_bytes"] - opt["memory_bytes"]

    memory_reduction = ref["memory_bytes"] == 0 ? 0.0 : (
    100 * bytes_removed / ref["memory_bytes"]
    )

    println()
    println(repeat("=", 72))
    println("Multi-epoch | $T | B=$capacity | Shuffle=$should_shuffle")
    println(repeat("=", 72))

    @printf(
    "%-26s %18s %18s\n",
    "Metric", "Allocating", "Workspace"
    )

    @printf(
    "%-26s %18.3f %18.3f\n",
    "Median (ms)",
    ref["median_ns"] / 1e6,
    opt["median_ns"] / 1e6
    )

    @printf(
    "%-26s %18.3f %18.3f\n",
    "P95 (ms)",
    ref["p95_ns"] / 1e6,
    opt["p95_ns"] / 1e6
    )

    @printf(
    "%-26s %18d %18d\n",
    "Allocated bytes",
    ref["memory_bytes"],
    opt["memory_bytes"]
    )

    @printf(
    "%-26s %18d %18d\n",
    "Allocations",
    ref["allocations"],
    opt["allocations"]
    )

    @printf(
    "%-26s %18.2f %18.2f\n",
    "Examples/second",
    examples * 1e9 / ref["median_ns"],
    examples * 1e9 / opt["median_ns"]
    )

    @printf("Speedup: %.3fx\n", speedup)
    @printf("Memory reduction: %.4f%%\n", memory_reduction)

    @printf(
    "Workspace bytes/update (amortized): %.2f\n",
    opt["memory_bytes"] / updates
    )

    return Dict(
        "precision" => string(T),
        "batch_size" => capacity,
        "shuffle" => should_shuffle,
        "examples" => N,
        "epochs" => epochs,
        "total_updates" => updates,
        "final_batch_size" => mod(N, capacity),
        "reference_history" => Float64.(reference_history),
        "workspace_history" => Float64.(workspace_history),
        "reference" => ref,
        "workspace" => opt,
        "speedup" => speedup,
        "memory_reduction_percent" => memory_reduction,
        "workspace_amortized_bytes_per_update" =>
        opt["memory_bytes"] / updates,
        "reference_examples_per_second" =>
        examples * 1e9 / ref["median_ns"],
        "workspace_examples_per_second" =>
        examples * 1e9 / opt["median_ns"]
    )
end

function git_information()
    try
        return Dict(
            "revision" => readchomp(`git rev-parse HEAD`),
            "dirty" => !isempty(
                readchomp(`git status --porcelain`)
            )
        )
    catch
        return Dict("revision" => "unknown")
    end
end

function main()
    started = time()

    println("=== SYNTHERIS ZERO HEAP CERTIFICATION 025 ===")
    println("Julia: ", VERSION)
    println("CPU: ", Sys.CPU_NAME)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads: ", BLAS.get_num_threads())
    println("BLAS config: ", BLAS.get_config())

    cases = Dict{String, Any}[]
    epoch_results = Dict{String, Any}[]

    println()
    println("Single-step allocation certification")
    println("BW = backward; TR = complete training step")

    @printf(
    "%-22s %-8s %5s %5s %11s %8s %8s %11s %8s %8s\n",
    "Case", "Type", "Cap", "B",
    "BW μs", "BW bytes", "BW alloc",
    "TR μs", "TR bytes", "TR alloc"
    )

    @testset "Experiment 025 numerical certification" begin
        for T in PRECISIONS
            for capacity in CAPACITIES
                append!(
                    cases,
                    certify_configuration(T, capacity)
                )
            end
        end

        for T in PRECISIONS
            for should_shuffle in (false, true)
                push!(
                    epoch_results,
                    benchmark_multi_epoch(
                        T, 256, should_shuffle
                    )
                )
            end
        end
    end

    certified = count(
        result -> result["zero_heap"],
        cases
    )

    println()
    println(repeat("=", 72))
    println("ZERO HEAP CERTIFICATION SUMMARY")
    println(repeat("=", 72))

    println("Certified cases: ", certified, "/", length(cases))

    for T in PRECISIONS
        selected = filter(
            r -> r["precision"] == string(T),
            cases
        )

        passed = count(
            r -> r["zero_heap"],
            selected
        )

        println(
            "$T certification: ",
            passed, "/", length(selected)
        )
    end

    failures = filter(
        r -> !r["zero_heap"],
        cases
    )

    if isempty(failures)
        println("ALL SINGLE-STEP CASES ARE ZERO HEAP")
    else
        println("Remaining allocation cases:")

        for result in failures
            println(
                "  ", result["precision"],
                " | ", result["name"],
                " | Capacity=", result["capacity"],
                " | B=", result["batch_size"],
                " | Backward=", result["backward"]["allocations"],
                " | Training=", result["training_step"]["allocations"]
            )
        end
    end

    results = Dict{String, Any}(
        "experiment" => "025",
        "name" => "Zero Heap Certification",
        "model_version" => "0.2",
        "timestamp" => string(now(UTC)),
        "environment" => Dict(
            "julia_version" => string(VERSION),
            "benchmarktools_version" =>
            string(Base.pkgversion(BenchmarkTools)),
            "cpu" => Sys.CPU_NAME,
            "architecture" => string(Sys.ARCH),
            "julia_threads" => Threads.nthreads(),
            "blas_threads" => BLAS.get_num_threads(),
            "blas_config" => string(BLAS.get_config())
        ),
        "git" => git_information(),
        "settings" => Dict(
            "seed" => SEED,
            "requested_samples" => SAMPLES,
            "evals" => 1
        ),
        "certification" => Dict(
            "total_cases" => length(cases),
            "certified_cases" => certified,
            "all_zero_heap" => certified == length(cases)
        ),
        "single_step_cases" => cases,
        "multi_epoch" => epoch_results,
        "elapsed_seconds" => time() - started
    )

    directory = normpath(
        joinpath(
            @__DIR__,
            "..",
            "performance",
            "kernel_history"
        )
    )

    mkpath(directory)

    timestamp = Dates.format(
        now(UTC),
        "yyyymmdd-HHMMSS"
    )

    path = joinpath(
        directory,
        "$timestamp-zero-heap-certification-025.toml"
    )

    open(path, "w") do io
        TOML.print(io, results; sorted=true)
    end

    println()
    println("EXPERIMENT 025 COMPLETE")

    @printf(
    "Elapsed: %.3f seconds\n",
    results["elapsed_seconds"]
    )

    println("Results: ", path)
end

main()
