
using SyntherisML
using BenchmarkTools
using Random
using Statistics
using LinearAlgebra
using Printf
using Dates
using TOML
using Test

const SML = SyntherisML

const SCATTER_CONFIGS = (
(65, 32, 8, 32),
(65, 32, 8, 256),
(4096, 32, 8, 256),
(32768, 32, 8, 256),
(32768, 128, 8, 256),
(65536, 256, 8, 256)
)

function embedding_trial_record(name, trial)

    med = median(trial)

    return Dict{String, Any}(
        "implementation" => name,
        "median_ns" => Float64(med.time),
        "minimum_ns" => Float64(minimum(trial).time),
        "p95_ns" => Float64(quantile(trial.times, 0.95)),
        "memory_bytes" => med.memory,
        "allocations" => med.allocs,
        "samples" => length(trial.times)
    )
end

function save_embedding_benchmark(
experiment, name, slug, results, started
)

    directory = normpath(
        joinpath(
            @__DIR__, "..",
            "performance", "kernel_history"
        )
    )

    mkpath(directory)

    record = Dict{String, Any}(
        "experiment" => experiment,
        "name" => name,
        "model_version" => "0.2",
        "timestamp" => string(now(UTC)),
        "julia_version" => string(VERSION),
        "benchmarktools_version" =>
        string(Base.pkgversion(BenchmarkTools)),
        "cpu" => Sys.CPU_NAME,
        "architecture" => string(Sys.ARCH),
        "julia_threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
        "blas_config" => string(BLAS.get_config()),
        "git_revision" => readchomp(`git rev-parse HEAD`),
        "git_dirty" => !isempty(
            readchomp(`git status --porcelain`)
        ),
        "seed" => 42,
        "elapsed_seconds" => time() - started,
        "configurations" => results
    )

    timestamp = Dates.format(
        now(UTC), "yyyymmdd-HHMMSS"
    )

    path = joinpath(
        directory,
        "$timestamp-$slug-$experiment.toml"
    )

    open(path, "w") do io
        TOML.print(io, record; sorted=true)
    end

    println()
    println("EXPERIMENT $experiment COMPLETE")
    println("Elapsed: ", record["elapsed_seconds"], " seconds")
    println("Results: ", path)
end

function scatter_benchmark(
::Type{T},
V, D, C, B,
distribution
) where {T<:AbstractFloat}

    rng = MersenneTwister(42)

    upper = distribution == "uniform" ? V - 1 : min(V, 8) - 1

    X = Int32.(rand(rng, 0:upper, C, B))

    G = randn(rng, T, C * D, B)

    expected = zeros(T, V, D)

    SML.context_embedding_gradients!(
        expected, G, X
    )

    destination_vd = similar(expected)
    destination_dv = zeros(T, D, V)

    variants = [
        (false, false),
        (false, true),
        (true, false),
        (true, true)
    ]

    # Rotate experimental trial order reproducibly.
    shuffle!(rng, variants)

    trials = Dict{String, Any}[]

    z = zero(T)

    clear_trial = @benchmark fill!(
        $destination_vd, $z
    ) samples=100 seconds=3 evals=1

    clear_stats = embedding_trial_record(
        "dense_clear", clear_trial
    )

    reference_trial = @benchmark SML.context_embedding_gradients!(
        $destination_vd, $G, $X
    ) samples=100 seconds=3 evals=1

    push!(
        trials,
        embedding_trial_record(
            "production", reference_trial
        )
    )

    for (df, simd) in variants

        destination = df ? destination_dv : destination_vd

        reference = df ? transpose(expected) : expected

        layout = Val(df)
        mode = Val(simd)

        layout_name = df ? "dimension_first" : "token_first"
        mode_name = simd ? "simd" : "scalar"

        name = "$(layout_name)_$(mode_name)"

        fill!(destination, T(NaN))

        SML.scatter_context_embedding_gradients_layout!(
            destination, G, X, layout, mode
        )

        @test destination == reference

        trial = @benchmark SML.scatter_context_embedding_gradients_layout!(
            $destination, $G, $X, $layout, $mode
        ) samples=100 seconds=3 evals=1

        push!(
            trials,
            embedding_trial_record(name, trial)
        )

    end

    baseline = trials[1]["median_ns"]

    println()
    println(repeat("=", 82))
    println("$T | V=$V | D=$D | C=$C | B=$B | $distribution")
    println(repeat("=", 82))

    @printf(
    "%-28s %12s %10s %10s %10s\n",
    "Implementation",
    "Median μs",
    "Bytes",
    "Allocs",
    "Speedup"
    )

    for result in trials

        speedup = baseline / result["median_ns"]

        result["speedup_vs_production"] = speedup

        result["contributions_per_second"] =
        B * C * D * 1e9 / result["median_ns"]

        @printf(
        "%-28s %12.3f %10d %10d %9.3fx\n",
        result["implementation"],
        result["median_ns"] / 1e3,
        result["memory_bytes"],
        result["allocations"],
        speedup
        )

    end

    @printf(
    "Dense gradient clear: %.3f μs\n",
    clear_stats["median_ns"] / 1e3
    )

    zero_heap = all(trials) do result
        result["allocations"] == 0 &&
        result["memory_bytes"] == 0
    end

    return Dict{String, Any}(
        "precision" => string(T),
        "vocabulary_size" => V,
        "embedding_dim" => D,
        "context_length" => C,
        "batch_size" => B,
        "distribution" => distribution,
        "unique_tokens" => length(unique(X)),
        "gradient_storage_bytes" => V * D * sizeof(T),
        "zero_heap" => zero_heap,
        "requested_samples" => 100,
        "evals" => 1,
        "seconds_per_trial" => 3,
        "dense_clear" => clear_stats,
        "trials" => trials
    )
end

function scatter_main()

    started = time()

    println("=== SYNTHERIS EMBEDDING SCATTER-ADD 027 ===")
    println("Julia: ", VERSION)
    println("CPU: ", Sys.CPU_NAME)

    results = Dict{String, Any}[]

    @testset "Scatter-add benchmark parity" begin

        for T in (Float32, Float64)
            for config in SCATTER_CONFIGS
                for distribution in ("uniform", "hot_tokens")

                    push!(
                        results,
                        scatter_benchmark(
                            T, config..., distribution
                        )
                    )

                end
            end
        end

    end

    certified = count(r -> r["zero_heap"], results)

    println(
        "Zero Heap configurations: ",
        certified, "/", length(results)
    )

    save_embedding_benchmark(
        "027",
        "Embedding scatter-add comparison",
        "embedding-scatter",
        results,
        started
    )
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    scatter_main()
end
