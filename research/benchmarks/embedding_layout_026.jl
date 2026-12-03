
using SyntherisML
using BenchmarkTools
using Random
using Statistics
using Printf
using Dates
using TOML
using Test

const SML = SyntherisML

const CONFIGURATIONS = (
(65, 32, 8, 32),
(65, 32, 8, 256),
(4096, 32, 8, 256),
(32768, 32, 8, 256),
(32768, 128, 8, 256),
(65536, 256, 8, 256)
)

function statistics_record(trial, name, C, B)

    med = median(trial)

    return Dict(
        "implementation" => name,
        "median_ns" => Float64(med.time),
        "minimum_ns" => Float64(minimum(trial).time),
        "p95_ns" => Float64(quantile(trial.times, 0.95)),
        "memory_bytes" => med.memory,
        "allocations" => med.allocs,
        "samples" => length(trial.times),
        "embeddings_per_second" => C * B * 1e9 / med.time
    )

end

function benchmark_layout(
::Type{T}, V, D, C, B
) where {T<:AbstractFloat}

    rng = MersenneTwister(42)

    E = randn(rng, T, V, D)

    # Physically materialize the alternative layout.
    ET = permutedims(E)

    X = Int32.(
        rand(rng, 0:(V - 1), C, B)
    )

    H = zeros(T, C * D, B)
    expected = similar(H)

    SML.gather_context_embeddings!(
        expected, E, X
    )

    results = Dict{String, Any}[]

    reference = @benchmark SML.gather_context_embeddings!(
        $H, $E, $X
    ) samples=100 seconds=3 evals=1

    push!(
        results,
        statistics_record(reference, "production", C, B)
    )

    for dimension_first in (false, true)
        for use_simd in (false, true)

            source = dimension_first ? ET : E
            layout = Val(dimension_first)
            mode = Val(use_simd)

            layout_name = dimension_first ? "dimension_first" : "token_first"
            mode_name = use_simd ? "simd" : "scalar"

            name = "$(layout_name)_$(mode_name)"

            fill!(H, T(NaN))

            SML.gather_context_embeddings_layout!(
                H, source, X, layout, mode
            )

            @test H == expected

            trial = @benchmark SML.gather_context_embeddings_layout!(
                $H, $source, $X, $layout, $mode
            ) samples=100 seconds=3 evals=1

            push!(
                results,
                statistics_record(trial, name, C, B)
            )

        end
    end

    baseline = results[1]["median_ns"]

    println()
    println(repeat("=", 82))
    println("$T | V=$V | D=$D | C=$C | B=$B")
    println(repeat("=", 82))

    @printf(
    "%-27s %12s %10s %10s %10s\n",
    "Implementation",
    "Median μs",
    "Bytes",
    "Allocs",
    "Speedup"
    )

    for result in results

        speedup = baseline / result["median_ns"]

        result["speedup_vs_production"] = speedup

        @printf(
        "%-27s %12.3f %10d %10d %9.3fx\n",
        result["implementation"],
        result["median_ns"] / 1e3,
        result["memory_bytes"],
        result["allocations"],
        speedup
        )

    end

    return Dict(
        "precision" => string(T),
        "vocabulary_size" => V,
        "embedding_dim" => D,
        "context_length" => C,
        "batch_size" => B,
        "embedding_storage_bytes" => V * D * sizeof(T),
        "trials" => results
    )

end

function main()

    started = time()

    println("=== SYNTHERIS EMBEDDING LAYOUT COMPARISON 026 ===")
    println("Julia: ", VERSION)
    println("CPU: ", Sys.CPU_NAME)
    println("Julia threads: ", Threads.nthreads())

    results = Dict{String, Any}[]

    @testset "Embedding layout parity" begin

        for T in (Float32, Float64)

            for config in CONFIGURATIONS

                push!(
                    results,
                    benchmark_layout(T, config...)
                )

            end

        end

    end

    record = Dict(
        "experiment" => "026",
        "model_version" => "0.2",
        "name" => "Embedding layout comparison",
        "timestamp" => string(now(UTC)),
        "julia_version" => string(VERSION),
        "benchmarktools_version" => string(
            Base.pkgversion(BenchmarkTools)
        ),
        "cpu" => Sys.CPU_NAME,
        "architecture" => string(Sys.ARCH),
        "julia_threads" => Threads.nthreads(),
        "git_revision" => readchomp(`git rev-parse HEAD`),
        "git_dirty" => !isempty(
            readchomp(`git status --porcelain`)
        ),
        "seed" => 42,
        "requested_samples" => 100,
        "evals" => 1,
        "seconds_per_trial" => 3,
        "configurations" => results,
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
        "$timestamp-embedding-layout-026.toml"
    )

    open(path, "w") do io
        TOML.print(io, record; sorted=true)
    end

    println()
    println("EXPERIMENT 026 COMPLETE")
    println("Elapsed: ", record["elapsed_seconds"], " seconds")
    println("Results: ", path)

end

main()
