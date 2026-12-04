
using SyntherisML
using BenchmarkTools
using Random
using LinearAlgebra
using Statistics
using Test
using Dates
using TOML
using Printf

const SML = SyntherisML
const RNN_SEED = 281

function rnn_trial_record(trial)

    return Dict{String, Any}(
        "median_ns" => median(trial.times),
        "minimum_ns" => minimum(trial.times),
        "p95_ns" => quantile(trial.times, 0.95),
        "memory_bytes" => trial.memory,
        "allocations" => trial.allocs,
        "samples" => length(trial.times)
    )

end

function measure_rnn_allocations!(
destination, x, previous, Wx, Wh, bias
)::Int

    return @allocated SML.rnn_cell_forward!(
        destination, x, previous, Wx, Wh, bias
    )

end

function benchmark_rnn_reference(x, previous, Wx, Wh, bias)

    return @benchmark SML.rnn_cell_forward(
        $x, $previous, $Wx, $Wh, $bias
    ) samples=200 seconds=2 evals=1

end

function benchmark_rnn_preallocated(
destination, x, previous, Wx, Wh, bias
)

    return @benchmark SML.rnn_cell_forward!(
        $destination, $x, $previous, $Wx, $Wh, $bias
    ) samples=200 seconds=2 evals=1

end

function certify_rnn_cell(
::Type{T},
D::Int,
H::Int,
reverse_order::Bool
) where {T<:AbstractFloat}

    rng = MersenneTwister(RNN_SEED)

    x = randn(rng, T, D)
    previous = randn(rng, T, H)

    Wx = T(0.05) .* randn(rng, T, H, D)
    Wh = T(0.05) .* randn(rng, T, H, H)

    bias = zeros(T, H)
    destination = fill(T(NaN), H)

    # =========================================
    # NUMERICAL PARITY
    # =========================================

    expected = SML.rnn_cell_forward(
        x, previous, Wx, Wh, bias
    )

    SML.rnn_cell_forward!(
        destination, x, previous, Wx, Wh, bias
    )

    tolerance = T === Float32 ? 2e-5 : 1e-12

    parity = isapprox(
        destination,
        expected;
            rtol=tolerance,
            atol=tolerance
    )

    maximum_error = maximum(
        abs.(destination .- expected)
    )

    @test parity
    @test all(isfinite, destination)

    # =========================================
    # ALLOCATION VERIFICATION
    # =========================================

    measure_rnn_allocations!(
        destination, x, previous, Wx, Wh, bias
    )

    allocated_bytes = measure_rnn_allocations!(
        destination, x, previous, Wx, Wh, bias
    )

    # =========================================
    # TIMING TRIALS
    # =========================================

    if reverse_order

        optimized_trial = benchmark_rnn_preallocated(
            destination, x, previous, Wx, Wh, bias
        )

        reference_trial = benchmark_rnn_reference(
            x, previous, Wx, Wh, bias
        )

    else

        reference_trial = benchmark_rnn_reference(
            x, previous, Wx, Wh, bias
        )

        optimized_trial = benchmark_rnn_preallocated(
            destination, x, previous, Wx, Wh, bias
        )

    end

    reference = rnn_trial_record(reference_trial)
    optimized = rnn_trial_record(optimized_trial)

    @test optimized["allocations"] == 0
    @test optimized["memory_bytes"] == 0
    @test allocated_bytes == 0

    # =========================================
    # PERFORMANCE STATISTICS
    # =========================================

    speedup = (
    reference["median_ns"] /
    optimized["median_ns"]
    )

    cells_per_second = 1e9 / optimized["median_ns"]

    parameter_count = H * D + H * H + H

    zero_heap = (
    optimized["allocations"] == 0 &&
    optimized["memory_bytes"] == 0 &&
    allocated_bytes == 0
    )

    println()
    println(repeat("=", 72))

    println(
        "$T | D=$D | H=$H | BLAS=",
        BLAS.get_num_threads()
    )

    println(repeat("=", 72))

    @printf(
    "Reference median:     %12.3f us\n",
    reference["median_ns"] / 1e3
    )

    @printf(
    "Optimized median:     %12.3f us\n",
    optimized["median_ns"] / 1e3
    )

    @printf(
    "Optimized minimum:    %12.3f us\n",
    optimized["minimum_ns"] / 1e3
    )

    @printf(
    "Optimized P95:        %12.3f us\n",
    optimized["p95_ns"] / 1e3
    )

    @printf("Speedup:              %12.3fx\n", speedup)

    @printf(
    "Cell evaluations/sec: %12.2f\n",
    cells_per_second
    )

    @printf(
    "Maximum error:        %12.6e\n",
    maximum_error
    )

    println(
        "Allocations: ",
        reference["allocations"],
        " -> ",
        optimized["allocations"]
    )

    println(
        "Allocated bytes: ",
        reference["memory_bytes"],
        " -> ",
        optimized["memory_bytes"]
    )

    println("Independent @allocated: ", allocated_bytes)
    println("Cell parameters:        ", parameter_count)
    println("Parameter bytes:        ", parameter_count * sizeof(T))
    println("Destination bytes:      ", H * sizeof(T))
    println("Numerical parity:       ", parity)
    println("ZERO HEAP:              ", zero_heap)

    return Dict{String, Any}(
        "precision" => string(T),
        "input_dim" => D,
        "hidden_dim" => H,
        "blas_threads" => BLAS.get_num_threads(),
        "parameter_count" => parameter_count,
        "parameter_bytes" => parameter_count * sizeof(T),
        "destination_bytes" => H * sizeof(T),
        "speedup" => speedup,
        "cells_per_second" => cells_per_second,
        "maximum_error" => Float64(maximum_error),
        "numerical_parity" => parity,
        "zero_heap" => zero_heap,
        "independent_allocated_bytes" => allocated_bytes,
        "optimized_first" => reverse_order,
        "reference" => reference,
        "preallocated" => optimized
    )

end

function rnn_cell_main()

    started = time()

    original_threads = BLAS.get_num_threads()

    results = Dict{String, Any}[]

    println("=== SYNTHERIS RNN CELL CERTIFICATION 030 ===")
    println("Julia: ", VERSION)
    println("CPU: ", Sys.CPU_NAME)
    println("Julia threads: ", Threads.nthreads())

    try

        @testset "RNN cell certification" begin

            for T in (Float32, Float64)

                for (D, H) in (
                (32, 128),
                (64, 256),
                (128, 512)
                )

                    for threads in (1, 4, 8)

                        BLAS.set_num_threads(threads)

                        result = certify_rnn_cell(
                            T,
                            D,
                            H,
                            isodd(length(results))
                        )

                        push!(results, result)

                    end

                end

            end

        end

    finally

        BLAS.set_num_threads(original_threads)

    end

    # =========================================
    # SAVE EXPERIMENT
    # =========================================

    root = normpath(joinpath(@__DIR__, "..", ".."))

    output_dir = joinpath(
        root, "research", "performance", "rnn_history"
    )

    mkpath(output_dir)

    timestamp = Dates.format(
        now(UTC), "yyyymmdd-HHMMSS"
    )

    revision = readchomp(
        Cmd(`git rev-parse HEAD`; dir=root)
    )

    dirty = !isempty(readchomp(
        Cmd(`git status --porcelain`; dir=root)
    ))

    record = Dict{String, Any}(
        "experiment" => "030",
        "name" => "Recurrent cell certification",
        "model_version" => "0.3-dev",
        "timestamp" => string(now(UTC)),
        "julia_version" => string(VERSION),
        "benchmarktools_version" => string(
            Base.pkgversion(BenchmarkTools)
        ),
        "architecture" => string(Sys.ARCH),
        "cpu" => string(Sys.CPU_NAME),
        "julia_threads" => Threads.nthreads(),
        "blas_config" => string(BLAS.get_config()),
        "git_revision" => revision,
        "git_dirty" => dirty,
        "seed" => RNN_SEED,
        "elapsed_seconds" => time() - started,
        "configurations" => results
    )

    output_path = joinpath(
        output_dir,
        "$timestamp-rnn-cell-certification-030.toml"
    )

    open(output_path, "w") do io
        TOML.print(io, record; sorted=true)
    end

    certified = count(r -> r["zero_heap"], results)

    println()
    println(repeat("=", 72))
    println("SYNTHERIS-0.3 RECURRENT CELL CERTIFICATION")
    println(repeat("=", 72))

    println(
        "ZERO HEAP configurations: ",
        certified, "/", length(results)
    )

    for T in (Float32, Float64)

        println()
        println("Optimal BLAS configuration | $T")

        for (D, H) in (
        (32, 128),
        (64, 256),
        (128, 512)
        )

            matching = filter(
                r -> r["precision"] == string(T) &&
                r["input_dim"] == D &&
                r["hidden_dim"] == H,
                results
            )

            fastest = matching[argmax(
                [r["cells_per_second"] for r in matching]
            )]

            @printf(
            "D=%3d H=%3d | BLAS=%d | %.2f cells/sec\n",
            D,
            H,
            fastest["blas_threads"],
            fastest["cells_per_second"]
            )

        end

    end

    println()
    println("EXPERIMENT 030 COMPLETE")
    println("Elapsed: ", time() - started, " seconds")
    println("Results: ", output_path)

end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    rnn_cell_main()
end
