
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
const SEQUENCE_SEED = 282

const IMPLEMENTATIONS = (
"reference",
"preallocated",
"projected"
)

# Every implementation occupies every execution
# position equally often.

const EXECUTION_ORDERS = (
(1, 2, 3),
(2, 3, 1),
(3, 1, 2),
(3, 2, 1),
(1, 3, 2),
(2, 1, 3)
)

# =============================================
# SPECIALIZED BENCHMARK ENTRY POINTS
# =============================================

function sequence_call(
f::F,
arguments::A
) where {F, A<:Tuple}

    return f(arguments...)

end

function sequence_allocated(
f::F,
arguments::A
)::Int where {F, A<:Tuple}

    return @allocated sequence_call(f, arguments)

end

function sequence_trial(
f::F,
arguments::A
) where {F, A<:Tuple}

    return @benchmark sequence_call(
        $f, $arguments
    ) samples=10 seconds=2 evals=1

end

# =============================================
# CONFIGURATION CERTIFICATION
# =============================================

function certify_sequence(
::Type{T},
D::Int,
H::Int,
L::Int,
threads::Int,
offset::Int
) where {T<:AbstractFloat}

    BLAS.set_num_threads(threads)

    rng = MersenneTwister(SEQUENCE_SEED)

    X = randn(rng, T, D, L)
    h0 = zeros(T, H)

    Wx = T(0.05) .* randn(rng, T, H, D)
    Wh = T(0.05) .* randn(rng, T, H, H)

    bias = zeros(T, H)

    sequential = Matrix{T}(undef, H, L + 1)
    projected = Matrix{T}(undef, H, L + 1)

    parameters = (X, h0, Wx, Wh, bias)
    originals = deepcopy(parameters)

    functions = (
    SML.rnn_sequence_forward,
    SML.rnn_sequence_forward!,
    SML.rnn_sequence_forward_projected!
    )

    arguments = (
    parameters,
    (sequential, parameters...),
    (projected, parameters...)
    )

    tolerance = T === Float32 ? 2e-5 : 1e-12

    # =========================================
    # NUMERICAL VERIFICATION AND WARMUP
    # =========================================

    expected = sequence_call(
        functions[1], arguments[1]
    )

    fill!(sequential, T(NaN))
    fill!(projected, T(NaN))

    sequence_call(functions[2], arguments[2])
    sequence_call(functions[3], arguments[3])

    sequential_pointer = pointer(sequential)
    projected_pointer = pointer(projected)

    @test isapprox(
        sequential,
        expected;
            rtol=tolerance,
            atol=tolerance
    )

    @test isapprox(
        projected,
        expected;
            rtol=tolerance,
            atol=tolerance
    )

    @test all(isfinite, sequential)
    @test all(isfinite, projected)

    @test sequential[:, 1] == h0
    @test projected[:, 1] == h0

    sequential_error = maximum(
        abs.(sequential .- expected)
    )

    projected_error = maximum(
        abs.(projected .- expected)
    )

    # Warm the allocation measurement wrappers.

    sequence_allocated(functions[2], arguments[2])
    sequence_allocated(functions[3], arguments[3])

    # =========================================
    # TIMING STORAGE
    # =========================================

    times = [Float64[] for _ in 1:3]
    block_medians = [Float64[] for _ in 1:3]

    allocation_counts = [Int[] for _ in 1:3]
    memory_counts = [Int[] for _ in 1:3]

    independent_bytes = [Int[] for _ in 1:3]

    execution_orders = Vector{String}[]

    # =========================================
    # COUNTERBALANCED BENCHMARK ROUNDS
    # =========================================

    for round in 1:length(EXECUTION_ORDERS)

        order = EXECUTION_ORDERS[
            mod1(round + offset, length(EXECUTION_ORDERS))
        ]

        push!(
            execution_orders,
            [IMPLEMENTATIONS[i] for i in order]
        )

        for i in order

            f = functions[i]
            args = arguments[i]

            trial = sequence_trial(f, args)

            append!(times[i], trial.times)

            push!(
                block_medians[i],
                median(trial.times)
            )

            push!(allocation_counts[i], trial.allocs)
            push!(memory_counts[i], trial.memory)

            if i != 1

                bytes = sequence_allocated(f, args)

                push!(independent_bytes[i], bytes)

            end

        end

    end

    # =========================================
    # FINAL CORRECTNESS AND ALLOCATION CHECKS
    # =========================================

    @test isapprox(
        sequential,
        expected;
            rtol=tolerance,
            atol=tolerance
    )

    @test isapprox(
        projected,
        expected;
            rtol=tolerance,
            atol=tolerance
    )

    @test parameters == originals

    @test pointer(sequential) == sequential_pointer
    @test pointer(projected) == projected_pointer

    records = Dict{String, Any}[]

    for i in 1:3

        allocations = maximum(allocation_counts[i])
        memory_bytes = maximum(memory_counts[i])

        record = Dict{String, Any}(
            "implementation" => IMPLEMENTATIONS[i],
            "median_ns" => median(times[i]),
            "minimum_ns" => minimum(times[i]),
            "p95_ns" => quantile(times[i], 0.95),
            "memory_bytes" => memory_bytes,
            "allocations" => allocations,
            "samples" => length(times[i]),
            "raw_times_ns" => times[i],
            "block_medians_ns" => block_medians[i],
            "block_allocations" => allocation_counts[i],
            "block_memory_bytes" => memory_counts[i],
            "timesteps_per_second" => L * 1e9 / median(times[i])
        )

        if i != 1

            independent = maximum(independent_bytes[i])

            @test allocations == 0
            @test memory_bytes == 0
            @test independent == 0

            record["independent_allocated_bytes"] = independent

            record["zero_heap"] = (
            allocations == 0 &&
            memory_bytes == 0 &&
            independent == 0
            )

        end

        push!(records, record)

    end

    reference_record = records[1]
    sequential_record = records[2]
    projected_record = records[3]

    sequential_speedup = (
    reference_record["median_ns"] /
    sequential_record["median_ns"]
    )

    projected_speedup = (
    reference_record["median_ns"] /
    projected_record["median_ns"]
    )

    projected_vs_sequential = (
    sequential_record["median_ns"] /
    projected_record["median_ns"]
    )

    paired_projection_speedup = median(
        block_medians[2] ./ block_medians[3]
    )

    fastest = argmin([
        r["median_ns"] for r in records
    ])

    parameter_count = H * D + H * H + H

    zero_heap = (
    sequential_record["zero_heap"] &&
    projected_record["zero_heap"]
    )

    # =========================================
    # TERMINAL REPORT
    # =========================================

    println()
    println(repeat("=", 76))
    println("$T | D=$D | H=$H | L=$L | BLAS=$threads")
    println(repeat("=", 76))

    for record in records

        @printf(
        "%-14s %12.3f us | %10d B | %5d allocations\n",
        record["implementation"],
        record["median_ns"] / 1e3,
        record["memory_bytes"],
        record["allocations"]
        )

    end

    @printf(
    "Sequential speedup:           %.3fx\n",
    sequential_speedup
    )

    @printf(
    "Projected speedup:            %.3fx\n",
    projected_speedup
    )

    @printf(
    "Projected vs sequential:      %.3fx\n",
    projected_vs_sequential
    )

    @printf(
    "Paired projection speedup:    %.3fx\n",
    paired_projection_speedup
    )

    @printf(
    "Sequential max error:         %.6e\n",
    sequential_error
    )

    @printf(
    "Projected max error:          %.6e\n",
    projected_error
    )

    println("Fastest: ", IMPLEMENTATIONS[fastest])
    println("ZERO HEAP: ", zero_heap)

    return Dict{String, Any}(
        "precision" => string(T),
        "input_dim" => D,
        "hidden_dim" => H,
        "sequence_length" => L,
        "blas_threads" => threads,
        "parameter_count" => parameter_count,
        "parameter_bytes" => parameter_count * sizeof(T),
        "history_bytes" => H * (L + 1) * sizeof(T),
        "additional_projection_bytes" => 0,
        "sequential_maximum_error" => Float64(sequential_error),
        "projected_maximum_error" => Float64(projected_error),
        "sequential_speedup" => sequential_speedup,
        "projected_speedup" => projected_speedup,
        "projected_vs_sequential" => projected_vs_sequential,
        "paired_projection_speedup" => paired_projection_speedup,
        "execution_orders" => execution_orders,
        "fastest" => IMPLEMENTATIONS[fastest],
        "zero_heap" => zero_heap,
        "reference" => reference_record,
        "preallocated" => sequential_record,
        "projected" => projected_record
    )

end

# =============================================
# EXPERIMENT ENTRY POINT
# =============================================

function rnn_sequence_main()

    started = time()
    original_threads = BLAS.get_num_threads()

    results = Dict{String, Any}[]

    configurations = [
(T, D, H, L, threads)
for T in (Float32, Float64)
for (D, H) in (
(32, 128),
(64, 256),
(128, 512)
)
for L in (1, 128, 512)
for threads in (1, 8)
]

# Randomize configuration order independently
# of the model parameter initialization.

shuffle!(
MersenneTwister(3031),
configurations
)

println("=== SYNTHERIS RNN SEQUENCE CERTIFICATION 031 ===")
println("Julia: ", VERSION)
println("CPU: ", Sys.CPU_NAME)
println("Julia threads: ", Threads.nthreads())
println("Configurations: ", length(configurations))

try

@testset "RNN sequence certification" begin

for (index, configuration) in enumerate(configurations)

result = certify_sequence(
configuration...,
index - 1
)

push!(results, result)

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
root,
"research",
"performance",
"rnn_history"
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
"experiment" => "031",
"name" => "Recurrent sequence certification",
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
"seed" => SEQUENCE_SEED,
"configuration_order_seed" => 3031,
"benchmark_rounds" => length(EXECUTION_ORDERS),
"target_samples_per_round" => 10,
"elapsed_seconds" => time() - started,
"configurations" => results
)

output_path = joinpath(
output_dir,
"$timestamp-rnn-sequence-certification-031.toml"
)

open(output_path, "w") do io
TOML.print(io, record; sorted=true)
end

certified = count(
r -> r["zero_heap"],
results
)

sequential_wins = count(
r -> r["fastest"] == "preallocated",
results
)

projected_wins = count(
r -> r["fastest"] == "projected",
results
)

reference_wins = count(
r -> r["fastest"] == "reference",
results
)

println()
println(repeat("=", 76))
println("SYNTHERIS-0.3 RECURRENT SEQUENCE CERTIFICATION")
println(repeat("=", 76))

println(
"ZERO HEAP configurations: ",
certified, "/", length(results)
    )

println("Sequential wins: ", sequential_wins)
println("Projected wins:  ", projected_wins)
println("Reference wins:  ", reference_wins)

println()
println("EXPERIMENT 031 COMPLETE")
println("Elapsed: ", time() - started, " seconds")
println("Results: ", output_path)

end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
rnn_sequence_main()
end
