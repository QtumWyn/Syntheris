
using SyntherisML
using BenchmarkTools
using LinearAlgebra
using Random
using Statistics
using Test
using Dates
using TOML
using Printf

const SML = SyntherisML
const BPTT_SEED = 288
const ORDER_SEED = 3032

const GRADIENT_FIELDS = (
:delta_history,
:input_grads,
:initial_hidden_grads,
:input_weight_grads,
:recurrent_weight_grads,
:hidden_bias_grads
)

# =============================================
# SPECIALIZED BENCHMARK ENTRY POINTS
# =============================================

function bptt_call(
f::F,
arguments::A
) where {F, A<:Tuple}

    return f(arguments...)

end

function bptt_trial(
f::F,
arguments::A
) where {F, A<:Tuple}

    return @benchmark bptt_call(
        $f, $arguments
    ) samples=10 seconds=2 evals=1

end

function bptt_allocated(
f::F,
arguments::A
)::Int where {F, A<:Tuple}

    return @allocated bptt_call(f, arguments)

end

# =============================================
# BENCHMARK RECORD CONSTRUCTION
# =============================================

function bptt_trial_record(
name::String,
trials::Vector{BenchmarkTools.Trial}
)

    times = reduce(vcat, [t.times for t in trials])

    return Dict{String, Any}(
        "implementation" => name,
        "median_ns" => median(times),
        "minimum_ns" => minimum(times),
        "p95_ns" => quantile(times, 0.95),
        "memory_bytes" => maximum(t.memory for t in trials),
        "allocations" => maximum(t.allocs for t in trials),
        "samples" => length(times),
        "raw_times_ns" => times,
        "block_medians_ns" => [
            median(t.times) for t in trials
        ],
        "block_allocations" => [
            t.allocs for t in trials
        ],
        "block_memory_bytes" => [
            t.memory for t in trials
        ]
    )

end

# =============================================
# NUMERICAL PARITY
# =============================================

function verify_backward_workspace(
workspace,
expected,
tolerance
)

    errors = Dict{String, Float64}()

    for name in GRADIENT_FIELDS

        actual = getproperty(workspace, name)
        reference = getproperty(expected, name)

        @test size(actual) == size(reference)
        @test eltype(actual) === eltype(reference)
        @test all(isfinite, actual)

        @test isapprox(
            actual,
            reference;
                rtol=tolerance,
                atol=tolerance
        )

        errors[string(name)] = Float64(
            maximum(abs, actual .- reference)
        )

    end

    return errors

end

# =============================================
# CONFIGURATION CERTIFICATION
# =============================================

function certify_bptt(
::Type{T},
D::Int,
H::Int,
L::Int,
threads::Int,
offset::Int
) where {T<:AbstractFloat}

    BLAS.set_num_threads(threads)

    rng = MersenneTwister(BPTT_SEED)

    X = randn(rng, T, D, L)
    h0 = zeros(T, H)

    Wx = T(0.05) .* randn(rng, T, H, D)
    Wh = T(0.05) .* randn(rng, T, H, H)

    bias = zeros(T, H)

    # Generate one shared forward history.
    # Forward execution is outside the benchmark.

    history = SML.rnn_sequence_forward(
        X, h0, Wx, Wh, bias
    )

    upstream = randn(rng, T, H, L + 1)

    workspace = SML.RNNBackwardWorkspace(
        T, D, H, L
    )

    arguments = (X, history, Wx, Wh, upstream)
    originals = deepcopy(arguments)

    optimized_arguments = (
    workspace, arguments...
    )

    buffers = map(
        name -> getproperty(workspace, name),
        GRADIENT_FIELDS
    )

    pointers = map(pointer, buffers)

    tolerance = T === Float32 ? 2e-5 : 1e-12

    # =========================================
    # NUMERICAL VERIFICATION AND REUSE
    # =========================================

    expected = SML.rnn_sequence_backward(
        arguments...
    )

    for initial in (T(NaN), T(-42))

        for buffer in buffers
            fill!(buffer, initial)
        end

        result = SML.rnn_sequence_backward!(
            optimized_arguments...
        )

        @test result === nothing

        verify_backward_workspace(
            workspace,
            expected,
            tolerance
        )

    end

    # Warm the independent allocation wrapper.

    bptt_allocated(
        SML.rnn_sequence_backward!,
        optimized_arguments
    )

    # =========================================
    # COUNTERBALANCED TIMING
    # =========================================

    reference_trials = BenchmarkTools.Trial[]
    optimized_trials = BenchmarkTools.Trial[]

    independent_bytes = Int[]
    execution_orders = Vector{String}[]

    for round in 1:6

        reference_first = isodd(round + offset)

        if reference_first

            push!(
                execution_orders,
                ["reference", "preallocated"]
            )

            push!(
                reference_trials,
                bptt_trial(
                    SML.rnn_sequence_backward,
                    arguments
                )
            )

            push!(
                optimized_trials,
                bptt_trial(
                    SML.rnn_sequence_backward!,
                    optimized_arguments
                )
            )

        else

            push!(
                execution_orders,
                ["preallocated", "reference"]
            )

            push!(
                optimized_trials,
                bptt_trial(
                    SML.rnn_sequence_backward!,
                    optimized_arguments
                )
            )

            push!(
                reference_trials,
                bptt_trial(
                    SML.rnn_sequence_backward,
                    arguments
                )
            )

        end

        push!(
            independent_bytes,
            bptt_allocated(
                SML.rnn_sequence_backward!,
                optimized_arguments
            )
        )

    end

    # =========================================
    # FINAL NUMERICAL VERIFICATION
    # =========================================

    errors = verify_backward_workspace(
        workspace,
        expected,
        tolerance
    )

    @test arguments == originals
    @test map(pointer, buffers) == pointers

    reference = bptt_trial_record(
        "reference",
        reference_trials
    )

    optimized = bptt_trial_record(
        "preallocated",
        optimized_trials
    )

    @test optimized["allocations"] == 0
    @test optimized["memory_bytes"] == 0
    @test all(iszero, independent_bytes)

    zero_heap = (
    optimized["allocations"] == 0 &&
    optimized["memory_bytes"] == 0 &&
    all(iszero, independent_bytes)
    )

    speedup = (
    reference["median_ns"] /
    optimized["median_ns"]
    )

    paired_speedup = median(
        reference["block_medians_ns"] ./
        optimized["block_medians_ns"]
    )

    workspace_bytes = sum(sizeof, buffers)

    expected_elements = (
    H * L +
    D * L +
    H * D +
    H * H +
    2 * H
    )

    @test workspace_bytes ==
    expected_elements * sizeof(T)

    # =========================================
    # TERMINAL REPORT
    # =========================================

    println()
    println(repeat("=", 76))
    println("$T | D=$D | H=$H | L=$L | BLAS=$threads")
    println(repeat("=", 76))

    for record in (reference, optimized)

        @printf(
        "%-14s %12.3f us | %10d B | %5d allocations\n",
        record["implementation"],
        record["median_ns"] / 1e3,
        record["memory_bytes"],
        record["allocations"]
        )

    end

    @printf("Speedup:              %.3fx\n", speedup)
    @printf("Paired speedup:       %.3fx\n", paired_speedup)
    @printf("Workspace storage:    %.3f KiB\n", workspace_bytes / 1024)

    for name in GRADIENT_FIELDS

        @printf(
        "%-28s %.6e\n",
        string(name),
        errors[string(name)]
        )

    end

    println("ZERO HEAP: ", zero_heap)

    return Dict{String, Any}(
        "precision" => string(T),
        "input_dim" => D,
        "hidden_dim" => H,
        "sequence_length" => L,
        "blas_threads" => threads,
        "workspace_bytes" => workspace_bytes,
        "additional_scratch_bytes" => 0,
        "parameter_count" => H * D + H * H + H,
        "history_bytes" => sizeof(history),
        "maximum_errors" => errors,
        "speedup" => speedup,
        "paired_speedup" => paired_speedup,
        "execution_orders" => execution_orders,
        "independent_allocated_bytes" => independent_bytes,
        "zero_heap" => zero_heap,
        "reference" => reference,
        "preallocated" => optimized
    )

end

# =============================================
# EXPERIMENT ENTRY POINT
# =============================================

function rnn_backward_main()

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

shuffle!(
MersenneTwister(ORDER_SEED),
configurations
)

println("=== SYNTHERIS ZERO HEAP BPTT 032 ===")
println("Julia: ", VERSION)
println("CPU: ", Sys.CPU_NAME)
println("Julia threads: ", Threads.nthreads())
println("Configurations: ", length(configurations))

try

@testset "BPTT certification" begin

for (index, configuration) in enumerate(configurations)

@testset "$(configuration)" begin

result = certify_bptt(
configuration...,
index - 1
)

push!(results, result)

end

end

end

finally

BLAS.set_num_threads(original_threads)

end

# =========================================
# SAVE EXPERIMENT
# =========================================

root = normpath(
joinpath(@__DIR__, "..", "..")
    )

output_dir = joinpath(
root,
"research",
"performance",
"rnn_history"
)

mkpath(output_dir)

timestamp = Dates.format(
now(UTC),
"yyyymmdd-HHMMSS"
)

revision = readchomp(
Cmd(`git rev-parse HEAD`; dir=root)
    )

dirty = !isempty(
readchomp(
Cmd(`git status --porcelain`; dir=root)
        )
    )

record = Dict{String, Any}(
"experiment" => "032",
"name" => "ZERO HEAP BPTT certification",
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
"seed" => BPTT_SEED,
"configuration_order_seed" => ORDER_SEED,
"benchmark_rounds" => 6,
"target_samples_per_round" => 10,
"elapsed_seconds" => time() - started,
"configurations" => results
)

output_path = joinpath(
output_dir,
"$timestamp-zero-heap-bptt-032.toml"
)

open(output_path, "w") do io

TOML.print(io, record; sorted=true)

end

# =========================================
# CERTIFICATION SUMMARY
# =========================================

certified = count(
r -> r["zero_heap"],
results
)

speedups = [
r["speedup"] for r in results
]

paired_speedups = [
r["paired_speedup"] for r in results
]

wins = count(>(1.0), speedups)

samples = sum(
r["reference"]["samples"] +
r["preallocated"]["samples"]
for r in results
    )

println()
println(repeat("=", 76))
println("SYNTHERIS-0.3 ZERO HEAP BPTT")
println(repeat("=", 76))

println(
"ZERO HEAP configurations: ",
certified, "/", length(results)
    )

println(
"Preallocated wins: ",
wins, "/", length(results)
    )

println("Recorded timing samples: ", samples)

@printf(
"Median speedup:         %.3fx\n",
median(speedups)
    )

@printf(
"Median paired speedup:  %.3fx\n",
median(paired_speedups)
    )

@printf(
"Maximum speedup:        %.3fx\n",
maximum(speedups)
    )

@printf(
"Minimum speedup:        %.3fx\n",
minimum(speedups)
    )

println()
println("EXPERIMENT 032 COMPLETE")
println("Elapsed: ", time() - started, " seconds")
println("Results: ", output_path)

end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
rnn_backward_main()
end
