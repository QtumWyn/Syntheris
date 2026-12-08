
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

# =============================================
# REFERENCE IMPLEMENTATIONS
# =============================================

function reference_gradient_norm(gradients)
    scale, sumsq = SML._gradient_lassq(
        gradients, 0.0, 1.0
    )

    return scale * sqrt(sumsq)
end

function builtin_gradient_norm(gradients)
    return norm(map(norm, gradients))
end

# =============================================
# BENCHMARK HELPERS
# =============================================

function norm_trial(
f::F,
gradients::G
) where {F, G<:Tuple}

    return @benchmark $f(
        $gradients
    ) samples=20 seconds=2 evals=1

end

function clip_trial(gradients, threshold)

    return @benchmark SML.clip_global_gradients!(
        working, $threshold
    ) setup=(working=deepcopy($gradients)) samples=20 seconds=2 evals=1

end

function allocated_bytes(
f::F,
arguments::A
) where {F, A<:Tuple}

    return @allocated f(arguments...)

end

function trial_record(trials)

    times = reduce(vcat, [trial.times for trial in trials])

    return Dict{String, Any}(
        "median_ns" => median(times),
        "minimum_ns" => minimum(times),
        "p95_ns" => quantile(times, 0.95),
        "memory_bytes" => maximum(t.memory for t in trials),
        "allocations" => maximum(t.allocs for t in trials),
        "samples" => length(times),
        "raw_times_ns" => times,
        "block_medians_ns" => [
            median(t.times) for t in trials
        ]
    )

end

# =============================================
# CONFIGURATION CERTIFICATION
# =============================================

function certify_gradients(
precision,
D,
H,
gradients::G
) where {G<:Tuple}

    originals = deepcopy(gradients)

    expected = reference_gradient_norm(gradients)
    actual = SML.global_gradient_norm(gradients)

    @test isapprox(
        actual, expected;
            rtol=1e-12,
            atol=0.0
    )

    threshold = 5.0
    inactive_threshold = 2.0 * expected

    @test expected > threshold

    # Verify active clipping.

    working = deepcopy(gradients)

    original_norm = SML.clip_global_gradients!(
        working, threshold
    )

    @test isapprox(
        original_norm, expected;
            rtol=1e-12,
            atol=0.0
    )

    @test isapprox(
        SML.global_gradient_norm(working),
        threshold;
            rtol=2e-6,
            atol=0.0
    )

    for i in eachindex(working)

        reference = originals[i] .* (
        threshold / expected
        )

        @test isapprox(
            working[i], reference;
                rtol=2e-6,
                atol=0.0
        )

    end

    # Verify inactive clipping.

    working = deepcopy(gradients)

    @test isapprox(
        SML.clip_global_gradients!(
            working, inactive_threshold
        ),
        expected;
            rtol=1e-12,
            atol=0.0
    )

    @test working == originals

    # Independent allocation verification.
    # Warm each allocation wrapper before measuring.

    norm_args = (gradients,)

    allocated_bytes(
        SML.global_gradient_norm, norm_args
    )

    norm_bytes = allocated_bytes(
        SML.global_gradient_norm, norm_args
    )

    allocated_bytes(
        SML.clip_global_gradients!,
        (deepcopy(gradients), threshold)
    )

    active_bytes = allocated_bytes(
        SML.clip_global_gradients!,
        (deepcopy(gradients), threshold)
    )

    allocated_bytes(
        SML.clip_global_gradients!,
        (deepcopy(gradients), inactive_threshold)
    )

    inactive_bytes = allocated_bytes(
        SML.clip_global_gradients!,
        (deepcopy(gradients), inactive_threshold)
    )

    @test norm_bytes == 0
    @test active_bytes == 0
    @test inactive_bytes == 0

    # =========================================
    # COUNTERBALANCED BENCHMARKS
    # =========================================

    names = (
    "lassq",
    "specialized",
    "builtin",
    "active_clipping",
    "inactive_clipping"
    )

    trials = Dict(
        name => BenchmarkTools.Trial[]
        for name in names
    )

    for round in 1:6

        order = isodd(round) ? names : reverse(names)

        for name in order

            trial = if name == "lassq"

                norm_trial(
                    reference_gradient_norm,
                    gradients
                )

            elseif name == "specialized"

                norm_trial(
                    SML.global_gradient_norm,
                    gradients
                )

            elseif name == "builtin"

                norm_trial(
                    builtin_gradient_norm,
                    gradients
                )

            elseif name == "active_clipping"

                clip_trial(gradients, threshold)

            else

                clip_trial(
                    gradients,
                    inactive_threshold
                )

            end

            push!(trials[name], trial)

        end

    end

    records = Dict(
        name => trial_record(trials[name])
        for name in names
    )

    for name in (
    "specialized",
    "active_clipping",
    "inactive_clipping"
    )

        @test records[name]["allocations"] == 0
        @test records[name]["memory_bytes"] == 0

    end

    @test gradients == originals

    speedup = (
    records["lassq"]["median_ns"] /
    records["specialized"]["median_ns"]
    )

    builtin_speedup = (
    records["builtin"]["median_ns"] /
    records["specialized"]["median_ns"]
    )

    println()
    println(repeat("=", 70))
    println("$precision | D=$D | H=$H")
    println(repeat("=", 70))

    for name in names

        record = records[name]

        @printf(
        "%-20s %10.3f us | %d B | %d allocations\n",
        name,
        record["median_ns"] / 1000,
        record["memory_bytes"],
        record["allocations"]
        )

    end

    @printf("LASSQ speedup:       %.3fx\n", speedup)
    @printf("Built-in speedup:    %.3fx\n", builtin_speedup)
    @printf("Norm absolute error: %.6e\n", abs(actual - expected))

    println("ZERO HEAP: true")

    return Dict{String, Any}(
        "precision" => precision,
        "input_dim" => D,
        "hidden_dim" => H,
        "gradient_elements" => sum(length, gradients),
        "gradient_bytes" => sum(sizeof, gradients),
        "norm_absolute_error" => abs(actual - expected),
        "builtin_absolute_error" => abs(
            builtin_gradient_norm(gradients) - expected
        ),
        "speedup" => speedup,
        "builtin_speedup" => builtin_speedup,
        "independent_norm_bytes" => norm_bytes,
        "independent_active_bytes" => active_bytes,
        "independent_inactive_bytes" => inactive_bytes,
        "trials" => records
    )

end

# =============================================
# EXPERIMENT ENTRY POINT
# =============================================

function main()

    started = time()
    original_threads = BLAS.get_num_threads()

    results = Dict{String, Any}[]

    precisions = (
    ("Float32", (Float32, Float32, Float32)),
    ("Float64", (Float64, Float64, Float64)),
    ("Mixed", (Float32, Float64, Float32))
    )

    configurations = [
(name, types, D, H)
for (name, types) in precisions
for (D, H) in (
(32, 128),
(64, 256),
(128, 512)
)
]

shuffle!(
MersenneTwister(3034),
configurations
)

try

BLAS.set_num_threads(1)

@testset "Gradient kernel certification" begin

for (name, types, D, H) in configurations

@testset "$name D=$D H=$H" begin

rng = MersenneTwister(304)

gradients = (
randn(rng, types[1], H, D),
randn(rng, types[2], H, H),
randn(rng, types[3], H)
                    )

result = certify_gradients(
name, D, H, gradients
)

push!(results, result)

end

end

end

finally

BLAS.set_num_threads(original_threads)

end

root = normpath(
joinpath(@__DIR__, "..", "..")
    )

output_dir = joinpath(
root,
"research",
"performance",
"gradient_history"
)

mkpath(output_dir)

timestamp = Dates.format(
now(UTC), "yyyymmdd-HHMMSS"
)

output_path = joinpath(
output_dir,
"$timestamp-gradient-clipping-034.toml"
)

record = Dict{String, Any}(
"experiment" => "034",
"name" => "Gradient kernel certification",
"timestamp" => string(now(UTC)),
"julia_version" => string(VERSION),
"benchmarktools_version" => string(
Base.pkgversion(BenchmarkTools)
        ),
"architecture" => string(Sys.ARCH),
"cpu" => string(Sys.CPU_NAME),
"julia_threads" => Threads.nthreads(),
"blas_threads" => 1,
"blas_config" => string(BLAS.get_config()),
"git_revision" => readchomp(
Cmd(`git rev-parse HEAD`; dir=root)
        ),
"git_dirty" => !isempty(
readchomp(
Cmd(`git status --porcelain`; dir=root)
            )
        ),
"seed" => 304,
"configuration_order_seed" => 3034,
"benchmark_rounds" => 6,
"target_samples_per_round" => 20,
"elapsed_seconds" => time() - started,
"configurations" => results
)

open(output_path, "w") do io
TOML.print(io, record; sorted=true)
end

println()
println("=== EXPERIMENT 034 COMPLETE ===")
println("Configurations: ", length(results))

samples = sum(
trial["samples"]
for result in results
for trial in values(result["trials"])
    )

println("Timing samples: ", samples)
println("Results: ", output_path)

end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
main()
end
