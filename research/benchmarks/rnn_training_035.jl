
using SyntherisML
using BenchmarkTools
using LinearAlgebra
using Random
using Statistics
using Test
using Dates
using TOML
using Printf
using SHA

const SML = SyntherisML

# =============================================
# ALLOCATING REFERENCE TRAINING STEP
# =============================================

function reference_train_step!(
workspace,
parameters,
tokens,
targets,
initial_hidden,
rate,
threshold
)
    forward = SML.rnn_language_forward(
        parameters, tokens, initial_hidden
    )

    G = similar(forward.logits)

    loss = SML.rnn_language_loss!(
        G, forward.logits, targets
    )

    backward = SML.rnn_language_backward(
        parameters,
        tokens,
        forward.inputs,
        forward.hidden_state_history,
        G
    )

    gradients = (
    backward.embedding_grads,
    backward.input_weight_grads,
    backward.recurrent_weight_grads,
    backward.hidden_bias_grads,
    backward.output_weight_grads,
    backward.output_bias_grads
    )

    gradient_norm = SML.clip_global_gradients!(
        gradients, threshold
    )

    SML._rnn_sgd_require_finite(
        values(parameters), gradients, rate
    )

    SML._rnn_sgd_update!(
        values(parameters), gradients, rate
    )

    return (; loss, gradient_norm)
end

function optimized_train_step!(
workspace,
parameters,
tokens,
targets,
initial_hidden,
rate,
threshold
)
    return SML.rnn_train_step!(
        workspace,
        parameters,
        tokens,
        targets,
        initial_hidden;
            learning_rate=rate,
            max_norm=threshold
    )
end

# =============================================
# PERFORMANCE MEASUREMENT
# =============================================

function training_trial(
f::F,
workspace,
initial,
tokens,
targets,
initial_hidden,
rate,
threshold
) where {F}

    return @benchmark $f(
        $workspace,
        working,
        $tokens,
        $targets,
        $initial_hidden,
        $rate,
        $threshold
    ) setup=(working=deepcopy($initial)) evals=1 samples=10 seconds=5

end

function allocated_bytes(
f::F,
arguments::A
) where {F, A<:Tuple}

    return @allocated f(arguments...)

end

function summarize_trials(trials)

    times = reduce(vcat, [t.times for t in trials])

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

function certify_training(
::Type{T},
D,
H,
L,
corpus
) where {T<:AbstractFloat}

    V = 256

    initial = SML.rnn_initialize_parameters(
        MersenneTwister(320),
        T, V, D, H
    )

    workspace = SML.RNNTrainingWorkspace(
        T, V, D, H, L
    )

    initial_hidden = zeros(T, H)

    tokens = @view corpus[1:L]
    targets = @view corpus[2:(L + 1)]

    original_tokens = copy(tokens)
    original_targets = copy(targets)
    original_hidden = copy(initial_hidden)

    rate = T(0.1)

    tolerance = T === Float32 ? 5e-5 : 1e-11

    # Determine thresholds that guarantee
    # the intended clipping branch.

    probe = reference_train_step!(
        workspace,
        deepcopy(initial),
        tokens,
        targets,
        initial_hidden,
        rate,
        floatmax(Float64)
    )

    @test isfinite(probe.gradient_norm)
    @test probe.gradient_norm > 0.0

    thresholds = (
    (
    "inactive",
    max(5.0, 2.0 * probe.gradient_norm)
    ),
    (
    "active",
    min(0.001, 0.5 * probe.gradient_norm)
    )
    )

    results = Dict{String, Any}[]

    for (mode, threshold) in thresholds

        reference = deepcopy(initial)
        optimized = deepcopy(initial)

        pointers = map(pointer, values(optimized))

        expected = reference_train_step!(
            workspace,
            reference,
            tokens,
            targets,
            initial_hidden,
            rate,
            threshold
        )

        actual = optimized_train_step!(
            workspace,
            optimized,
            tokens,
            targets,
            initial_hidden,
            rate,
            threshold
        )

        @test isapprox(
            actual.loss, expected.loss;
                rtol=tolerance,
                atol=tolerance
        )

        @test isapprox(
            actual.gradient_norm,
            expected.gradient_norm;
                rtol=tolerance,
                atol=tolerance
        )

        @test (actual.gradient_norm > threshold) ==
        (mode == "active")

        maximum_parameter_error = 0.0

        for (a, b) in zip(
            values(reference),
            values(optimized)
        )

            @test isapprox(
                a, b;
                    rtol=tolerance,
                    atol=tolerance
            )

            @test all(isfinite, b)

            maximum_parameter_error = max(
                maximum_parameter_error,
                maximum(abs, a .- b)
            )

        end

        @test map(pointer, values(optimized)) == pointers

        gradients = SML.rnn_parameter_gradients(
            workspace
        )

        @test isapprox(
            SML.global_gradient_norm(values(gradients)),
            min(actual.gradient_norm, threshold);
                rtol=tolerance,
                atol=0.0
        )

        # Independently verify heap allocation behavior.
        # Construct fresh parameters outside measurement.

        arguments = (
        workspace,
        deepcopy(initial),
        tokens,
        targets,
        initial_hidden,
        rate,
        threshold
        )

        allocated_bytes(
            optimized_train_step!, arguments
        )

        arguments = (
        workspace,
        deepcopy(initial),
        tokens,
        targets,
        initial_hidden,
        rate,
        threshold
        )

        bytes = allocated_bytes(
            optimized_train_step!, arguments
        )

        @test bytes == 0

        # Six counterbalanced benchmark rounds.

        names = ("reference", "optimized")

        trials = Dict(
            name => BenchmarkTools.Trial[]
            for name in names
        )

        for round in 1:6

            order = isodd(round) ? names : reverse(names)

            for name in order

                f = name == "reference" ?
                reference_train_step! :
                optimized_train_step!

                trial = training_trial(
                    f,
                    workspace,
                    initial,
                    tokens,
                    targets,
                    initial_hidden,
                    rate,
                    threshold
                )

                push!(trials[name], trial)

            end

        end

        records = Dict(
            name => summarize_trials(trials[name])
            for name in names
        )

        baseline = records["reference"]
        candidate = records["optimized"]

        @test candidate["allocations"] == 0
        @test candidate["memory_bytes"] == 0
        @test baseline["samples"] == 60
        @test candidate["samples"] == 60

        @test tokens == original_tokens
        @test targets == original_targets
        @test initial_hidden == original_hidden

        speedup = baseline["median_ns"] /
        candidate["median_ns"]

        throughput = L * 1e9 /
        candidate["median_ns"]

        println()
        println(repeat("=", 70))
        println("$T | D=$D | H=$H | L=$L | $mode")
        println(repeat("=", 70))

        for name in names

            record = records[name]

            @printf(
            "%-12s %10.3f us | %d B | %d allocations\n",
            name,
            record["median_ns"] / 1000,
            record["memory_bytes"],
            record["allocations"]
            )

        end

        @printf("Speedup:          %.3fx\n", speedup)
        @printf("Tokens/sec:       %.2f\n", throughput)
        @printf("Parameter error:  %.6e\n", maximum_parameter_error)

        println("ZERO HEAP: true")

        push!(results, Dict{String, Any}(
            "precision" => string(T),
            "vocab_size" => V,
            "embedding_dim" => D,
            "hidden_dim" => H,
            "sequence_length" => L,
            "clipping" => mode,
            "threshold" => threshold,
            "parameter_count" => sum(length, values(initial)),
            "initial_loss" => actual.loss,
            "gradient_norm" => actual.gradient_norm,
            "maximum_parameter_error" => maximum_parameter_error,
            "independent_allocated_bytes" => bytes,
            "speedup" => speedup,
            "tokens_per_second" => throughput,
            "trials" => records
        ))

    end

    return results

end

# =============================================
# EXPERIMENT ENTRY POINT
# =============================================

function main()

    started = time()

    BLAS.set_num_threads(1)

    root = normpath(
        joinpath(@__DIR__, "..", "..")
    )

    path = joinpath(
        root,
        "datasets",
        "raw",
        "general",
        "wikitext-2-raw-v1",
        "train.txt"
    )

    corpus = open(path, "r") do io
        read(io, 513)
    end

    @assert length(corpus) == 513

    configurations = [
(T, D, H, L)
for T in (Float32, Float64)
for (D, H) in ((32, 128), (64, 256))
for L in (1, 128, 512)
]

shuffle!(
MersenneTwister(3035),
configurations
)

results = Dict{String, Any}[]

@testset "Complete RNN training certification" begin

for (T, D, H, L) in configurations

@testset "$T D=$D H=$H L=$L" begin

append!(
results,
certify_training(T, D, H, L, corpus)
                )

end

end

end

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

output_path = joinpath(
output_dir,
"$timestamp-rnn-training-035.toml"
)

record = Dict{String, Any}(
"experiment" => "035",
"name" => "ZERO HEAP Training Ascension",
"timestamp" => string(now(UTC)),
"julia_version" => string(VERSION),
"benchmarktools_version" => string(
Base.pkgversion(BenchmarkTools)
        ),
"cpu" => string(Sys.CPU_NAME),
"architecture" => string(Sys.ARCH),
"julia_threads" => Threads.nthreads(),
"blas_threads" => BLAS.get_num_threads(),
"blas_config" => string(BLAS.get_config()),
"git_revision" => readchomp(
Cmd(`git rev-parse HEAD`; dir=root)
        ),
"git_dirty" => !isempty(
readchomp(
Cmd(`git status --porcelain`; dir=root)
            )
        ),
"corpus_sha256" => bytes2hex(
open(sha256, path)
        ),
"fixture_sha256" => bytes2hex(sha256(corpus)),
"seed" => 320,
"configuration_order_seed" => 3035,
"benchmark_rounds" => 6,
"samples_per_round" => 10,
"elapsed_seconds" => time() - started,
"configurations" => results
)

open(output_path, "w") do io
TOML.print(io, record; sorted=true)
end

samples = sum(
trial["samples"]
for result in results
for trial in values(result["trials"])
    )

println()
println("=== EXPERIMENT 035 COMPLETE ===")
println("Configurations: ", length(results))
println("Timing samples: ", samples)
println("Results: ", output_path)

end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
main()
end
