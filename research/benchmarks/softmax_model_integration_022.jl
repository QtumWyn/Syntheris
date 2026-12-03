using SyntherisML
using Random
using BenchmarkTools
using LinearAlgebra
using Statistics
using Printf
using Test
using TOML
using Dates

function reference_context_backward(
embeddings::AbstractMatrix{T},
hidden_weights::AbstractMatrix{T},
hidden_bias::AbstractVector{T},
output_weights::AbstractMatrix{T},
output_bias::AbstractVector{T},
contexts::AbstractMatrix{I},
targets::AbstractVector{J}
)::NamedTuple where {
T<:AbstractFloat,
I<:Integer,
J<:Integer
}
    V, D = size(embeddings)
    C, B = size(contexts)
    F, U = size(hidden_weights)
    output_vocab, output_hidden = size(output_weights)

    V > 0 || throw(ArgumentError("Invalid vocabulary"))
    D > 0 || throw(ArgumentError("Invalid embedding dimension"))
    C > 0 || throw(ArgumentError("Invalid context length"))
    B > 0 || throw(ArgumentError("Invalid batch size"))
    F > 0 || throw(ArgumentError("Invalid hidden dimension"))

    U == C * D || throw(DimensionMismatch("Hidden features"))
    length(hidden_bias) == F || throw(DimensionMismatch("Hidden bias"))
    output_hidden == F || throw(DimensionMismatch("Output features"))
    output_vocab == V || throw(DimensionMismatch("Output vocabulary"))
    length(output_bias) == V || throw(DimensionMismatch("Output bias"))
    length(targets) == B || throw(DimensionMismatch("Targets"))

    all(t -> 0 <= t < V, contexts) ||
    throw(ArgumentError("Invalid context token"))

    all(t -> 0 <= t < V, targets) ||
    throw(ArgumentError("Invalid target token"))

    H = SyntherisML.gather_context_embeddings(
        embeddings, contexts
    )

    Q = SyntherisML.context_hidden_activations(
        H, hidden_weights, hidden_bias
    )

    Z = SyntherisML.context_output_logits(
        Q, output_weights, output_bias
    )

    loss = SyntherisML.batch_cross_entropy_loss(Z, targets)
    G = SyntherisML.batch_logit_gradients(Z, targets)

    Δ = SyntherisML.context_hidden_gradients(
        Q, output_weights, G
    )

    dW1, db1, dH =
    SyntherisML.context_hidden_parameter_gradients(
        H, hidden_weights, Δ
    )

    dE = SyntherisML.context_embedding_gradients(
        dH, contexts, V
    )

    dW2 = (G * Q') ./ T(B)
    db2 = vec(sum(G; dims=2)) ./ T(B)

    return (
    loss=loss,
    embedding_grads=dE,
    hidden_weight_grads=dW1,
    hidden_bias_grads=db1,
    output_weight_grads=dW2,
    output_bias_grads=db2
    )
end

BLAS.set_num_threads(10)

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

const OUTPUT_DIR = joinpath(
    REPO_ROOT, "research", "performance", "kernel_history"
)

# Insert reference_context_backward() here.


function reference_train_step!(
E, W1, b1, W2, b2, X, y, learning_rate
)
    gradients = reference_context_backward(
        E, W1, b1, W2, b2, X, y
    )

    SyntherisML.context_update!(
        E, W1, b1, W2, b2,
        gradients,
        learning_rate
    )

    return eltype(E)(gradients.loss)
end


function summarize_trial(trial, B)

    estimate = median(trial)

    return Dict{String, Any}(
        "minimum_ns" => minimum(trial.times),
        "median_ns" => estimate.time,
        "mean_ns" => mean(trial.times),
        "maximum_ns" => maximum(trial.times),
        "p95_ns" => quantile(trial.times, 0.95),
        "samples" => length(trial.times),
        "allocated_bytes" => estimate.memory,
        "allocations" => estimate.allocs,
        "median_gc_ns" => estimate.gctime,
        "examples_per_second" => B * 1e9 / estimate.time
    )

end


function run_configuration(B)

    T = Float32

    V = 65
    C = 8
    D = 32
    F = 128

    rng = MersenneTwister(42)

    learning_rate = 0.1f0

    E = randn(rng, T, V, D) .* 0.05f0
    W1 = randn(rng, T, F, C * D) .* 0.05f0
    b1 = zeros(T, F)
    W2 = randn(rng, T, V, F) .* 0.05f0
    b2 = zeros(T, V)

    X = Int32.(rand(rng, 0:(V - 1), C, B))
    y = Int32.(rand(rng, 0:(V - 1), B))

    params = (E, W1, b1, W2, b2)

    reference = reference_context_backward(
        params..., X, y
    )

    optimized = SyntherisML.context_backward(
        params..., X, y
    )

    gradient_fields = (
    :embedding_grads,
    :hidden_weight_grads,
    :hidden_bias_grads,
    :output_weight_grads,
    :output_bias_grads
    )

    numerical_errors = Dict{String, Any}()

    @testset "Backward parity B=$B" begin

        @test isapprox(
            reference.loss,
            optimized.loss;
                atol=1e-6,
                rtol=1e-6
        )

        for field in gradient_fields

            expected = getproperty(reference, field)
            actual = getproperty(optimized, field)

            error = maximum(abs, actual .- expected)

            numerical_errors[string(field)] = error

            @test error <= 1e-6

        end

    end

    reference_params = deepcopy(params)
    optimized_params = deepcopy(params)

    reference_loss = reference_train_step!(
        reference_params..., X, y, learning_rate
    )

    optimized_loss = SyntherisML.context_train_step!(
        optimized_params..., X, y, learning_rate
    )

    @testset "Training update parity B=$B" begin

        @test isapprox(
            reference_loss,
            optimized_loss;
                atol=1e-6,
                rtol=1e-6
        )

        for i in eachindex(params)

            @test maximum(
                abs,
                reference_params[i] .- optimized_params[i]
            ) <= 1e-6

        end

    end

    println("\n=== BATCH SIZE $B ===")

    GC.gc()

    reference_backward_trial = @benchmark reference_context_backward(
        $params..., $X, $y
    ) samples=1000 seconds=10 evals=1

    GC.gc()

    optimized_backward_trial = @benchmark SyntherisML.context_backward(
        $params..., $X, $y
    ) samples=1000 seconds=10 evals=1

    GC.gc()

    reference_training_trial = @benchmark reference_train_step!(
        working..., $X, $y, $learning_rate
    ) setup=(working=deepcopy($params)) samples=1000 seconds=10 evals=1

    GC.gc()

    optimized_training_trial = @benchmark SyntherisML.context_train_step!(
        working..., $X, $y, $learning_rate
    ) setup=(working=deepcopy($params)) samples=1000 seconds=10 evals=1

    results = Dict(
        "reference_backward" =>
        summarize_trial(reference_backward_trial, B),
        "optimized_backward" =>
        summarize_trial(optimized_backward_trial, B),
        "reference_training" =>
        summarize_trial(reference_training_trial, B),
        "optimized_training" =>
        summarize_trial(optimized_training_trial, B)
    )

    for name in (
    "reference_backward",
    "optimized_backward",
    "reference_training",
    "optimized_training"
    )

        result = results[name]

        @printf(
        "%-23s %12.3f μs %12d bytes %5d allocs\n",
        name,
        result["median_ns"] / 1000,
        result["allocated_bytes"],
        result["allocations"]
        )

    end

    backward_speedup =
    results["reference_backward"]["median_ns"] /
    results["optimized_backward"]["median_ns"]

    training_speedup =
    results["reference_training"]["median_ns"] /
    results["optimized_training"]["median_ns"]

    @printf("\nBackward speedup: %.4fx\n", backward_speedup)
    @printf("Training speedup: %.4fx\n", training_speedup)

    return Dict{String, Any}(
        "batch_size" => B,
        "vocabulary_size" => V,
        "context_length" => C,
        "embedding_dim" => D,
        "hidden_units" => F,
        "trainable_parameters" => sum(length, params),
        "performance" => results,
        "numerical_errors" => numerical_errors,
        "backward_speedup" => backward_speedup,
        "training_speedup" => training_speedup
    )

end


function main()

    started_at = now()

    mkpath(OUTPUT_DIR)

    println("=== SYNTHERIS MODEL INTEGRATION 022 ===")
    println("Julia: ", VERSION)
    println("CPU: ", Sys.CPU_NAME)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads: ", BLAS.get_num_threads())

    configurations = Dict{String, Any}[]

    @testset "Model integration 022" begin

        for B in (32, 256)

            push!(
                configurations,
                run_configuration(B)
            )

        end

    end

    results = Dict{String, Any}(
        "experiment_id" => "022",
        "experiment_name" => "softmax-model-integration",
        "model_version" => "0.2",
        "started_at" => string(started_at),
        "completed_at" => string(now()),
        "julia_version" => string(VERSION),
        "cpu" => string(Sys.CPU_NAME),
        "architecture" => string(Sys.ARCH),
        "julia_threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
        "seed" => 42,
        "configurations" => configurations
    )

    timestamp = Dates.format(started_at, "yyyymmdd-HHMMSS")

    output_path = joinpath(
        OUTPUT_DIR,
        "$timestamp-softmax-model-integration-022.toml"
    )

    open(output_path, "w") do io
        TOML.print(io, results)
    end

    println("\nResults saved to:")
    println(output_path)

end

main()
