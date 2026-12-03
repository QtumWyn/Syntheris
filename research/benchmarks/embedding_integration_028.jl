
include("embedding_scatter_027.jl")

const INTEGRATION_CONFIGS = (
(65, 32, 8, 128, 32, 135),
(65, 32, 8, 128, 256, 4103),
(4096, 64, 8, 64, 64, 263)
)

# =============================================
# PARAMETER INITIALIZATION
# =============================================

function integration_parameters(
::Type{T}, V, D, C, F
) where {T<:AbstractFloat}

    rng = MersenneTwister(42)

    return (
    T(0.05) .* randn(rng, T, V, D),
    T(0.05) .* randn(rng, T, F, C * D),
    zeros(T, F),
    T(0.05) .* randn(rng, T, V, F),
    zeros(T, V)
    )
end

function dimension_first_parameters(p)
    return (
    permutedims(p[1]),
    copy(p[2]),
    copy(p[3]),
    copy(p[4]),
    copy(p[5])
    )
end

function gradient_buffers(w)
    return (
    w.embedding_grads,
    w.hidden_weight_grads,
    w.hidden_bias_grads,
    w.output_weight_grads,
    w.output_bias_grads
    )
end

# =============================================
# NUMERICAL VERIFICATION
# =============================================

function verify_layout_parity(p_vd, p_dv, tolerance)

    first_dv = transpose(p_dv[1])

    @test isapprox(
        p_vd[1], first_dv;
            atol=tolerance,
            rtol=tolerance
    )

    maximum_error = Float64(
        maximum(abs, p_vd[1] .- first_dv)
    )

    exact = p_vd[1] == first_dv

    for i in 2:5

        @test isapprox(
            p_vd[i], p_dv[i];
                atol=tolerance,
                rtol=tolerance
        )

        error = Float64(
            maximum(abs, p_vd[i] .- p_dv[i])
        )

        maximum_error = max(maximum_error, error)

        exact &= p_vd[i] == p_dv[i]

    end

    return (
    maximum_error=maximum_error,
    exact=exact
    )
end

# =============================================
# COMPILED BENCHMARK ENTRY POINTS
# =============================================

# Dense input specialization.

function layout_backward!(w, p, X, y, ::Nothing)

    return SML.context_backward!(
        w, p..., X, y
    )
end

function layout_train_step!(w, p, X, y, ::Nothing, η)

    return SML.context_train_step!(
        w, p..., X, y, η
    )
end

# Dataset-view specialization.
# View construction is included in the timing.

function layout_backward!(w, p, X, y, indices)

    batch_X = @view X[:, indices]
    batch_y = @view y[indices]

    return SML.context_backward!(
        w, p..., batch_X, batch_y
    )
end

function layout_train_step!(w, p, X, y, indices, η)

    batch_X = @view X[:, indices]
    batch_y = @view y[indices]

    return SML.context_train_step!(
        w, p..., batch_X, batch_y, η
    )
end

# =============================================
# SINGLE-STEP VERIFICATION
# =============================================

function verify_step(
w_vd, w_dv,
p_vd, p_dv,
X, y, indices, η
)

    T = eltype(p_vd[1])
    tolerance = T === Float32 ? 5e-6 : 1e-12

    loss_vd = layout_backward!(
        w_vd, p_vd, X, y, indices
    )

    loss_dv = layout_backward!(
        w_dv, p_dv, X, y, indices
    )

    @test isapprox(
        loss_vd, loss_dv;
            atol=tolerance,
            rtol=tolerance
    )

    gradients = verify_layout_parity(
        gradient_buffers(w_vd),
        gradient_buffers(w_dv),
        tolerance
    )

    q_vd = deepcopy(p_vd)
    q_dv = deepcopy(p_dv)

    train_loss_vd = layout_train_step!(
        w_vd, q_vd, X, y, indices, η
    )

    train_loss_dv = layout_train_step!(
        w_dv, q_dv, X, y, indices, η
    )

    @test isapprox(
        train_loss_vd, train_loss_dv;
            atol=tolerance,
            rtol=tolerance
    )

    parameters = verify_layout_parity(
        q_vd, q_dv, tolerance
    )

    return Dict{String, Any}(
        "loss_absolute_error" =>
        abs(Float64(loss_vd - loss_dv)),
        "training_loss_absolute_error" =>
        abs(Float64(train_loss_vd - train_loss_dv)),
        "maximum_gradient_absolute_error" =>
        gradients.maximum_error,
        "maximum_parameter_absolute_error" =>
        parameters.maximum_error,
        "exact_loss_parity" => loss_vd == loss_dv,
        "exact_gradient_parity" => gradients.exact,
        "exact_parameter_parity" => parameters.exact
    )
end

# =============================================
# SINGLE-STEP PERFORMANCE MEASUREMENT
# =============================================

function measure_step(w, p, X, y, indices, η)

    # Warm up both compiled paths.
    layout_backward!(w, p, X, y, indices)

    layout_train_step!(
        w, deepcopy(p), X, y, indices, η
    )

    backward = @benchmark layout_backward!(
        $w, $p, $X, $y, $indices
    ) samples=100 seconds=3 evals=1

    training = @benchmark layout_train_step!(
        $w, candidate, $X, $y, $indices, $η
    ) setup=(candidate=deepcopy($p)) samples=100 seconds=3 evals=1

    return Dict(
        "backward" =>
        embedding_trial_record("backward", backward),
        "training_step" =>
        embedding_trial_record("training_step", training)
    )
end

function print_layout_comparison(
label, reference, optimized
)

    speedup = reference["median_ns"] /
    optimized["median_ns"]

    @printf(
    "%-22s %12.3f %12.3f %9.3fx\n",
    label,
    reference["median_ns"] / 1e3,
    optimized["median_ns"] / 1e3,
    speedup
    )

    @printf(
    "  P95: %.3f -> %.3f μs\n",
    reference["p95_ns"] / 1e3,
    optimized["p95_ns"] / 1e3
    )

    @printf(
    "  Allocations: %d -> %d | Bytes: %d -> %d\n",
    reference["allocations"],
    optimized["allocations"],
    reference["memory_bytes"],
    optimized["memory_bytes"]
    )

    return speedup
end

function benchmark_step_pair(
name,
w_vd, w_dv,
p_vd, p_dv,
X, y, indices, η;
optimized_first=false
)

    B = indices === nothing ? size(X, 2) : length(indices)

    parity = verify_step(
        w_vd, w_dv,
        p_vd, p_dv,
        X, y, indices, η
    )

    # Alternate layout measurement order.
    if optimized_first

        optimized = measure_step(
            w_dv, p_dv, X, y, indices, η
        )

        reference = measure_step(
            w_vd, p_vd, X, y, indices, η
        )

    else

        reference = measure_step(
            w_vd, p_vd, X, y, indices, η
        )

        optimized = measure_step(
            w_dv, p_dv, X, y, indices, η
        )

    end

    println()
    println("Single step | $name | B=$B")

    @printf(
    "%-22s %12s %12s %10s\n",
    "Operation",
    "Legacy μs",
    "Dim-first μs",
    "Speedup"
    )

    backward_speedup = print_layout_comparison(
        "Backward",
        reference["backward"],
        optimized["backward"]
    )

    training_speedup = print_layout_comparison(
        "Training step",
        reference["training_step"],
        optimized["training_step"]
    )

    zero_heap = all(
        result -> result["allocations"] == 0 &&
        result["memory_bytes"] == 0,
        (
        reference["backward"],
        reference["training_step"],
        optimized["backward"],
        optimized["training_step"]
        )
    )

    println("Exact loss parity: ", parity["exact_loss_parity"])
    println("Exact gradient parity: ", parity["exact_gradient_parity"])
    println("Exact parameter parity: ", parity["exact_parameter_parity"])
    println("Zero Heap: ", zero_heap)

    return Dict{String, Any}(
        "name" => name,
        "batch_size" => B,
        "includes_view_construction" => indices !== nothing,
        "optimized_first" => optimized_first,
        "zero_heap" => zero_heap,
        "parity" => parity,
        "reference" => reference,
        "optimized" => optimized,
        "backward_speedup" => backward_speedup,
        "training_speedup" => training_speedup
    )
end

# =============================================
# MULTI-EPOCH BENCHMARKING
# =============================================

function layout_train_epochs!(
w, p, X, y, η,
capacity, epochs,
shuffle_batches, rng
)

    return SML.context_train!(
        w, p..., X, y;
            epochs=epochs,
            batch_size=capacity,
            learning_rate=η,
            shuffle=shuffle_batches,
            rng=rng
    )
end

function measure_epochs(
w, p, X, y, η,
capacity, epochs,
shuffle_batches
)

    trial = @benchmark layout_train_epochs!(
        $w,
        candidate,
        $X,
        $y,
        $η,
        $capacity,
        $epochs,
        $shuffle_batches,
        r
    ) setup=(
    candidate=deepcopy($p);
    r=MersenneTwister(42)
    ) samples=10 seconds=5 evals=1

    return embedding_trial_record(
        "multi_epoch", trial
    )
end

function benchmark_epoch_pair(
w_vd, w_dv,
p_vd, p_dv,
X, y, η,
capacity,
shuffle_batches;
epochs=3,
optimized_first=false
)

    T = eltype(p_vd[1])
    tolerance = T === Float32 ? 5e-6 : 1e-12

    q_vd = deepcopy(p_vd)
    q_dv = deepcopy(p_dv)

    history_vd = layout_train_epochs!(
        w_vd, q_vd, X, y, η,
        capacity, epochs,
        shuffle_batches,
        MersenneTwister(42)
    )

    history_dv = layout_train_epochs!(
        w_dv, q_dv, X, y, η,
        capacity, epochs,
        shuffle_batches,
        MersenneTwister(42)
    )

    @test isapprox(
        history_vd, history_dv;
            atol=tolerance,
            rtol=tolerance
    )

    parameters = verify_layout_parity(
        q_vd, q_dv, tolerance
    )

    if optimized_first

        optimized = measure_epochs(
            w_dv, p_dv, X, y, η,
            capacity, epochs, shuffle_batches
        )

        reference = measure_epochs(
            w_vd, p_vd, X, y, η,
            capacity, epochs, shuffle_batches
        )

    else

        reference = measure_epochs(
            w_vd, p_vd, X, y, η,
            capacity, epochs, shuffle_batches
        )

        optimized = measure_epochs(
            w_dv, p_dv, X, y, η,
            capacity, epochs, shuffle_batches
        )

    end

    examples = epochs * length(y)
    updates = epochs * cld(length(y), capacity)

    throughput_vd = examples * 1e9 /
    reference["median_ns"]

    throughput_dv = examples * 1e9 /
    optimized["median_ns"]

    println()
    println("Multi-epoch | Shuffle=$shuffle_batches")

    speedup = print_layout_comparison(
        "Complete training",
        reference,
        optimized
    )

    @printf(
    "Throughput: %.2f -> %.2f examples/s\n",
    throughput_vd,
    throughput_dv
    )

    println(
        "Exact training history parity: ",
        history_vd == history_dv
    )

    println(
        "Maximum parameter error: ",
        parameters.maximum_error
    )

    return Dict{String, Any}(
        "shuffle" => shuffle_batches,
        "epochs" => epochs,
        "dataset_examples" => length(y),
        "total_examples" => examples,
        "total_updates" => updates,
        "optimized_first" => optimized_first,
        "reference" => reference,
        "optimized" => optimized,
        "speedup" => speedup,
        "reference_history" => Float64.(history_vd),
        "optimized_history" => Float64.(history_dv),
        "exact_history_parity" => history_vd == history_dv,
        "exact_parameter_parity" => parameters.exact,
        "maximum_history_absolute_error" =>
        Float64(maximum(abs, history_vd .- history_dv)),
        "maximum_parameter_absolute_error" =>
        parameters.maximum_error,
        "reference_examples_per_second" =>
        throughput_vd,
        "optimized_examples_per_second" =>
        throughput_dv
    )
end

# =============================================
# COMPLETE CONFIGURATION
# =============================================

function integration_benchmark(
::Type{T}, V, D, C, F, capacity, N
) where {T<:AbstractFloat}

    rng = MersenneTwister(2725)

    p_vd = integration_parameters(T, V, D, C, F)
    p_dv = dimension_first_parameters(p_vd)

    X = Int32.(rand(rng, 0:(V - 1), C, N))
    y = Int32.(rand(rng, 0:(V - 1), N))

    η = T(0.1)

    w_vd = SML.ContextWorkspace(
        T, V, C, D, F, capacity
    )

    w_dv = SML.ContextWorkspace(
        T, V, C, D, F, capacity;
            dimension_first=true
    )

    @test SML.workspace_buffer_bytes(w_vd) ==
    SML.workspace_buffer_bytes(w_dv)

    println()
    println(repeat("=", 82))
    println("$T | V=$V | D=$D | C=$C | F=$F | B=$capacity")
    println(repeat("=", 82))

    steps = Dict{String, Any}[]

    dense_X = X[:, 1:capacity]
    dense_y = y[1:capacity]

    push!(
        steps,
        benchmark_step_pair(
            "dense_full",
            w_vd, w_dv,
            p_vd, p_dv,
            dense_X, dense_y, nothing, η;
            optimized_first=false
        )
    )

    order = randperm(rng, N)
    partial_indices = @view order[1:7]

    push!(
        steps,
        benchmark_step_pair(
            "shuffled_partial",
            w_vd, w_dv,
            p_vd, p_dv,
            X, y, partial_indices, η;
            optimized_first=true
        )
    )

    epoch_results = Dict{String, Any}[]

    for shuffle_batches in (false, true)

        push!(
            epoch_results,
            benchmark_epoch_pair(
                w_vd, w_dv,
                p_vd, p_dv,
                X, y, η,
                capacity,
                shuffle_batches;
                optimized_first=shuffle_batches
            )
        )

    end

    return Dict{String, Any}(
        "precision" => string(T),
        "vocabulary_size" => V,
        "embedding_dim" => D,
        "context_length" => C,
        "hidden_units" => F,
        "batch_capacity" => capacity,
        "parameter_count" => sum(length, p_vd),
        "workspace_bytes" =>
        SML.workspace_buffer_bytes(w_dv),
        "dataset_seed" => 2725,
        "training_seed" => 42,
        "learning_rate" => Float64(η),
        "single_step" => steps,
        "multi_epoch" => epoch_results
    )
end

# =============================================
# EXPERIMENT ENTRY POINT
# =============================================

function integration_main()

    started = time()

    BLAS.set_num_threads(8)

    println("=== SYNTHERIS EMBEDDING INTEGRATION 028 ===")
    println("Julia: ", VERSION)
    println("CPU: ", Sys.CPU_NAME)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads: ", BLAS.get_num_threads())

    results = Dict{String, Any}[]

    @testset "Embedding integration parity" begin

        for T in (Float32, Float64)

            for config in INTEGRATION_CONFIGS

                push!(
                    results,
                    integration_benchmark(T, config...)
                )

            end

        end

    end

    total_cases = sum(
        length(r["single_step"]) for r in results
    )

    certified = sum(
        count(s -> s["zero_heap"], r["single_step"])
        for r in results
    )

    println()
    println(
        "Zero Heap integration cases: ",
        certified, "/", total_cases
    )

    save_embedding_benchmark(
        "028",
        "Embedding layout model integration",
        "embedding-integration",
        results,
        started
    )
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    integration_main()
end
