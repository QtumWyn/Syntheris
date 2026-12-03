
include("embedding_integration_028.jl")

const ASCENSION_EPOCHS = 100
const ASCENSION_BATCH = 256
const ASCENSION_DATASET = 4103

# =============================================
# PREALLOCATED TRAINING ENTRY POINT
# =============================================

function layout_train_preallocated!(
training, w, p, X, y,
η, batch_size, shuffle_batches, rng
)
    return SML.context_train!(
        training, w, p..., X, y;
            epochs=length(training.history),
            batch_size=batch_size,
            learning_rate=η,
            shuffle=shuffle_batches,
            rng=rng
    )
end

# Initialize the RNG outside the measured operation.
# Both drivers receive equivalent warmed RNG states.

function ascension_rng(N)

    rng = MersenneTwister(42)
    scratch = collect(1:N)

    Random.shuffle!(rng, scratch)

    return rng
end

function ascension_allocations!(
training, w, p, X, y, η, B, mode, rng
)

    return @allocated layout_train_preallocated!(
        training, w, p, X, y,
        η, B, mode, rng
    )
end

# =============================================
# COMPLETE SESSION BENCHMARK
# =============================================

function certify_session(
::Type{T},
initial_parameters,
X,
y,
dimension_first,
shuffle_batches
) where {T<:AbstractFloat}

    V, D, C, F = 65, 32, 8, 128

    B = ASCENSION_BATCH
    N = length(y)
    epochs = ASCENSION_EPOCHS
    η = T(0.1)

    p = dimension_first ?
    dimension_first_parameters(initial_parameters) :
    deepcopy(initial_parameters)

    w = SML.ContextWorkspace(
        T, V, C, D, F, B;
            dimension_first=dimension_first
    )

    training = SML.ContextTrainingWorkspace(
        T, epochs, N
    )

    history_pointer = pointer(training.history)
    order_pointer = pointer(training.order)

    # -----------------------------------------
    # Numerical reference
    # -----------------------------------------

    reference = deepcopy(p)

    expected = layout_train_epochs!(
        w, reference, X, y,
        η, B, epochs, shuffle_batches,
        ascension_rng(N)
    )

    candidate = deepcopy(p)

    fill!(training.history, T(NaN))
    fill!(training.order, -1)

    actual = layout_train_preallocated!(
        training, w, candidate, X, y,
        η, B, shuffle_batches,
        ascension_rng(N)
    )

    exact_history = actual == expected
    exact_parameters = candidate == reference

    @test actual === training.history
    @test exact_history
    @test exact_parameters
    @test all(isfinite, actual)

    @test pointer(training.history) == history_pointer
    @test pointer(training.order) == order_pointer

    verified_history = copy(actual)
    verified_parameters = deepcopy(candidate)

    # -----------------------------------------
    # Benchmark both training drivers
    # -----------------------------------------

    conventional_trial = @benchmark layout_train_epochs!(
        $w,
        q,
        $X,
        $y,
        $η,
        $B,
        $epochs,
        $shuffle_batches,
        r
    ) setup=(
    q=deepcopy($p);
    r=ascension_rng($N)
    ) samples=3 seconds=15 evals=1

    preallocated_trial = @benchmark layout_train_preallocated!(
        $training,
        $w,
        q,
        $X,
        $y,
        $η,
        $B,
        $shuffle_batches,
        r
    ) setup=(
    q=deepcopy($p);
    r=ascension_rng($N)
    ) samples=3 seconds=15 evals=1

    conventional = embedding_trial_record(
        "conventional", conventional_trial
    )

    preallocated = embedding_trial_record(
        "preallocated", preallocated_trial
    )

    # -----------------------------------------
    # Independent allocation verification
    # -----------------------------------------

    candidate = deepcopy(p)

    fill!(training.history, T(NaN))
    fill!(training.order, -1)

    allocated_bytes = ascension_allocations!(
        training,
        w,
        candidate,
        X,
        y,
        η,
        B,
        shuffle_batches,
        ascension_rng(N)
    )

    @test training.history == expected
    @test candidate == reference

    zero_heap = (
    preallocated["allocations"] == 0 &&
    preallocated["memory_bytes"] == 0 &&
    allocated_bytes == 0
    )

    @test zero_heap

    # -----------------------------------------
    # Performance and memory statistics
    # -----------------------------------------

    total_examples = epochs * N
    total_updates = epochs * cld(N, B)

    median_ns = preallocated["median_ns"]

    examples_per_second = total_examples * 1e9 / median_ns
    updates_per_second = total_updates * 1e9 / median_ns

    speedup = conventional["median_ns"] / median_ns

    parameter_count = sum(length, p)
    parameter_bytes = parameter_count * sizeof(T)

    computation_bytes = SML.workspace_buffer_bytes(w)

    bookkeeping_bytes = (
    length(training.history) * sizeof(T) +
    length(training.order) * sizeof(Int)
    )

    persistent_bytes = (
    parameter_bytes +
    computation_bytes +
    bookkeeping_bytes
    )

    layout = dimension_first ? "dimension_first" : "token_first"

    println()
    println(repeat("=", 78))
    println("$T | $layout | Shuffle=$shuffle_batches")
    println(repeat("=", 78))

    @printf(
    "Conventional median:    %12.3f ms\n",
    conventional["median_ns"] / 1e6
    )

    @printf(
    "Preallocated median:    %12.3f ms\n",
    median_ns / 1e6
    )

    @printf(
    "Preallocated minimum:   %12.3f ms\n",
    preallocated["minimum_ns"] / 1e6
    )

    @printf(
    "Speedup:                %12.3fx\n",
    speedup
    )

    @printf(
    "Examples/sec:           %12.2f\n",
    examples_per_second
    )

    @printf(
    "Updates/sec:            %12.2f\n",
    updates_per_second
    )

    println(
        "Allocations:            ",
        conventional["allocations"],
        " -> ",
        preallocated["allocations"]
    )

    println(
        "Allocated bytes:        ",
        conventional["memory_bytes"],
        " -> ",
        preallocated["memory_bytes"]
    )

    println("Independent @allocated: ", allocated_bytes)
    println("Parameter count:        ", parameter_count)
    println("Parameter bytes:        ", parameter_bytes)
    println("Computation bytes:      ", computation_bytes)
    println("Bookkeeping bytes:      ", bookkeeping_bytes)
    println("Persistent raw bytes:   ", persistent_bytes)
    println("First epoch loss:       ", actual[1])
    println("Final epoch loss:       ", actual[end])
    println("Exact history parity:   ", exact_history)
    println("Exact parameter parity: ", exact_parameters)
    println("ZERO HEAP:              ", zero_heap)

    record = Dict{String, Any}(
        "precision" => string(T),
        "layout" => layout,
        "shuffle" => shuffle_batches,
        "vocabulary_size" => V,
        "embedding_dim" => D,
        "context_length" => C,
        "hidden_units" => F,
        "dataset_size" => N,
        "batch_size" => B,
        "epochs" => epochs,
        "total_examples" => total_examples,
        "total_updates" => total_updates,
        "parameter_count" => parameter_count,
        "parameter_bytes" => parameter_bytes,
        "computational_workspace_bytes" => computation_bytes,
        "training_workspace_bytes" => bookkeeping_bytes,
        "persistent_raw_bytes" => persistent_bytes,
        "examples_per_second" => examples_per_second,
        "updates_per_second" => updates_per_second,
        "speedup" => speedup,
        "exact_history_parity" => exact_history,
        "exact_parameter_parity" => exact_parameters,
        "independent_allocated_bytes" => allocated_bytes,
        "zero_heap" => zero_heap,
        "history" => Float64.(verified_history),
        "conventional" => conventional,
        "preallocated" => preallocated
    )

    return (
    record=record,
    history=verified_history,
    parameters=verified_parameters
    )
end

# =============================================
# CERTIFICATION ENTRY POINT
# =============================================

function ascension_main()

    started = time()

    BLAS.set_num_threads(8)

    println("=== SYNTHERIS ZERO HEAP ASCENSION 029 ===")
    println("Julia: ", VERSION)
    println("CPU: ", Sys.CPU_NAME)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads: ", BLAS.get_num_threads())

    results = Dict{String, Any}[]

    @testset "Zero Heap Ascension certification" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(2725)

            initial = integration_parameters(
                T, 65, 32, 8, 128
            )

            X = Int32.(
                rand(rng, 0:64, 8, ASCENSION_DATASET)
            )

            y = Int32.(
                rand(rng, 0:64, ASCENSION_DATASET)
            )

            original_X = copy(X)
            original_y = copy(y)

            for mode in (false, true)

                legacy = certify_session(
                    T, initial, X, y, false, mode
                )

                optimized = certify_session(
                    T, initial, X, y, true, mode
                )

                # Verify complete cross-layout equivalence
                # after 1,700 parameter updates.

                @test legacy.history == optimized.history

                @test legacy.parameters[1] ==
                transpose(optimized.parameters[1])

                for i in 2:5
                    @test legacy.parameters[i] ==
                    optimized.parameters[i]
                end

                cross_layout_exact = (
                legacy.history == optimized.history &&
                legacy.parameters[1] ==
                transpose(optimized.parameters[1]) &&
                legacy.parameters[2:5] ==
                optimized.parameters[2:5]
                )

                legacy.record["cross_layout_exact"] =
                cross_layout_exact

                optimized.record["cross_layout_exact"] =
                cross_layout_exact

                push!(results, legacy.record)
                push!(results, optimized.record)

            end

            @test X == original_X
            @test y == original_y

        end

    end

    certified = count(
        result -> result["zero_heap"],
        results
    )

    fastest = results[argmax(
        [r["examples_per_second"] for r in results]
    )]

    println()
    println(repeat("=", 78))
    println("SYNTHERIS ZERO HEAP ASCENSION")
    println(repeat("=", 78))

    println(
        "Certified configurations: ",
        certified, "/", length(results)
    )

    println(
        "Examples per session: ",
        ASCENSION_EPOCHS * ASCENSION_DATASET
    )

    println(
        "Updates per session: ",
        ASCENSION_EPOCHS *
        cld(ASCENSION_DATASET, ASCENSION_BATCH)
    )

    @printf(
    "Peak median throughput: %.2f examples/sec\n",
    fastest["examples_per_second"]
    )

    println("Fastest precision: ", fastest["precision"])
    println("Fastest layout: ", fastest["layout"])
    println("Fastest shuffle mode: ", fastest["shuffle"])

    save_embedding_benchmark(
        "029",
        "Zero Heap Ascension certification",
        "zero-heap-ascension",
        results,
        started
    )
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    ascension_main()
end
