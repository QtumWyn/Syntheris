
using SyntherisML
using BenchmarkTools
using LinearAlgebra
using Random
using Statistics
using Printf
using Dates

const GRU_039F_DIMENSIONS = (
(16, 32),
(16, 64),
(32, 128),
(64, 256),
(128, 512),
(256, 1024),
(512, 2048)
)

const GRU_039F_PRECISIONS = (Float32, Float64)

const GRU_039F_KERNELS = (
"prevalidated",
"packed",
"accumulating"
)

# All six permutations of execution order.
const GRU_039F_ORDERS = (
(1, 2, 3),
(3, 2, 1),
(2, 3, 1),
(1, 3, 2),
(3, 1, 2),
(2, 1, 3)
)

# =============================================
# FIXTURE GENERATION
# =============================================

function gru_039f_fixtures(
::Type{T},
D::Int,
H::Int
) where {T<:AbstractFloat}

    rng = MersenneTwister(351)

    # Scale according to fan-in to avoid increasingly
    # saturated activations at larger dimensions.
    #
    # D32/H128 retains our original 0.2 scale.

    input_scale = T(0.2) * sqrt(T(32) / T(D))
    recurrent_scale = T(0.2) * sqrt(T(128) / T(H))
    bias_scale = T(0.2)

    parameters = (;
    reset_input_weights =
    input_scale .* randn(rng, T, H, D),

    reset_recurrent_weights =
    recurrent_scale .* randn(rng, T, H, H),

    reset_bias =
    bias_scale .* randn(rng, T, H),

    update_input_weights =
    input_scale .* randn(rng, T, H, D),

    update_recurrent_weights =
    recurrent_scale .* randn(rng, T, H, H),

    update_bias =
    bias_scale .* randn(rng, T, H),

    candidate_input_weights =
    input_scale .* randn(rng, T, H, D),

    candidate_recurrent_weights =
    recurrent_scale .* randn(rng, T, H, H),

    candidate_bias =
    bias_scale .* randn(rng, T, H)
    )

    input = randn(rng, T, D)

    previous_hidden = tanh.(randn(rng, T, H))

    workspace = SyntherisML.GRUCellWorkspace(T, D, H)

    SyntherisML._validate_gru_cell_workspace(
        workspace,
        input,
        previous_hidden,
        parameters
    )

    packed_parameters =
    SyntherisML._gru_pack_parameters_prevalidated(
        parameters
    )

    packed_workspace =
    SyntherisML.GRUPackedCellWorkspace(T, D, H)

    return (;
    input,
    previous_hidden,
    parameters,
    packed_parameters,
    workspace,
    packed_workspace
    )
end


# =============================================
# NUMERICAL EQUIVALENCE
# =============================================

function gru_039f_compare(
actual::Tuple,
expected::Tuple,
::Type{T}
)::Float64 where {T<:AbstractFloat}

    tolerance = T === Float32 ? 2e-5 : 1e-12

    maximum_error = 0.0

    for (a, b) in zip(actual, expected)

        @assert size(a) == size(b)

        @assert all(isfinite, a)

        # Check individual elements rather than
        # relying solely on a vector norm.

        for i in eachindex(a, b)

            @assert isapprox(
                a[i],
                b[i];
                    rtol=tolerance,
                    atol=tolerance
            ) "GRU numerical equivalence failure"

            error = abs(Float64(a[i]) - Float64(b[i]))

            maximum_error = max(
                maximum_error,
                error
            )

        end

    end

    return maximum_error
end


function gru_039f_packed_outputs(workspace)

    H = workspace.hidden_dim

    reset_gate = @view workspace.input_projection[1:H]

    update_gate = @view workspace.input_projection[
        (H + 1):(2 * H)
    ]

    candidate_hidden = @view workspace.input_projection[
        (2 * H + 1):(3 * H)
    ]

    return (
    reset_gate,
    update_gate,
    candidate_hidden,
    workspace.hidden,
    workspace.reset_hidden
    )
end


function gru_039f_verify(f, ::Type{T}) where {T<:AbstractFloat}

    reference = SyntherisML.gru_cell_forward(
        f.input,
        f.previous_hidden,
        f.parameters
    )

    expected = (
    reference.reset_gate,
    reference.update_gate,
    reference.candidate_hidden,
    reference.hidden,
    reference.reset_gate .* f.previous_hidden
    )

    # =============================================
    # PREVALIDATED KERNEL
    # =============================================

    for buffer in (
    f.workspace.reset_gate,
    f.workspace.update_gate,
    f.workspace.reset_hidden,
    f.workspace.candidate_hidden,
    f.workspace.hidden
    )
        fill!(buffer, T(NaN))
    end

    SyntherisML._gru_cell_forward_prevalidated!(
        f.workspace,
        f.input,
        f.previous_hidden,
        f.parameters
    )

    prevalidated_error = gru_039f_compare(
        (
        f.workspace.reset_gate,
        f.workspace.update_gate,
        f.workspace.candidate_hidden,
        f.workspace.hidden,
        f.workspace.reset_hidden
        ),
        expected,
        T
    )

    # =============================================
    # PACKED KERNEL
    # =============================================

    for buffer in (
    f.packed_workspace.input_projection,
    f.packed_workspace.recurrent_projection,
    f.packed_workspace.reset_hidden,
    f.packed_workspace.hidden
    )
        fill!(buffer, T(NaN))
    end

    SyntherisML._gru_cell_forward_packed_prevalidated!(
        f.packed_workspace,
        f.input,
        f.previous_hidden,
        f.packed_parameters
    )

    packed_error = gru_039f_compare(
        gru_039f_packed_outputs(f.packed_workspace),
        expected,
        T
    )

    # =============================================
    # PACKED ACCUMULATING KERNEL
    # =============================================

    for buffer in (
    f.packed_workspace.input_projection,
    f.packed_workspace.recurrent_projection,
    f.packed_workspace.reset_hidden,
    f.packed_workspace.hidden
    )
        fill!(buffer, T(NaN))
    end

    SyntherisML._gru_cell_forward_packed_accumulating_prevalidated!(
        f.packed_workspace,
        f.input,
        f.previous_hidden,
        f.packed_parameters
    )

    accumulating_error = gru_039f_compare(
        gru_039f_packed_outputs(f.packed_workspace),
        expected,
        T
    )

    @assert all(
        isnan,
        f.packed_workspace.recurrent_projection
    )

    return (
    prevalidated_error,
    packed_error,
    accumulating_error
    )
end


# =============================================
# INDEPENDENT ALLOCATION VERIFICATION
# =============================================

function gru_039f_allocations(f)

    # Warm all three implementations.

    SyntherisML._gru_cell_forward_prevalidated!(
        f.workspace,
        f.input,
        f.previous_hidden,
        f.parameters
    )

    SyntherisML._gru_cell_forward_packed_prevalidated!(
        f.packed_workspace,
        f.input,
        f.previous_hidden,
        f.packed_parameters
    )

    SyntherisML._gru_cell_forward_packed_accumulating_prevalidated!(
        f.packed_workspace,
        f.input,
        f.previous_hidden,
        f.packed_parameters
    )

    prevalidated = @allocated SyntherisML._gru_cell_forward_prevalidated!(
        f.workspace,
        f.input,
        f.previous_hidden,
        f.parameters
    )

    packed = @allocated SyntherisML._gru_cell_forward_packed_prevalidated!(
        f.packed_workspace,
        f.input,
        f.previous_hidden,
        f.packed_parameters
    )

    accumulating = @allocated SyntherisML._gru_cell_forward_packed_accumulating_prevalidated!(
        f.packed_workspace,
        f.input,
        f.previous_hidden,
        f.packed_parameters
    )

    return (
    prevalidated,
    packed,
    accumulating
    )
end


# =============================================
# BENCHMARK ENGINE
# =============================================

function gru_039f_benchmark(
f,
::Type{T},
D::Int,
H::Int;
samples::Int=500,
seconds::Float64=0.5
) where {T<:AbstractFloat}

    errors = gru_039f_verify(f, T)

    independent_bytes = gru_039f_allocations(f)

    input = f.input
    previous_hidden = f.previous_hidden

    parameters = f.parameters
    packed_parameters = f.packed_parameters

    workspace = f.workspace
    packed_workspace = f.packed_workspace

    # =============================================
    # BENCHMARK DEFINITIONS
    # =============================================

    prevalidated_benchmark =
    @benchmarkable SyntherisML._gru_cell_forward_prevalidated!(
        $workspace,
        $input,
        $previous_hidden,
        $parameters
    ) evals=1

    packed_benchmark =
    @benchmarkable SyntherisML._gru_cell_forward_packed_prevalidated!(
        $packed_workspace,
        $input,
        $previous_hidden,
        $packed_parameters
    ) evals=1

    accumulating_benchmark =
    @benchmarkable SyntherisML._gru_cell_forward_packed_accumulating_prevalidated!(
        $packed_workspace,
        $input,
        $previous_hidden,
        $packed_parameters
    ) evals=1

    benchmarks = (
    prevalidated_benchmark,
    packed_benchmark,
    accumulating_benchmark
    )

    rows = NamedTuple[]

    parameter_count = sum(
        length,
        values(parameters)
    )

    # =============================================
    # BALANCED BENCHMARK ROUNDS
    # =============================================

    for (round_id, order) in enumerate(GRU_039F_ORDERS)

        for kernel_index in order

            trial = BenchmarkTools.run(
                benchmarks[kernel_index];
                    samples=samples,
                    seconds=seconds,
                    evals=1
            )

            estimate = median(trial)

            push!(
                rows,
                (;
                precision = string(T),
                input_dim = D,
                hidden_dim = H,
                parameters = parameter_count,

                round = round_id,

                kernel = GRU_039F_KERNELS[kernel_index],

                samples = length(trial.times),

                minimum_ns = minimum(trial.times),
                median_ns = estimate.time,
                mean_ns = mean(trial.times),
                maximum_ns = maximum(trial.times),

                stddev_ns = length(trial.times) > 1 ?
                std(trial.times) : 0.0,

                allocated_bytes = estimate.memory,
                allocations = estimate.allocs,

                independent_bytes =
                independent_bytes[kernel_index],

                maximum_absolute_error =
                errors[kernel_index]
                )
            )

        end

    end

    return rows
end


# =============================================
# RESULT AGGREGATION
# =============================================

function gru_039f_summarize(rows)

    prevalidated = [
        r.median_ns for r in rows
        if r.kernel == "prevalidated"
    ]

    packed = [
        r.median_ns for r in rows
        if r.kernel == "packed"
    ]

    accumulating = [
        r.median_ns for r in rows
        if r.kernel == "accumulating"
    ]

    medians = (
    median(prevalidated),
    median(packed),
    median(accumulating)
    )

    packed_speedups = prevalidated ./ packed

    accumulating_speedups = prevalidated ./ accumulating

    winner = GRU_039F_KERNELS[argmin(medians)]

    zero_heap = all(
        r -> r.allocated_bytes == 0 &&
        r.allocations == 0 &&
        r.independent_bytes == 0,
        rows
    )

    first_row = first(rows)

    return (;
    precision = first_row.precision,
    input_dim = first_row.input_dim,
    hidden_dim = first_row.hidden_dim,
    parameters = first_row.parameters,

    prevalidated_us = medians[1] / 1000,
    packed_us = medians[2] / 1000,
    accumulating_us = medians[3] / 1000,

    packed_speedup = median(packed_speedups),

    accumulating_speedup =
    median(accumulating_speedups),

    accumulating_speedup_min =
    minimum(accumulating_speedups),

    accumulating_speedup_max =
    maximum(accumulating_speedups),

    packed_wins = count(
        x -> x > 1.0,
        packed_speedups
    ),

    accumulating_wins = count(
        x -> x > 1.0,
        accumulating_speedups
    ),

    winner,

    zero_heap,

    maximum_absolute_error = maximum(
        r.maximum_absolute_error for r in rows
    ),

    total_samples = sum(
        r.samples for r in rows
    )
    )
end


function gru_039f_print_summary(summary)

    println()

    @printf(
    "%s | D=%d H=%d | %d parameters\n",
    summary.precision,
    summary.input_dim,
    summary.hidden_dim,
    summary.parameters
    )

    @printf(
    "  Prevalidated:      %12.3f μs\n",
    summary.prevalidated_us
    )

    @printf(
    "  Packed:            %12.3f μs\n",
    summary.packed_us
    )

    @printf(
    "  Accumulating:      %12.3f μs\n",
    summary.accumulating_us
    )

    @printf(
    "  Packed speedup:    %12.4fx\n",
    summary.packed_speedup
    )

    @printf(
    "  Accum speedup:     %12.4fx\n",
    summary.accumulating_speedup
    )

    @printf(
    "  Accum range:       %.4fx - %.4fx\n",
    summary.accumulating_speedup_min,
    summary.accumulating_speedup_max
    )

    @printf(
    "  Packed wins:       %d / 6\n",
    summary.packed_wins
    )

    @printf(
    "  Accum wins:        %d / 6\n",
    summary.accumulating_wins
    )

    @printf(
    "  Fastest median:    %s\n",
    summary.winner
    )

    @printf(
    "  Maximum error:     %.8e\n",
    summary.maximum_absolute_error
    )

    println(
        "  ZERO HEAP:         ",
        summary.zero_heap ? "PASS" : "FAIL"
    )

    println(
        "  Samples:           ",
        summary.total_samples
    )
end


# =============================================
# CSV EXPORT
# =============================================

function gru_039f_write_csv(io::IO, rows)

    isempty(rows) && return nothing

    if position(io) == 0
        println(io, join(keys(first(rows)), ","))
    end

    for row in rows
        println(io, join(values(row), ","))
    end

    flush(io)

    return nothing
end


# =============================================
# MAIN EXPERIMENT
# =============================================

function run_gru_039f(;
dimensions=GRU_039F_DIMENSIONS,
precisions=GRU_039F_PRECISIONS,
samples::Int=500,
seconds::Float64=0.5
)

    @assert samples > 0
    @assert isfinite(seconds) && seconds > 0

    BLAS.set_num_threads(1)

    stamp = replace(
        string(now(UTC)),
        ":" => "-"
    )

    output_directory = normpath(joinpath(
        @__DIR__,
        "..",
        "performance",
        "gru_history",
        stamp * "-039f"
    ))

    mkpath(output_directory)

    trials_path = joinpath(
        output_directory,
        "trials.csv"
    )

    summary_path = joinpath(
        output_directory,
        "summary.csv"
    )

    metadata_path = joinpath(
        output_directory,
        "metadata.txt"
    )

    # Record the experimental environment.

    open(metadata_path, "w") do io

        println(io, "Experiment: SYN-EXP-039F")
        println(io, "Timestamp UTC: ", stamp)
        println(io, "Julia: ", VERSION)
        println(io, "CPU: ", Sys.CPU_NAME)
        println(io, "Julia threads: ", Threads.nthreads())
        println(io, "BLAS threads: ", BLAS.get_num_threads())
        println(io, "BLAS configuration: ", BLAS.get_config())
        println(io, "Seed: 351")
        println(io, "Samples per trial limit: ", samples)
        println(io, "Seconds per trial budget: ", seconds)
        println(io, "Evaluations per sample: 1")
        println(io, "Rounds: ", length(GRU_039F_ORDERS))
        println(io, "Dimensions: ", dimensions)
        println(io, "Precisions: ", precisions)
        println(io, "FP32 parity tolerance: 2e-5")
        println(io, "FP64 parity tolerance: 1e-12")

    end

    println("=============================================")
    println("SYNTHERIS EXPERIMENT 039F")
    println("DIMENSIONAL ASCENSION")
    println("=============================================")

    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads:  ", BLAS.get_num_threads())

    summaries = NamedTuple[]

    open(trials_path, "w") do trials_io

        open(summary_path, "w") do summary_io

            for T in precisions

                for (D, H) in dimensions

                    println()
                    println(
                        "Running ",
                        T,
                        " D=", D,
                        " H=", H,
                        " ..."
                    )

                    fixtures = gru_039f_fixtures(
                        T, D, H
                    )

                    rows = gru_039f_benchmark(
                        fixtures,
                        T,
                        D,
                        H;
                            samples=samples,
                            seconds=seconds
                    )

                    summary = gru_039f_summarize(rows)

                    push!(summaries, summary)

                    gru_039f_write_csv(trials_io, rows)

                    gru_039f_write_csv(
                        summary_io,
                        (summary,)
                    )

                    gru_039f_print_summary(summary)

                    # Release references before constructing
                    # the next model configuration.

                    fixtures = nothing

                    # Setup-only GC, outside all measurements.

                    GC.gc()

                end

            end

        end

    end

    println()
    println("=============================================")
    println("EXPERIMENT COMPLETE")
    println("=============================================")

    println(
        "Configurations: ",
        length(summaries)
    )

    println(
        "Total trials:   ",
        length(summaries) *
        length(GRU_039F_KERNELS) *
        length(GRU_039F_ORDERS)
    )

    println(
        "Total samples:  ",
        sum(s.total_samples for s in summaries)
    )

    println(
        "Zero heap:      ",
        count(s -> s.zero_heap, summaries),
        "/",
        length(summaries)
    )

    println("Results: ", output_directory)

    return (;
    summaries,
    trials_path,
    summary_path,
    metadata_path
    )
end
