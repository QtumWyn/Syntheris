function validate_performance_trial(
    trial::AbstractDict
)::Nothing
    median_ns = get(trial, "median_ns", nothing)
    median_ns isa Real && !(median_ns isa Bool) && isfinite(median_ns) && median_ns > 0 || throw(
        ArgumentError("Invalid median runtime")
    )
    for field in ("allocations", "memory_bytes", "samples")
        value = get(trial, field, nothing)

        value isa Integer &&
        !(value isa Bool) &&
        0 <= value <= typemax(Int) || throw(
            ArgumentError("Invalid trial field: $field")
        )
    end
    trial["samples"] > 0 || throw(
        ArgumentError("Sample count must be positive")
    )
    return nothing
end

function compare_performance_trials(
    baseline::AbstractDict,
    candidate::AbstractDict;
    timing_tolerance::Real = 0.15,
    minimum_samples::Int = 10
)::NamedTuple
    isfinite(timing_tolerance) && timing_tolerance >= 0 || throw(
        ArgumentError("Invalid timing tolerance")
    )

    minimum_samples > 0 || throw(ArgumentError("Minimum samples must be positive"))
    validate_performance_trial(baseline)
    validate_performance_trial(candidate)

    baseline_time = Float64(baseline["median_ns"])
    candidate_time = Float64(candidate["median_ns"])

    baseline_allocations = Int(baseline["allocations"])
    candidate_allocations = Int(candidate["allocations"])

    baseline_bytes = Int(baseline["memory_bytes"])
    candidate_bytes = Int(candidate["memory_bytes"])

    baseline_samples = Int(baseline["samples"])
    candidate_samples = Int(candidate["samples"])

    speedup = baseline_time / candidate_time
    runtime_change = (candidate_time - baseline_time) / baseline_time
    allocation_delta = candidate_allocations - baseline_allocations
    memory_delta = candidate_bytes - baseline_bytes

    allocation_regression = allocation_delta > 0 || memory_delta > 0

    timing_status = if baseline_samples < minimum_samples || candidate_samples < minimum_samples
        :insufficient_samples
    elseif candidate_time / baseline_time > 1.0 + timing_tolerance
        :regression
    else
        :within_tolerance
    end
    return (
        speedup=speedup,
        runtime_change=runtime_change,
        allocation_delta=allocation_delta,
        memory_delta=memory_delta,
        allocation_regression=allocation_regression,
        timing_status=timing_status
    )
end