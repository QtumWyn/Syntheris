# Immutable structural keys: no timings, allocation values, parity, git revisions or output sizes.
function trial_key(t::KernelTrial)
    dimensions = Tuple((k, t.workload[k]) for k in sort!(collect(keys(t.workload))))
    return (t.experiment, t.operation, t.implementation, dimensions)
end

function index_trials(run::KernelBenchmark; implementation=nothing)
    index = Dict{Tuple,KernelTrial}()
    for trial in run.trials
        implementation === nothing || trial.implementation == implementation || continue
        key = trial_key(trial)
        haskey(index, key) && throw(ArgumentError("Duplicate trial key: $key in $(run.path)"))
        index[key] = trial
    end
    return index
end

function match_benchmarks(baseline::KernelBenchmark, candidate::KernelBenchmark; implementation=nothing)
    baseline.experiment == candidate.experiment || throw(ArgumentError("Different experiment protocols; do not match across experiment ids"))
    a = index_trials(baseline; implementation=implementation)
    b = index_trials(candidate; implementation=implementation)
    isempty(a) && throw(ArgumentError("No baseline trials selected"))
    isempty(b) && throw(ArgumentError("No candidate trials selected"))
    shared = sort!(collect(intersect(keys(a), keys(b))); by=repr)
    missing = sort!(collect(setdiff(keys(a), keys(b))); by=repr)
    added = sort!(collect(setdiff(keys(b), keys(a))); by=repr)
    return (pairs=[(a[k], b[k]) for k in shared], missing=missing, added=added)
end

function compare_benchmarks(baseline::KernelBenchmark, candidate::KernelBenchmark;
        implementation=nothing, timing_tolerance::Real=0.15, minimum_samples::Int=10)
    isfinite(timing_tolerance) && timing_tolerance >= 0 || throw(ArgumentError("Invalid timing tolerance"))
    minimum_samples > 0 || throw(ArgumentError("Invalid minimum sample count"))
    matched = match_benchmarks(baseline, candidate; implementation=implementation)
    rows = NamedTuple[]
    for (a, b) in matched.pairs
        environment = compare_environment(a, b)
        comparison = environment.status === :compatible ? compare_performance_trials(a.metrics, b.metrics; timing_tolerance, minimum_samples) : nothing
        push!(rows, (; baseline=a, candidate=b, environment, comparison))
    end
    return (; rows, missing=matched.missing, added=matched.added, timing_tolerance, minimum_samples)
end
