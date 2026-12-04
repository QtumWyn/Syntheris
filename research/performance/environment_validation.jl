# Strictly compare recorded metadata, not a claim of physical host identity.
const CORE_ENVIRONMENT_FIELDS = ("architecture", "cpu", "julia_version", "julia_threads", "benchmarktools_version")

function metadata_known(value)
    value === nothing && return false
    value isa AbstractString && return !(lowercase(strip(value)) in ("", "unknown", "n/a", "unrecorded"))
    return value isa Integer && !(value isa Bool) && value > 0
end

function compare_environment(baseline::KernelTrial, candidate::KernelTrial)
    a, b = baseline.environment, candidate.environment
    fields = collect(CORE_ENVIRONMENT_FIELDS)
    # Gather/scatter alone do not call BLAS. BLAS settings remain relevant for model benchmarks.
    if !(baseline.operation in ("embedding_gather", "embedding_scatter", "dense_clear", "softmax"))
        append!(fields, ["blas_threads", "blas_config"])
    end
    # If recorded on either side, extra environment fields must agree.
    for field in ("operating_system", "cpu_threads", "hardware_threads", "blas_vendor")
        (haskey(a, field) || haskey(b, field)) && push!(fields, field)
    end
    missing = String[]
    differences = String[]
    for key in fields
        av, bv = get(a, key, nothing), get(b, key, nothing)
        if !metadata_known(av) || !metadata_known(bv)
            push!(missing, key)
        elseif !isequal(av, bv)
            push!(differences, "$key: $(repr(av)) != $(repr(bv))")
        end
    end
    if get(baseline.workload, "protocol_metadata_incomplete", false) || get(candidate.workload, "protocol_metadata_incomplete", false)
        push!(missing, "historical workload metadata")
    end
    status = !isempty(differences) ? :incompatible : (!isempty(missing) ? :unknown : :compatible)
    return (; status, missing, differences)
end
