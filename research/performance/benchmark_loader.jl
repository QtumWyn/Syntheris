# Historical files remain immutable. Normalize their trial tables in memory.
const KERNEL_HISTORY = joinpath(@__DIR__, "kernel_history")
const SUPPORTED_EXPERIMENTS = Set(("021A", "021B", "022", "023", "024", "025", "026", "027", "028", "029"))

struct KernelTrial
    experiment::String
    operation::String
    implementation::String
    workload::Dict{String,Any}
    environment::Dict{String,Any}
    metrics::Dict{String,Any}
end

struct KernelBenchmark
    path::String
    experiment::String
    metadata::Dict{String,Any}
    trials::Vector{KernelTrial}
end

function required_table(parent, key)
    value = get(parent, key, nothing)
    value isa AbstractDict || throw(ArgumentError("Missing/invalid table: $key"))
    return value
end

function required_rows(parent, key)
    value = get(parent, key, nothing)
    value isa AbstractVector && !isempty(value) && all(x -> x isa AbstractDict, value) ||
        throw(ArgumentError("Missing/invalid array of tables: $key"))
    return value
end

function workload_fields(source, keys)
    result = Dict{String,Any}()
    for key in keys
        haskey(source, key) || throw(ArgumentError("Missing workload field: $key"))
        value = source[key]
        if key in ("shuffle", "includes_view_construction")
            value isa Bool || throw(ArgumentError("Invalid Boolean workload field: $key"))
        elseif key in ("model_version", "precision", "layout", "architecture", "context_type", "target_type", "index_type", "name", "distribution", "rng_warmup")
            value isa AbstractString && !isempty(strip(value)) || throw(ArgumentError("Invalid text workload field: $key"))
        elseif key == "learning_rate"
            value isa Real && !(value isa Bool) && isfinite(value) && value > 0 || throw(ArgumentError("Invalid learning rate"))
        elseif key in ("seed", "dataset_seed", "training_seed")
            value isa Integer && !(value isa Bool) || throw(ArgumentError("Invalid seed: $key"))
        else
            value isa Integer && !(value isa Bool) && value > 0 || throw(ArgumentError("Invalid dimension/count: $key"))
        end
        result[key] = value
    end
    return result
end

function normalize_trial(trial::AbstractDict)
    result = Dict{String,Any}(string(k) => v for (k, v) in trial)
    if haskey(result, "allocated_bytes")
        old = result["allocated_bytes"]
        haskey(result, "memory_bytes") && result["memory_bytes"] != old &&
            throw(ArgumentError("Conflicting allocated byte fields"))
        result["memory_bytes"] = old
    end
    validate_performance_trial(result)
    for field in ("minimum_ns", "p95_ns", "maximum_ns")
        haskey(result, field) || continue
        value = result[field]
        value isa Real && !(value isa Bool) && isfinite(value) && value > 0 ||
            throw(ArgumentError("Invalid $field"))
    end
    return result
end

function root_environment(raw)
    env = Dict{String,Any}()
    # Some early records used [system], others [environment], others flat metadata.
    for src in (raw, get(raw, "system", Dict()), get(raw, "environment", Dict()))
        src isa AbstractDict || continue
        for k in ("architecture", "cpu", "julia_version", "julia_threads", "blas_threads",
                  "blas_config", "blas_vendor", "benchmarktools_version", "operating_system",
                  "cpu_threads", "hardware_threads")
            v = get(src, k, nothing)
            v === nothing || v isa AbstractDict || v isa AbstractVector || (env[k] = v)
        end
    end
    # The 023 producer called its OS field "kernel"; don't interpret a kernel name as an OS.
    if get(raw, "experiment", "") == "023"
        os = get(get(raw, "environment", Dict()), "kernel", nothing)
        os isa AbstractString && (env["operating_system"] = os)
    end
    return env
end

function root_workload(raw)
    common = workload_fields(raw, ("model_version",))
    for src in (raw, get(raw, "system", Dict()), get(raw, "settings", Dict()), get(raw, "benchmark_settings", Dict()))
        src isa AbstractDict || continue
        for k in ("seed", "random_seed")
            haskey(src, k) || continue
            value = src[k]
            value isa Integer && !(value isa Bool) || throw(ArgumentError("Invalid seed"))
            haskey(common, "seed") && common["seed"] != value && throw(ArgumentError("Conflicting seeds"))
            common["seed"] = value
        end
        for k in ("evals", "evaluations_per_sample")
            haskey(src, k) || continue
            value = src[k]
            value isa Integer && !(value isa Bool) && value > 0 || throw(ArgumentError("Invalid evaluations per sample"))
            haskey(common, "evals") && common["evals"] != value && throw(ArgumentError("Conflicting evals"))
            common["evals"] = value
        end
    end
    return common
end

function normalize_benchmark(raw::AbstractDict; path::AbstractString="<memory>")
    id = get(raw, "experiment", get(raw, "experiment_id", nothing))
    id isa AbstractString || throw(ArgumentError("Record lacks experiment id"))
    experiment = uppercase(id)
    experiment in SUPPORTED_EXPERIMENTS || throw(ArgumentError("Unsupported experiment schema $experiment"))
    env = root_environment(raw)
    common = root_workload(raw)
    rows = KernelTrial[]

    function emit(op, implementation, workload, trial; environment=env)
        metrics = normalize_trial(trial)
        impl = get(metrics, "implementation", implementation)
        impl isa AbstractString && !isempty(strip(impl)) || throw(ArgumentError("Invalid implementation"))
        # Keep semantic table role and implementation label distinct if both exist.
        role = implementation == impl ? string(impl) : string(implementation, "/", impl)
        push!(rows, KernelTrial(experiment, string(op), role,
            merge(common, workload), copy(environment), metrics))
    end

    simple = ("precision", "vocabulary_size", "batch_size")
    embedding = (simple..., "embedding_dim", "context_length")
    model = (embedding..., "hidden_units")

    if experiment == "021A"
        for c in required_rows(raw, "kernel_benchmarks")
            w = workload_fields(c, ("precision", "vocab_size", "batch_size"))
            for impl in ("allocating", "buffered")
                emit("softmax", impl, w, required_table(c, impl))
            end
        end
        for c in required_rows(raw, "model_benchmarks")
            w = workload_fields(c, ("architecture", "precision", "vocab_size", "batch_size", "context_length", "embedding_dim", "hidden_units", "learning_rate"))
            for op in ("backward", "training")
                emit(op, "baseline", w, required_table(c, op))
            end
        end
    elseif experiment == "021B" || experiment == "022"
        for c in required_rows(raw, "configurations")
            # 022 did not record precision or learning rate. Do not invent them.
            keys = experiment == "021B" ? simple : ("vocabulary_size", "batch_size", "context_length", "embedding_dim", "hidden_units")
            w = workload_fields(c, keys)
            if experiment == "022"
                w["protocol_metadata_incomplete"] = true
            end
            for (impl, trial) in required_table(c, "performance")
                emit(experiment == "021B" ? "softmax" : "model_integration", impl, w, trial)
            end
        end
    elseif experiment == "023"
        arch = workload_fields(required_table(raw, "architecture"), ("context_length", "embedding_dimension", "hidden_units", "vocabulary_size"))
        for c in required_rows(raw, "configurations")
            w = merge(arch, workload_fields(c, ("batch_size", "precision")))
            for op in ("backward", "training_step"), impl in ("reference", "workspace")
                emit(op, impl, w, required_table(required_table(c, op), impl))
            end
        end
        c = required_table(raw, "multi_epoch")
        w = merge(arch, workload_fields(c, ("batch_size", "epochs", "examples", "precision")))
        for impl in ("reference", "workspace")
            emit("multi_epoch", impl, w, required_table(c, impl))
        end
    elseif experiment == "024"
        for (batch, primitives) in required_table(raw, "primitives")
            w = Dict{String,Any}("batch_label" => batch, "protocol_metadata_incomplete" => true)
            for (op, trial) in primitives
                trial isa AbstractDict && haskey(trial, "median_ns") || continue
                emit("primitive/" * op, "workspace", w, trial)
            end
        end
        for c in required_rows(raw, "blas_threads")
            w = workload_fields(c, ("batch_size", "blas_threads", "requested_threads"))
            w["protocol_metadata_incomplete"] = true
            actual_env = merge(env, Dict("blas_threads" => c["blas_threads"]))
            for op in ("backward", "training_step")
                emit("thread_sweep/" * op, "workspace", w, required_table(c, op); environment=actual_env)
            end
        end
    elseif experiment == "025"
        for c in required_rows(raw, "single_step_cases")
            w = workload_fields(c, ("precision", "capacity", "batch_size", "name"))
            # Dense cases record concrete array types; view cases record index type.
            extra = haskey(c, "index_type") ? ("index_type", "includes_view_construction") : ("context_type", "target_type")
            merge!(w, workload_fields(c, extra))
            for op in ("backward", "training_step")
                emit(op, "workspace", w, required_table(c, op))
            end
        end
        for c in required_rows(raw, "multi_epoch")
            w = workload_fields(c, ("precision", "batch_size", "epochs", "examples", "shuffle"))
            for impl in ("reference", "workspace")
                emit("multi_epoch", impl, w, required_table(c, impl))
            end
        end
    elseif experiment in ("026", "027")
        for c in required_rows(raw, "configurations")
            keys = experiment == "026" ? embedding : (embedding..., "distribution", "evals")
            w = workload_fields(c, keys)
            for trial in required_rows(c, "trials")
                impl = get(trial, "implementation", nothing)
                impl isa AbstractString || throw(ArgumentError("Trial lacks implementation"))
                emit(experiment == "026" ? "embedding_gather" : "embedding_scatter", impl, w, trial)
            end
            if experiment == "027"
                trial = required_table(c, "dense_clear")
                emit("dense_clear", "dense_clear", w, trial)
            end
        end
    elseif experiment == "028"
        for c in required_rows(raw, "configurations")
            parent = workload_fields(c, ("precision", "vocabulary_size", "context_length", "embedding_dim", "hidden_units", "batch_capacity", "dataset_seed", "training_seed", "learning_rate"))
            for step in required_rows(c, "single_step")
                w = merge(parent, workload_fields(step, ("name", "batch_size", "includes_view_construction")))
                for impl in ("reference", "optimized"), op in ("backward", "training_step")
                    emit(op, impl, w, required_table(required_table(step, impl), op))
                end
            end
            for epoch in required_rows(c, "multi_epoch")
                w = merge(parent, workload_fields(epoch, ("dataset_examples", "epochs", "shuffle")))
                for impl in ("reference", "optimized")
                    emit("multi_epoch", impl, w, required_table(epoch, impl))
                end
            end
        end
    elseif experiment == "029"
        for c in required_rows(raw, "configurations")
            w = workload_fields(c, (model..., "layout", "shuffle", "dataset_size", "epochs"))
            # Preserve the protocol's hard-coded learning rate, seeds, and warmup by requiring
            # the same experiment id. New revisions should record them explicitly on both sides.
            for k in ("learning_rate", "dataset_seed", "training_seed", "rng_warmup", "evals")
                haskey(c, k) && merge!(w, workload_fields(c, (k,)))
            end
            for impl in ("conventional", "preallocated")
                emit("training_session", impl, w, required_table(c, impl))
            end
        end
    end
    isempty(rows) && throw(ArgumentError("Record contains no benchmark trials"))
    result = KernelBenchmark(String(path), experiment, Dict{String,Any}(raw), rows)
    index_trials(result) # Reject duplicate keys immediately.
    return result
end

function load_benchmark(path::AbstractString)
    isfile(path) || throw(ArgumentError("Benchmark not found: $path"))
    return normalize_benchmark(TOML.parsefile(path); path=abspath(path))
end

function load_kernel_history(dir::AbstractString=KERNEL_HISTORY)
    isdir(dir) || throw(ArgumentError("History directory not found: $dir"))
    return [load_benchmark(p) for p in sort(readdir(dir; join=true)) if isfile(p) && endswith(lowercase(p), ".toml")]
end
