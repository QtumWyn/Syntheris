module PerformanceObservatory

using Dates
using Printf
using TOML

export load_runs, save_run, flatten_runs, select_measurement, compare_measurements,
       gate_measurements, render_dashboard, write_csv, write_gpu_csv, print_summary, validate_run,
       load_gpu_runs, validate_gpu_run, flatten_gpu_runs

const ROOT = @__DIR__
const HISTORY_DIR = joinpath(ROOT, "history")
const GPU_HISTORY_DIR = joinpath(ROOT, "gpu_history")
const VALID_METRICS = ("median_ms", "allocated_mib", "allocations", "final_loss")

function validate_run(run::AbstractDict)
    for key in ("schema_version", "run_id", "recorded_on", "origin", "workload", "environment", "measurements")
        haskey(run, key) || throw(ArgumentError("Missing run field: $key"))
    end
    run["schema_version"] == 1 || throw(ArgumentError("Unsupported history schema"))
    occursin(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", run["run_id"]) ||
        throw(ArgumentError("run_id must only contain letters, numbers, _, ., or -"))
    workload = run["workload"]
    for key in ("model", "dataset", "dataset_sha256", "train_examples", "vocab_size", "embedding_dim", "epochs", "learning_rate")
        haskey(workload, key) || throw(ArgumentError("Missing workload field: $key"))
    end
    measurements = run["measurements"]
    isempty(measurements) && throw(ArgumentError("Run requires at least one measurement"))
    seen = Set{Tuple{String,Int}}()
    for m in measurements
        for key in ("engine", "batch_size", "median_ms", "allocated_mib", "allocations", "final_loss", "parity_passed")
            haskey(m, key) || throw(ArgumentError("Measurement lacks $key"))
        end
        key = (string(m["engine"]), Int(m["batch_size"]))
        key in seen && throw(ArgumentError("Duplicate engine / batch_size in run: $key"))
        push!(seen, key)
        Int(m["batch_size"]) > 0 || throw(ArgumentError("batch_size must be positive"))
        for name in VALID_METRICS
            isfinite(Float64(m[name])) || throw(ArgumentError("Nonfinite $name"))
            Float64(m[name]) >= 0 || throw(ArgumentError("Negative $name"))
        end
        Float64(m["median_ms"]) > 0 || throw(ArgumentError("median_ms must be positive"))
    end
    return true
end

# GPU-forward crossover runs are deliberately a separate schema. Their inputs are
# matrices and the measured output is a forward pass; pretending these are
# training-loss runs would corrupt the Performance Observatory's comparisons.
function validate_gpu_run(run::AbstractDict)
    for key in ("schema_version", "record_type", "run_id", "recorded_on", "origin", "operation", "environment", "measurements")
        haskey(run, key) || throw(ArgumentError("Missing GPU run field: $key"))
    end
    run["schema_version"] == 1 || throw(ArgumentError("Unsupported GPU run schema"))
    run["record_type"] == "gpu_forward_crossover" || throw(ArgumentError("Unknown GPU run type"))
    occursin(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", run["run_id"]) || throw(ArgumentError("Unsafe GPU run id"))
    op = run["operation"]
    for key in ("precision", "benchmark_samples_per_processor", "benchmark_evals_per_sample",
                "cpu_gpu_parity_assertions_passed", "cpu_gpu_parity_assertions_total",
                "data_resident_on_device", "gpu_synchronized")
        haskey(op, key) || throw(ArgumentError("GPU operation lacks $key"))
    end
    Int(op["benchmark_samples_per_processor"]) > 0 || throw(ArgumentError("Invalid GPU sample count"))
    measurements = run["measurements"]
    isempty(measurements) && throw(ArgumentError("GPU run has no measurements"))
    seen = Set{Tuple{Int,Int,Int}}()
    for m in measurements
        for key in ("vocab_size", "embedding_dim", "batch_size", "cpu_ms", "gpu_ms",
                    "gpu_speedup_reported", "max_abs_error", "parity_passed")
            haskey(m, key) || throw(ArgumentError("GPU measurement lacks $key"))
        end
        sizes = (Int(m["vocab_size"]), Int(m["embedding_dim"]), Int(m["batch_size"]))
        all(x -> x > 0, sizes) || throw(ArgumentError("GPU matrix dimensions must be positive"))
        sizes in seen && throw(ArgumentError("Duplicate GPU workload $sizes"))
        push!(seen, sizes)
        for key in ("cpu_ms", "gpu_ms", "gpu_speedup_reported", "max_abs_error")
            v = Float64(m[key])
            isfinite(v) && v >= 0 || throw(ArgumentError("Invalid GPU metric $key"))
        end
        Float64(m["cpu_ms"]) > 0 && Float64(m["gpu_ms"]) > 0 ||
            throw(ArgumentError("GPU timings must be positive"))
        m["parity_passed"] isa Bool || throw(ArgumentError("GPU parity_passed must be Bool"))
    end
    return true
end

function load_gpu_runs(history_dir::AbstractString=GPU_HISTORY_DIR)
    isdir(history_dir) || return Dict{String,Any}[]
    runs = Dict{String,Any}[]
    for path in sort(filter(p -> endswith(lowercase(p), ".toml"), readdir(history_dir; join=true)))
        run = TOML.parsefile(path)
        validate_gpu_run(run)
        push!(runs, run)
    end
    sort!(runs; by = r -> (string(r["recorded_on"]), string(r["run_id"])))
    return runs
end

function flatten_gpu_runs(runs)
    rows = Dict{String,Any}[]
    for run in runs
        for m in run["measurements"]
            row = Dict{String,Any}(
                "run_id" => run["run_id"], "recorded_on" => run["recorded_on"],
                "origin" => run["origin"], "operation" => run["operation"]["name"],
                "precision" => run["operation"]["precision"],
                "samples" => run["operation"]["benchmark_samples_per_processor"],
                "gpu_synchronized" => run["operation"]["gpu_synchronized"],
                "data_resident_on_device" => run["operation"]["data_resident_on_device"],
                "julia_version" => get(run["environment"], "julia_version", "unknown"),
                "blas_threads" => get(run["environment"], "blas_threads", "unknown"),
                "cpu" => get(run["environment"], "cpu", "unknown"),
                "gpu" => get(run["environment"], "gpu", "unknown"))
            merge!(row, m)
            row["estimated_matmul_flops"] = 2 * Int(m["vocab_size"]) * Int(m["embedding_dim"]) * Int(m["batch_size"])
            push!(rows, row)
        end
    end
    return rows
end

const GPU_CSV_FIELDS = ("recorded_on", "run_id", "origin", "vocab_size", "embedding_dim", "batch_size",
    "cpu_ms", "gpu_ms", "gpu_speedup_reported", "cpu_gflops_reported", "gpu_gflops_reported",
    "max_abs_error", "parity_passed", "estimated_matmul_flops", "precision", "samples",
    "gpu_synchronized", "data_resident_on_device", "julia_version", "blas_threads", "cpu", "gpu")

function write_gpu_csv(runs, outpath::AbstractString)
    mkpath(dirname(outpath))
    open(outpath, "w") do io
        println(io, join(GPU_CSV_FIELDS, ","))
        for r in flatten_gpu_runs(runs)
            println(io, join([csvcell(get(r, key, "")) for key in GPU_CSV_FIELDS], ","))
        end
    end
    return outpath
end

function load_runs(history_dir::AbstractString=HISTORY_DIR)
    isdir(history_dir) || return Dict{String,Any}[]
    paths = sort(filter(p -> endswith(lowercase(p), ".toml"), readdir(history_dir; join=true)))
    runs = Dict{String,Any}[]
    for path in paths
        run = TOML.parsefile(path)
        validate_run(run)
        push!(runs, run)
    end
    sort!(runs; by = r -> (string(r["recorded_on"]), string(r["run_id"])))
    return runs
end

function save_run(run::AbstractDict; history_dir::AbstractString=HISTORY_DIR)
    validate_run(run)
    mkpath(history_dir)
    path = joinpath(history_dir, string(run["run_id"]) * ".toml")
    isfile(path) && throw(ArgumentError("Run already exists and will not be overwritten: $path"))
    open(path, "w") do io
        TOML.print(io, run)
    end
    return path
end

function find_run(runs, id::AbstractString)
    for run in runs
        run["run_id"] == id && return run
    end
    throw(ArgumentError("Unknown run: $id"))
end

function select_measurement(run::AbstractDict, engine::AbstractString, batch_size::Integer)
    for m in run["measurements"]
        m["engine"] == engine && m["batch_size"] == batch_size && return m
    end
    throw(ArgumentError("No measurement for engine=$engine, batch_size=$batch_size in $(run["run_id"])"))
end

function compatibility_reasons(a_run::AbstractDict, a::AbstractDict,
                               b_run::AbstractDict, b::AbstractDict;
                               strict_environment::Bool=false)
    reasons = String[]
    a_work = a_run["workload"]
    b_work = b_run["workload"]
    for key in ("model", "dataset_sha256", "train_examples", "vocab_size", "embedding_dim", "epochs", "learning_rate")
        a_work[key] == b_work[key] || push!(reasons, "workload mismatch: $key")
    end
    a["batch_size"] == b["batch_size"] || push!(reasons, "batch_size mismatch")
    if strict_environment
        ae, be = a_run["environment"], b_run["environment"]
        for key in ("cpu", "os", "julia_version", "threads")
            x, y = get(ae, key, "unknown"), get(be, key, "unknown")
            if x == "unknown" || y == "unknown" || x != y
                push!(reasons, "environment unknown or mismatched: $key")
            end
        end
        a["engine"] == b["engine"] || push!(reasons, "engine mismatch (regression gates require the same engine)")
    end
    return reasons
end

function compare_measurements(a_run::AbstractDict, a::AbstractDict,
                              b_run::AbstractDict, b::AbstractDict)
    reasons = compatibility_reasons(a_run, a, b_run, b)
    isempty(reasons) || throw(ArgumentError("Not comparable: " * join(reasons, "; ")))
    a_ms, b_ms = Float64(a["median_ms"]), Float64(b["median_ms"])
    return Dict(
        "baseline" => string(a_run["run_id"], "/", a["engine"]),
        "candidate" => string(b_run["run_id"], "/", b["engine"]),
        "batch_size" => Int(a["batch_size"]),
        "speedup" => a_ms / b_ms,
        "time_change_pct" => (b_ms / a_ms - 1) * 100,
        "allocated_change_pct" => (Float64(b["allocated_mib"]) / max(Float64(a["allocated_mib"]), eps()) - 1) * 100,
        "allocations_change_pct" => (Float64(b["allocations"]) / max(Float64(a["allocations"]), 1.0) - 1) * 100,
        "final_loss_delta" => Float64(b["final_loss"]) - Float64(a["final_loss"]),
        "same_run" => a_run["run_id"] == b_run["run_id"],
        "environment_comparable" => isempty(compatibility_reasons(a_run, a, b_run, b; strict_environment=true))
    )
end

function gate_measurements(a_run::AbstractDict, a::AbstractDict,
                           b_run::AbstractDict, b::AbstractDict;
                           thresholds::AbstractDict=Dict{String,Any}())
    reasons = compatibility_reasons(a_run, a, b_run, b; strict_environment=true)
    isempty(reasons) || return ("INCOMPARABLE", reasons)
    alerts = String[]
    defaults = Dict("time_pct" => 8.0, "allocated_pct" => 12.0,
                    "allocations_pct" => 15.0, "loss_absolute" => 1e-4)
    limits = merge(defaults, Dict(string(k) => Float64(v) for (k, v) in thresholds))
    for (field, limit_key) in (("median_ms", "time_pct"),
                               ("allocated_mib", "allocated_pct"),
                               ("allocations", "allocations_pct"))
        before = Float64(a[field]); after = Float64(b[field])
        allowed = before * (1 + limits[limit_key] / 100)
        after > allowed && push!(alerts, "$(field) regressed: $before -> $after (limit +$(limits[limit_key])%)")
    end
    loss_before, loss_after = Float64(a["final_loss"]), Float64(b["final_loss"])
    loss_after > loss_before + limits["loss_absolute"] &&
        push!(alerts, "final_loss regressed: $loss_before -> $loss_after")
    return isempty(alerts) ? ("PASS", alerts) : ("FAIL", alerts)
end

function flatten_runs(runs)
    rows = Dict{String,Any}[]
    for run in runs
        w = run["workload"]
        env = run["environment"]
        for m in run["measurements"]
            row = Dict{String,Any}(
                "run_id" => run["run_id"], "recorded_on" => run["recorded_on"],
                "origin" => run["origin"], "source" => get(run, "source", ""),
                "model" => w["model"], "dataset" => w["dataset"],
                "dataset_sha256" => w["dataset_sha256"],
                "train_examples" => w["train_examples"], "vocab_size" => w["vocab_size"],
                "embedding_dim" => w["embedding_dim"], "epochs" => w["epochs"],
                "learning_rate" => w["learning_rate"],
                "julia_version" => get(env, "julia_version", "unknown"),
                "threads" => get(env, "threads", "unknown"),
                "cpu" => get(env, "cpu", "unknown"),
                "os" => get(env, "os", "unknown"),
                "git_commit" => get(env, "git_commit", "unknown"))
            merge!(row, m)
            row["examples_per_second"] = Float64(w["train_examples"]) * Float64(w["epochs"]) / (Float64(m["median_ms"]) / 1000)
            row["updates"] = cld(Int(w["train_examples"]), Int(m["batch_size"])) * Int(w["epochs"])
            push!(rows, row)
        end
    end
    return rows
end

const CSV_FIELDS = ("recorded_on", "run_id", "origin", "engine", "batch_size", "model",
                    "dataset", "dataset_sha256", "train_examples", "epochs", "vocab_size",
                    "embedding_dim", "learning_rate", "median_ms", "allocated_mib",
                    "allocations", "examples_per_second", "updates", "final_loss",
                    "parity_passed", "julia_version", "threads", "cpu", "os", "git_commit", "source",
                    "gpu_name", "kernel_name", "kernel_median_us", "gpu_allocated_mib",
                    "registers_per_thread", "shared_memory_bytes", "achieved_occupancy_pct",
                    "dram_bandwidth_gbps", "ptx_sha256", "sass_sha256")

csvcell(x) = "\"" * replace(string(x), "\"" => "\"\"") * "\""

function write_csv(runs, outpath::AbstractString)
    mkpath(dirname(outpath))
    open(outpath, "w") do io
        println(io, join(CSV_FIELDS, ","))
        for r in flatten_runs(runs)
            println(io, join([csvcell(get(r, key, "")) for key in CSV_FIELDS], ","))
        end
    end
    return outpath
end

function jsonencode(x)
    if x === nothing
        return "null"
    elseif x isa Bool
        return x ? "true" : "false"
    elseif x isa AbstractString
        s = replace(x, "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n", "\r" => "\\r", "\t" => "\\t")
        s = replace(s, "<" => "\\u003c", ">" => "\\u003e", "&" => "\\u0026")
        return "\"" * s * "\""
    elseif x isa Integer
        return string(x)
    elseif x isa AbstractFloat
        return isfinite(x) ? string(x) : "null"
    elseif x isa AbstractDict
        parts = String[]
        for k in sort!(collect(keys(x)); by=string)
            push!(parts, jsonencode(string(k)) * ":" * jsonencode(x[k]))
        end
        return "{" * join(parts, ",") * "}"
    elseif x isa AbstractVector
        return "[" * join(jsonencode.(x), ",") * "]"
    else
        throw(ArgumentError("Unsupported JSON value: $(typeof(x))"))
    end
end

function render_dashboard(runs;
                          template::AbstractString=joinpath(ROOT, "dashboard_template.html"),
                          output::AbstractString=joinpath(ROOT, "dashboard", "index.html"),
                          gpu_history_dir::AbstractString=GPU_HISTORY_DIR)
    gpu_runs = load_gpu_runs(gpu_history_dir)
    data = Dict{String,Any}(
        "runs" => runs,
        "rows" => flatten_runs(runs),
        "gpu_runs" => gpu_runs,
        "gpu_rows" => flatten_gpu_runs(gpu_runs),
        "generated_on" => Dates.format(Dates.today(), dateformat"yyyy-mm-dd"))
    html = read(template, String)
    occursin("__OBSERVATORY_JSON__", html) ||
        throw(ArgumentError("Dashboard template has no data placeholder"))
    html = replace(html, "__OBSERVATORY_JSON__" => jsonencode(data))
    mkpath(dirname(output))
    write(output, html)
    return output
end

function print_summary(runs)
    println("SYNTHERIS PERFORMANCE OBSERVATORY")
    println("  Indexed runs: ", length(runs), "   Measurements: ", length(flatten_runs(runs)))
    for run in runs
        println("\n", run["run_id"], "  [", run["recorded_on"], "]")
        println("  Source: ", get(run, "source", "unspecified"))
        println("  ", rpad("Engine", 23), lpad("Batch", 6), lpad("ms", 12),
                lpad("MiB", 12), lpad("Allocs", 13), lpad("Loss", 12))
        for m in sort(run["measurements"]; by=x -> (x["batch_size"], x["engine"]))
            @printf("  %-23s %6d %12.3f %12.2f %13d %12.6f\n",
                    m["engine"], m["batch_size"], m["median_ms"],
                    m["allocated_mib"], m["allocations"], m["final_loss"])
        end
    end
    println("\nNOTE: Compare matching batch sizes and training configurations. ",
            "Example presentations/s is not learning progress.")
end

end # module
