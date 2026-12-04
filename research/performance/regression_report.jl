function regression_exit_code(report; allocation_only::Bool=false)
    # A known regression takes priority over incompleteness.
    for row in report.rows
        c = row.comparison
        c === nothing && continue
        (c.allocation_regression || (!allocation_only && c.timing_status === :regression)) && return 1
    end
    (isempty(report.rows) || !isempty(report.missing) || !isempty(report.added)) && return 2
    for row in report.rows
        c = row.comparison
        c === nothing && return 2
        !allocation_only && c.timing_status !== :within_tolerance && return 2
    end
    return 0
end

function workload_description(trial::KernelTrial)
    return join(("$k=$(trial.workload[k])" for k in sort!(collect(keys(trial.workload)))), ", ")
end

function print_regression_report(io::IO, report; allocation_only::Bool=false)
    println(io, "SYNTHERIS KERNEL PERFORMANCE REGRESSION REPORT")
    println(io, "Policy: ", allocation_only ? "allocation only; timing advisory" : "allocation and timing screening")
    println(io, "Timing tolerance: ", 100 * report.timing_tolerance, "% | minimum samples: ", report.minimum_samples)
    println(io, "Matched: ", length(report.rows), " | missing: ", length(report.missing), " | added: ", length(report.added))
    for row in report.rows
        t = row.baseline
        println(io, "\n", t.operation, " / ", t.implementation, " | ", workload_description(t))
        if row.comparison === nothing
            println(io, "  INCONCLUSIVE environment: ", row.environment.status)
            isempty(row.environment.missing) || println(io, "  Missing: ", join(row.environment.missing, ", "))
            isempty(row.environment.differences) || println(io, "  Differences: ", join(row.environment.differences, "; "))
            continue
        end
        c = row.comparison
        @printf(io, "  Median %.3f -> %.3f ms | %.3fx | change %+.2f%%\n",
            t.metrics["median_ns"] / 1e6, row.candidate.metrics["median_ns"] / 1e6, c.speedup, 100 * c.runtime_change)
        println(io, "  Allocation delta: ", c.allocation_delta, " | bytes delta: ", c.memory_delta,
            " | allocation status: ", c.allocation_regression ? "REGRESSION" : "PASS")
        println(io, "  Timing: ", c.timing_status, allocation_only ? " (advisory)" : "")
    end
    for key in report.missing
        println(io, "MISSING: ", repr(key))
    end
    for key in report.added
        println(io, "ADDED (not covered by baseline): ", repr(key))
    end
    code = regression_exit_code(report; allocation_only)
    println(io, "\nResult: ", ("PASS", "REGRESSION", "INCONCLUSIVE")[code + 1])
    println(io, "Recorded metadata agreement is not proof of identical CPU placement, load, clocks, or thermal state.")
    return code
end
print_regression_report(report; kwargs...) = print_regression_report(stdout, report; kwargs...)

function load_registered_baseline(id::AbstractString; registry=joinpath(@__DIR__, "baseline_registry.toml"))
    raw = TOML.parsefile(registry)
    get(raw, "schema_version", nothing) == 1 || throw(ArgumentError("Unsupported registry schema"))
    entries = required_table(raw, "baselines")
    entry = required_table(entries, id)
    relative = entry["path"]
    relative isa AbstractString && !isabspath(relative) || throw(ArgumentError("Expected relative registry path"))
    root = dirname(abspath(registry))
    file = normpath(joinpath(root, relative))
    isfile(file) || throw(ArgumentError("Registered baseline missing: $file"))
    resolved = realpath(file)
    outside = relpath(resolved, realpath(root))
    (outside == ".." || startswith(outside, "../") || startswith(outside, "..\\")) && throw(ArgumentError("Baseline escapes registry directory"))
    expected = entry["sha256"]
    actual = bytes2hex(sha256(read(resolved)))
    expected == actual || throw(ArgumentError("Baseline SHA-256 mismatch; preserve the original benchmark record"))
    run = load_benchmark(resolved)
    run.experiment == entry["experiment"] || throw(ArgumentError("Registry experiment mismatch"))
    selected = index_trials(run; implementation=entry["implementation"])
    length(selected) == entry["configurations"] || throw(ArgumentError("Registry trial count mismatch"))
    if get(entry, "zero_heap", false)
        all(t -> t.metrics["allocations"] == 0 && t.metrics["memory_bytes"] == 0, values(selected)) ||
            throw(ArgumentError("Registered zero-heap baseline contains allocations"))
    end
    return (; run, implementation=entry["implementation"], entry)
end

# Companion to the existing dashboard/index.html. No legacy dashboard files are overwritten.
html_escape(x) = replace(string(x), "&"=>"&amp;", "<"=>"&lt;", ">"=>"&gt;", "\""=>"&quot;", "'"=>"&#39;")
csv_escape(x) = "\"" * replace(string(x), "\""=>"\"\"") * "\""

function export_kernel_observatory(runs::AbstractVector{KernelBenchmark}; output_dir=joinpath(@__DIR__, "dashboard"))
    mkpath(output_dir)
    csv = joinpath(output_dir, "kernel_trials.csv")
    html = joinpath(output_dir, "kernels.html")
    fields = ("record", "experiment", "operation", "implementation", "workload", "cpu", "julia", "blas_threads", "median_ns", "allocated_bytes", "allocations", "samples")
    data = Tuple[]
    for run in runs, t in run.trials
        push!(data, (basename(run.path), t.experiment, t.operation, t.implementation, workload_description(t),
            get(t.environment,"cpu","unknown"), get(t.environment,"julia_version","unknown"),
            get(t.environment,"blas_threads","unknown"), t.metrics["median_ns"], t.metrics["memory_bytes"],
            t.metrics["allocations"], t.metrics["samples"]))
    end
    open(csv, "w") do io
        println(io, join(fields, ','))
        for row in data
            println(io, join(csv_escape.(row), ','))
        end
    end
    open(html, "w") do io
        println(io, """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Syntheris | Kernel Observatory</title>
<style>body{font:15px system-ui;background:#11101a;color:#ede9fe;margin:28px}h1{font-size:25px}a{color:#c4b5fd}p{max-width:90ch;color:#c3bed3}input{background:#201c2d;color:inherit;border:1px solid #7969aa;border-radius:6px;padding:9px;width:min(500px,90%)}.scroll{overflow:auto;max-height:75vh;border:1px solid #514568;border-radius:8px;margin-top:16px}table{border-collapse:collapse;width:100%;font-size:12px}th,td{text-align:left;padding:9px;border-bottom:1px solid #312a40;vertical-align:top}th{position:sticky;top:0;background:#241d35}td:nth-last-child(-n+4){text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}tr:hover{background:#201a2e}td:nth-child(5){min-width:260px}small{color:#a5a0b8}</style>
<h1>Syntheris · Kernel Performance Observatory</h1><p>Historical kernel and context-model benchmarks. Measurements retain their original experiment and workload identities; they are not a single comparable throughput series. Zero allocated bytes refers to recorded Julia-managed heap allocations, not total RAM or native memory.</p><p><a href="index.html">Existing Performance Observatory</a> · <a href="kernel_trials.csv">CSV export</a></p><label for="filter">Filter records, operations, precision, layout or experiment</label><br><input id="filter" type="search" placeholder="029 dimension_first Float32"><p id="count"></p><div class="scroll"><table><thead><tr>""")
        for name in fields
            print(io, "<th>", html_escape(name), "</th>")
        end
        println(io, "</tr></thead><tbody id=\"rows\">")
        for row in data
            print(io, "<tr>")
            for item in row
                print(io, "<td>", html_escape(item), "</td>")
            end
            println(io, "</tr>")
        end
        println(io, """</tbody></table></div><script>const rows=Array.from(document.querySelectorAll('#rows tr'));const filter=document.querySelector('#filter');function update(){const words=filter.value.toLowerCase().trim().split(/\\s+/).filter(Boolean);let n=0;for(const row of rows){const visible=words.every(w=>row.textContent.toLowerCase().includes(w));row.hidden=!visible;if(visible)n++;}document.querySelector('#count').textContent=n+' / '+rows.length+' trials';}filter.addEventListener('input',update);update();</script></html>""")
    end
    return (; html, csv, trials=length(data))
end
