#!/usr/bin/env julia
# Syntheris Performance Observatory CLI. Uses only Julia standard libraries.
include(joinpath(@__DIR__, "PerformanceObservatory.jl"))
using .PerformanceObservatory
using TOML
using Printf

function usage()
    println("""
    SYNTHERIS PERFORMANCE OBSERVATORY

      julia research/performance/observatory.jl report
      julia research/performance/observatory.jl dashboard
      julia research/performance/observatory.jl export
      julia research/performance/observatory.jl gpu
      julia research/performance/observatory.jl compare RUN_A ENGINE_A RUN_B ENGINE_B BATCH
      julia research/performance/observatory.jl gate BASELINE_RUN CANDIDATE_RUN ENGINE BATCH

    compare: matching-workload comparisons only; cross-run comparisons are marked
             as non-controlled unless the environment is verified.
    gate:    strict same-engine, identical workload/hardware/Julia/thread settings;
             exits 0 on pass, 1 on regression, 2 when incomparable.

    Runs are read from research/performance/history/*.toml.
    Dashboard is written to research/performance/dashboard/index.html.
    """)
end

args = copy(ARGS)
if isempty(args) || args[1] in ("help", "--help", "-h")
    usage()
    exit(0)
end

runs = load_runs()
command = popfirst!(args)

try
    if command == "report"
        isempty(args) || throw(ArgumentError("report takes no arguments"))
        print_summary(runs)
    elseif command == "dashboard"
        isempty(args) || throw(ArgumentError("dashboard takes no arguments"))
        html = render_dashboard(runs)
        csv = write_csv(runs, joinpath(dirname(html), "all_runs.csv"))
        gpu_csv = write_gpu_csv(load_gpu_runs(), joinpath(dirname(html), "gpu_forward.csv"))
        println("Dashboard: ", html)
        println("CPU CSV:   ", csv)
        println("GPU CSV:   ", gpu_csv)
    elseif command == "export"
        isempty(args) || throw(ArgumentError("export takes no arguments"))
        dest = write_csv(runs, joinpath(@__DIR__, "dashboard", "all_runs.csv"))
        println("Exported: ", dest)
    elseif command == "gpu"
        isempty(args) || throw(ArgumentError("gpu takes no arguments"))
        for r in load_gpu_runs()
            println("GPU run: ", r["run_id"], " (", r["recorded_on"], ")")
            for m in r["measurements"]
                @printf("  V=%d D=%d B=%d | CPU %.4f ms | GPU %.4f ms | reported %.3fx | parity %s\n",
                    m["vocab_size"], m["embedding_dim"], m["batch_size"],
                    m["cpu_ms"], m["gpu_ms"], m["gpu_speedup_reported"],
                    m["parity_passed"] ? "PASS" : "FAIL")
            end
        end
    elseif command == "compare"
        length(args) == 5 || throw(ArgumentError("compare requires RUN_A ENGINE_A RUN_B ENGINE_B BATCH"))
        run_a = PerformanceObservatory.find_run(runs, args[1])
        run_b = PerformanceObservatory.find_run(runs, args[3])
        batch = parse(Int, args[5])
        a = select_measurement(run_a, args[2], batch)
        b = select_measurement(run_b, args[4], batch)
        result = compare_measurements(run_a, a, run_b, b)
        @printf("Speedup:                  %.3fx\n", result["speedup"])
        @printf("Execution time change:    %+.2f%%\n", result["time_change_pct"])
        @printf("Allocated memory change: %+.2f%%\n", result["allocated_change_pct"])
        @printf("Allocation count change: %+.2f%%\n", result["allocations_change_pct"])
        @printf("Final corpus loss delta: %+.6f\n", result["final_loss_delta"])
        if !result["same_run"] || !result["environment_comparable"]
            println("CAUTION: Cross-run or environment-unverified comparison; not a controlled regression conclusion.")
        end
    elseif command == "gate"
        length(args) == 4 || throw(ArgumentError("gate requires BASELINE_RUN CANDIDATE_RUN ENGINE BATCH"))
        base = PerformanceObservatory.find_run(runs, args[1])
        candidate = PerformanceObservatory.find_run(runs, args[2])
        batch = parse(Int, args[4])
        a = select_measurement(base, args[3], batch)
        b = select_measurement(candidate, args[3], batch)
        config = TOML.parsefile(joinpath(@__DIR__, "thresholds.toml"))
        status, alerts = gate_measurements(base, a, candidate, b;
                                           thresholds=config["thresholds"])
        println("Performance gate: ", status)
        foreach(a -> println(" - ", a), alerts)
        exit(status == "PASS" ? 0 : status == "FAIL" ? 1 : 2)
    else
        throw(ArgumentError("Unknown command: $command"))
    end
catch e
    showerror(stderr, e)
    println(stderr)
    exit(2)
end
