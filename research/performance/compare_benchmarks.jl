#!/usr/bin/env julia
include("KernelPerformance.jl")
using .KernelPerformance

function usage(io=stdout)
    println(io, """
    Syntheris kernel benchmark tooling

      julia research/performance/compare_benchmarks.jl compare BASELINE.toml CANDIDATE.toml [options]
      julia research/performance/compare_benchmarks.jl gate BASELINE_ID CANDIDATE.toml [options]
      julia research/performance/compare_benchmarks.jl export [HISTORY_DIR] [OUTPUT_DIR]

    Options: --allocation-only  --implementation=NAME  --tolerance=0.15  --minimum-samples=10
    Exit codes: 0 pass/success, 1 regression, 2 inconclusive/invalid input.
    Registered baseline: zero_heap_ascension_029 (preallocated trials only).
    """)
end

function main(args)
    isempty(args) && (usage(); return 0)
    args[1] in ("help", "--help", "-h") && (usage(); return 0)
    command = args[1]
    if command == "export"
        length(args) <= 3 || throw(ArgumentError("export accepts history and output directories"))
        dir = length(args) >= 2 ? args[2] : joinpath(@__DIR__, "kernel_history")
        out = length(args) >= 3 ? args[3] : joinpath(@__DIR__, "dashboard")
        result = export_kernel_observatory(load_kernel_history(dir); output_dir=out)
        println("HTML: ", result.html, "\nCSV: ", result.csv, "\nTrials: ", result.trials)
        return 0
    end
    command in ("compare", "gate") || throw(ArgumentError("Unknown command: $command"))
    length(args) >= 3 || throw(ArgumentError("Expected baseline and candidate"))
    allocation_only = false
    implementation = nothing
    timing_tolerance = 0.15
    minimum_samples = 10
    for arg in args[4:end]
        if arg == "--allocation-only"
            allocation_only = true
        elseif startswith(arg, "--implementation=")
            implementation = split(arg, '='; limit=2)[2]
        elseif startswith(arg, "--tolerance=")
            timing_tolerance = parse(Float64, split(arg, '='; limit=2)[2])
        elseif startswith(arg, "--minimum-samples=")
            minimum_samples = parse(Int, split(arg, '='; limit=2)[2])
        else
            throw(ArgumentError("Unknown option: $arg"))
        end
    end
    baseline = if command == "gate"
        registered = load_registered_baseline(args[2])
        implementation === nothing || implementation == registered.implementation || throw(ArgumentError("Cannot change registered implementation"))
        implementation = registered.implementation
        registered.run
    else
        load_benchmark(args[2])
    end
    candidate = load_benchmark(args[3])
    report = compare_benchmarks(baseline, candidate; implementation, timing_tolerance, minimum_samples)
    return print_regression_report(report; allocation_only)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    code = try
        main(ARGS)
    catch err
        err isa InterruptException && rethrow()
        showerror(stderr, err)
        println(stderr)
        2
    end
    exit(code)
end
