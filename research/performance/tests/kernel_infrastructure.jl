using Test, TOML, SHA
include(joinpath(@__DIR__,"..","KernelPerformance.jl"))
using .KernelPerformance
const KP = KernelPerformance

function fixture029(; samples=20, time_ns=1000.0, bytes=0, allocations=0, cpu="arrowlake-s", layouts=("token_first","dimension_first"))
    rows = Dict{String,Any}[]
    for layout in layouts, mode in (false,true)
        trial = Dict{String,Any}("median_ns"=>time_ns,"memory_bytes"=>bytes,
            "allocations"=>allocations,"samples"=>samples,"implementation"=>"preallocated")
        conventional = merge(trial,Dict("implementation"=>"conventional","memory_bytes"=>480,"allocations"=>2))
        push!(rows,Dict{String,Any}("precision"=>"Float32","vocabulary_size"=>65,
            "batch_size"=>256,"embedding_dim"=>32,"context_length"=>8,"hidden_units"=>128,
            "layout"=>layout,"shuffle"=>mode,"dataset_size"=>4103,"epochs"=>100,
            "parameter_count"=>43361,"preallocated"=>trial,"conventional"=>conventional))
    end
    return Dict{String,Any}("experiment"=>"029","model_version"=>"0.2","seed"=>42,
        "architecture"=>"x86_64","cpu"=>cpu,"julia_version"=>"1.13.4","julia_threads"=>1,
        "blas_threads"=>8,"blas_config"=>"OpenBLAS","benchmarktools_version"=>"1.8.0",
        "configurations"=>rows)
end

@testset "Kernel performance infrastructure" begin
    raw = fixture029()
    baseline = normalize_benchmark(raw)
    @test length(baseline.trials) == 8
    @test baseline.experiment == "029"
    @test length(match_benchmarks(baseline,baseline;implementation="preallocated").pairs) == 4
    @test regression_exit_code(compare_benchmarks(baseline,baseline)) == 0
    @testset "Matching is by identity, not ordering or metrics" begin
        candidate = fixture029(time_ns=900.0)
        reverse!(candidate["configurations"])
        report = compare_benchmarks(baseline,normalize_benchmark(candidate);implementation="preallocated")
        @test length(report.rows) == 4
        @test all(r -> r.comparison.speedup ≈ 1000/900,report.rows)
        @test regression_exit_code(report) == 0
        incomplete = normalize_benchmark(fixture029(layouts=("token_first",)))
        report = compare_benchmarks(baseline,incomplete;implementation="preallocated")
        @test length(report.missing) == 2
        @test regression_exit_code(report) == 2
        @test length(compare_benchmarks(incomplete,baseline;implementation="preallocated").added) == 2
        duplicate = deepcopy(raw)
        push!(duplicate["configurations"],deepcopy(first(duplicate["configurations"])))
        @test_throws ArgumentError normalize_benchmark(duplicate)
        different = deepcopy(raw)
        different["configurations"][1]["epochs"] = 99
        @test length(match_benchmarks(baseline,normalize_benchmark(different)).missing) == 2
    end
    @testset "Independent memory and timing screening" begin
        slow = normalize_benchmark(fixture029(time_ns=1200))
        fast_but_allocating = normalize_benchmark(fixture029(time_ns=500,bytes=64,allocations=1))
        short = normalize_benchmark(fixture029(samples=3))
        @test regression_exit_code(compare_benchmarks(baseline,slow)) == 1
        @test regression_exit_code(compare_benchmarks(baseline,slow);allocation_only=true) == 0
        @test regression_exit_code(compare_benchmarks(baseline,fast_but_allocating)) == 1
        @test regression_exit_code(compare_benchmarks(baseline,fast_but_allocating);allocation_only=true) == 1
        @test regression_exit_code(compare_benchmarks(baseline,short)) == 2
        @test regression_exit_code(compare_benchmarks(baseline,short);allocation_only=true) == 0
        short_regression = normalize_benchmark(fixture029(samples=3,bytes=64,allocations=1))
        @test regression_exit_code(compare_benchmarks(baseline,short_regression)) == 1
    end
    @testset "Environment checks" begin
        other = normalize_benchmark(fixture029(cpu="other"))
        report = compare_benchmarks(baseline,other)
        @test all(r -> r.comparison === nothing,report.rows)
        @test all(r -> r.environment.status === :incompatible,report.rows)
        @test regression_exit_code(report;allocation_only=true) == 2
        unknown = deepcopy(raw)
        delete!(unknown,"benchmarktools_version")
        report = compare_benchmarks(baseline,normalize_benchmark(unknown))
        @test all(r -> r.environment.status === :unknown,report.rows)
        @test regression_exit_code(report) == 2
    end
    @testset "Validation and historical normalization" begin
        missing = deepcopy(raw)
        delete!(missing["configurations"][1],"layout")
        @test_throws ArgumentError normalize_benchmark(missing)
        negative = fixture029(bytes=-1)
        @test_throws ArgumentError normalize_benchmark(negative)
        invalid = fixture029(time_ns=NaN)
        @test_throws ArgumentError normalize_benchmark(invalid)
        old = Dict{String,Any}("median_ns"=>1000.0,"allocations"=>0,"allocated_bytes"=>0,"samples"=>20)
        @test KP.normalize_trial(old)["memory_bytes"] == 0
        @test_throws ArgumentError KP.normalize_trial(merge(old,Dict("memory_bytes"=>1)))
        @test !haskey(old,"memory_bytes")
    end
    @testset "Registry and Observatory export" begin
        mktempdir() do dir
            path = joinpath(dir,"record.toml")
            open(path,"w") do io
                TOML.print(io,raw)
            end
            digest = bytes2hex(sha256(read(path)))
            registry = joinpath(dir,"registry.toml")
            entry = Dict("path"=>"record.toml","sha256"=>digest,"experiment"=>"029",
                "configurations"=>4,"implementation"=>"preallocated","zero_heap"=>true)
            open(registry,"w") do io
                TOML.print(io,Dict("schema_version"=>1,"baselines"=>Dict("test"=>entry)))
            end
            registered = load_registered_baseline("test";registry)
            @test registered.implementation == "preallocated"
            @test length(registered.run.trials) == 8
            out = export_kernel_observatory([registered.run];output_dir=dir)
            @test isfile(out.html)
            @test isfile(out.csv)
            @test out.trials == 8
            @test length(readlines(out.csv)) == 9
            @test occursin("Kernel Performance Observatory",read(out.html,String))
            @test print_regression_report(IOBuffer(),compare_benchmarks(baseline,registered.run)) == 0
            open(path,"a") do io
                println(io,"# changed")
            end
            @test_throws ArgumentError load_registered_baseline("test";registry)
        end
    end
end

# Exercise real historical records if present, without changing any history.
@testset "Uploaded-history compatibility" begin
    dir = joinpath(@__DIR__,"..","kernel_history")
    expected_counts = Dict("021A"=>28,"021B"=>36,"022"=>8,"023"=>18,"024"=>46,"025"=>104,
        "026"=>60,"027"=>144,"028"=>72,"029"=>16)
    if isdir(dir)
        runs = load_kernel_history(dir)
        for run in runs
            @test !isempty(run.trials)
            @test length(KP.index_trials(run)) == length(run.trials)
            haskey(expected_counts,run.experiment) && @test length(run.trials) == expected_counts[run.experiment]
        end
        if isfile(joinpath(dir,"20261203-012359-zero-heap-ascension-029.toml"))
            baseline = load_registered_baseline("zero_heap_ascension_029")
            report = compare_benchmarks(baseline.run,baseline.run;implementation=baseline.implementation)
            @test length(report.rows) == 8
            @test regression_exit_code(report) == 2
            @test regression_exit_code(report;allocation_only=true) == 0
        end
    else
        @info "No local kernel_history directory; real-record tests skipped"
    end
end
