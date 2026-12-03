using Test
include(joinpath(@__DIR__, "..", "PerformanceObservatory.jl"))
using .PerformanceObservatory

@testset "Performance Observatory" begin
    runs = load_runs(joinpath(@__DIR__, "..", "history"))
    @test length(runs) == 7
    @test length(flatten_runs(runs)) == 57
    @test all(validate_run, runs)
    target = PerformanceObservatory.find_run(runs, "20261130-workspace-vs-fused")
    @test length(target["measurements"]) == 10
    base = select_measurement(target, "fused_vectorized", 256)
    candidate = select_measurement(target, "workspace", 256)
    comparison = compare_measurements(target, base, target, candidate)
    @test comparison["speedup"] < 1
    @test isapprox(comparison["allocated_change_pct"], -66.73; atol=0.1)
    @test comparison["allocations_change_pct"] < -80
    @test_throws ArgumentError select_measurement(target, "fused_vectorized", 999)
    @test_throws ArgumentError compare_measurements(
        target, select_measurement(target, "fused_vectorized", 32),
        target, select_measurement(target, "workspace", 256))
    @test validate_run(target)
    @test occursin("run_id", PerformanceObservatory.jsonencode(target))
    @test length(PerformanceObservatory.flatten_runs([target])) == 10
end

@testset "GPU forward crossover ledger" begin
    gpu_runs = load_gpu_runs(joinpath(@__DIR__, "..", "gpu_history"))
    @test length(gpu_runs) == 1
    gpu_run = only(gpu_runs)
    @test validate_gpu_run(gpu_run)
    @test length(gpu_run["measurements"]) == 5
    @test length(flatten_gpu_runs(gpu_runs)) == 5
    @test gpu_run["operation"]["cpu_gpu_parity_assertions_passed"] == 15
    @test all(m -> m["parity_passed"], gpu_run["measurements"])
    @test isapprox(maximum(m["gpu_speedup_reported"] for m in gpu_run["measurements"]), 50.55; atol=1e-6)
    @test first(filter(m -> m["gpu_speedup_reported"] > 1, gpu_run["measurements"]))["vocab_size"] == 512
    @test gpu_run["environment"]["blas_threads"] == 10
    @test gpu_run["operation"]["data_resident_on_device"] === true
    @test occursin("gpu_forward_crossover", PerformanceObservatory.jsonencode(gpu_run))
    mktempdir() do dir
        csv = write_gpu_csv(gpu_runs, joinpath(dir, "gpu_forward.csv"))
        @test isfile(csv)
        @test length(readlines(csv)) == 6  # header plus 5 configurations
        invalid = deepcopy(gpu_run)
        push!(invalid["measurements"], deepcopy(first(invalid["measurements"])))
        @test_throws ArgumentError validate_gpu_run(invalid)
    end
end
