
using Test

include("../baseline_comparison.jl")

function mock_trial(
median_ns;
allocations=0,
memory_bytes=0,
samples=20
)
    return Dict{String, Any}(
        "median_ns" => median_ns,
        "allocations" => allocations,
        "memory_bytes" => memory_bytes,
        "samples" => samples
    )
end

@testset "Performance baseline comparison" begin

    baseline = mock_trial(1000.0)

    @testset "Performance improvement" begin

        result = compare_performance_trials(
            baseline,
            mock_trial(500.0)
        )

        @test result.speedup ≈ 2.0
        @test result.runtime_change ≈ -0.5
        @test result.allocation_delta == 0
        @test result.memory_delta == 0
        @test !result.allocation_regression
        @test result.timing_status === :within_tolerance

    end

    @testset "Unchanged performance" begin

        result = compare_performance_trials(
            baseline, baseline
        )

        @test result.speedup == 1.0
        @test result.runtime_change == 0.0
        @test !result.allocation_regression
        @test result.timing_status === :within_tolerance

    end

    @testset "Timing regression" begin

        result = compare_performance_trials(
            baseline,
            mock_trial(1250.0)
        )

        @test result.speedup ≈ 0.8
        @test result.runtime_change ≈ 0.25
        @test result.timing_status === :regression
        @test !result.allocation_regression

    end

    @testset "Timing tolerance boundary" begin

        for runtime in (1100.0, 1150.0)

            result = compare_performance_trials(
                baseline,
                mock_trial(runtime);
                    timing_tolerance=0.15
            )

            @test result.timing_status === :within_tolerance

        end

        result = compare_performance_trials(
            baseline,
            mock_trial(1151.0);
                timing_tolerance=0.15
        )

        @test result.timing_status === :regression

    end

    @testset "ZERO HEAP regression" begin

        result = compare_performance_trials(
            baseline,
            mock_trial(
                500.0;
                allocations=1,
                memory_bytes=64
            )
        )

        @test result.speedup ≈ 2.0
        @test result.allocation_delta == 1
        @test result.memory_delta == 64
        @test result.allocation_regression
        @test result.timing_status === :within_tolerance

    end

    @testset "Memory improvement" begin

        previous = mock_trial(
            1000.0;
                allocations=109,
                memory_bytes=56352
        )

        result = compare_performance_trials(
            previous, baseline
        )

        @test result.allocation_delta == -109
        @test result.memory_delta == -56352
        @test !result.allocation_regression

    end

    @testset "Independent memory metrics" begin

        previous = mock_trial(
            1000.0;
                allocations=2,
                memory_bytes=128
        )

        candidate = mock_trial(
            1000.0;
                allocations=1,
                memory_bytes=256
        )

        result = compare_performance_trials(
            previous, candidate
        )

        @test result.allocation_delta == -1
        @test result.memory_delta == 128
        @test result.allocation_regression

    end

    @testset "Insufficient timing samples" begin

        short_trial = mock_trial(
            2000.0;
                samples=3,
                allocations=1,
                memory_bytes=64
        )

        result = compare_performance_trials(
            baseline, short_trial
        )

        @test result.speedup ≈ 0.5
        @test result.timing_status === :insufficient_samples
        @test result.allocation_regression

        result = compare_performance_trials(
            short_trial, baseline
        )

        @test result.timing_status === :insufficient_samples

        result = compare_performance_trials(
            baseline,
            mock_trial(1250.0; samples=10)
        )

        @test result.timing_status === :regression

    end

    @testset "Invalid benchmark records" begin

        for runtime in (0.0, -1.0, Inf, NaN)

            @test_throws ArgumentError compare_performance_trials(
                baseline,
                mock_trial(runtime)
            )

        end

        @test_throws ArgumentError compare_performance_trials(
            baseline,
            mock_trial(1000.0; allocations=-1)
        )

        @test_throws ArgumentError compare_performance_trials(
            baseline,
            mock_trial(1000.0; memory_bytes=-1)
        )

        @test_throws ArgumentError compare_performance_trials(
            baseline,
            mock_trial(1000.0; samples=0)
        )

        @test_throws ArgumentError compare_performance_trials(
            baseline,
            Dict("median_ns" => 1000.0)
        )

        @test_throws ArgumentError compare_performance_trials(
            baseline, baseline;
                timing_tolerance=-0.1
        )

        @test_throws ArgumentError compare_performance_trials(
            baseline, baseline;
                timing_tolerance=NaN
        )

        @test_throws ArgumentError compare_performance_trials(
            baseline, baseline;
                minimum_samples=0
        )

    end

    @testset "Input preservation" begin

        original = deepcopy(baseline)

        compare_performance_trials(
            baseline, mock_trial(800.0)
        )

        @test baseline == original

    end

end
