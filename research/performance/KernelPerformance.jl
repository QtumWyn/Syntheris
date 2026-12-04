module KernelPerformance

using TOML, Printf, SHA

# This is the implementation supplied by the developer in Lesson 27.5B.
include("baseline_comparison.jl")
include("benchmark_loader.jl")
include("environment_validation.jl")
include("benchmark_matching.jl")
include("regression_report.jl")

export load_benchmark, normalize_benchmark, match_benchmarks,
       compare_environment, compare_benchmarks, print_regression_report,
       regression_exit_code, load_registered_baseline, export_kernel_observatory,
       load_kernel_history

end
