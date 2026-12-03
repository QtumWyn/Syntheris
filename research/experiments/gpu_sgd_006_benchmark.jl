# Compare CPU / GPU SGD parameter-update latency (no transfers timed).
# Each timed evaluation starts with fresh parameter buffers; the reset is excluded.
using CUDA
using SyntherisML
using BenchmarkTools
using Random
using Printf
using Statistics

CUDA.functional() || error("No functional NVIDIA GPU found")
CUDA.allowscalar(false)
isdefined(SyntherisML, :gpu_sgd_model_step!) || error(
    "Define SyntherisML.gpu_sgd_model_step! before benchmarking."
)

function cpu_sgd_reference!(E, W, b, dE, dW, db, eta)::Nothing
    alpha = eltype(E)(eta)
    E .-= alpha .* dE
    W .-= alpha .* dW
    b .-= alpha .* db
    return nothing
end

# Avoid nesting CUDA.@sync directly inside BenchmarkTools.@benchmark.
function gpu_sgd_synced!(E, W, b, dE, dW, db, eta)::Nothing
    CUDA.@sync begin
        SyntherisML.gpu_sgd_model_step!(E, W, b, dE, dW, db, eta)
    end
    return nothing
end

rng = MersenneTwister(42)
eta = 0.025f0
configurations = [(3, 2), (65, 16), (512, 128), (2048, 256), (4096, 512)]

println("=== SYNTHERIS GPU SGD BENCHMARK 006 ===")
println("Device: ", CUDA.device())
println("Julia: ", VERSION, " | Julia threads: ", Threads.nthreads())
println("CUDA precision: Float32 | Samples: 20 | Evaluations/sample: 1")
println("No CPU↔GPU transfers are timed. Gradient creation and parameter copies are excluded.")
println("GPU measurements include launch and synchronization overhead.")
println("\n    V     D      CPU (μs)     GPU (μs)   GPU speedup")

for (V, D) in configurations
    E0 = randn(rng, Float32, V, D)
    W0 = randn(rng, Float32, V, D)
    b0 = randn(rng, Float32, V)
    dE = randn(rng, Float32, V, D) .* 0.1f0
    dW = randn(rng, Float32, V, D) .* 0.1f0
    db = randn(rng, Float32, V) .* 0.1f0

    Eg, Wg, bg = CuArray(E0), CuArray(W0), CuArray(b0)
    dEg, dWg, dbg = CuArray(dE), CuArray(dW), CuArray(db)

    # Numerical parity check before collecting any benchmark timings.
    Echeck, Wcheck, bcheck = copy(E0), copy(W0), copy(b0)
    cpu_sgd_reference!(Echeck, Wcheck, bcheck, dE, dW, db, eta)
    gpu_sgd_synced!(Eg, Wg, bg, dEg, dWg, dbg, eta)
    isapprox(Array(Eg), Echeck; atol=2e-6, rtol=2e-6) || error("E parity failed at V=$V D=$D")
    isapprox(Array(Wg), Wcheck; atol=2e-6, rtol=2e-6) || error("W parity failed at V=$V D=$D")
    isapprox(Array(bg), bcheck; atol=2e-6, rtol=2e-6) || error("b parity failed at V=$V D=$D")

    # Restore the GPU baseline after the one-time parity validation above.
    Eg, Wg, bg = CuArray(E0), CuArray(W0), CuArray(b0)
    CUDA.synchronize()

    cpu_trial = @benchmark cpu_sgd_reference!(
        e, w, bb, $dE, $dW, $db, $eta
    ) setup=(e=copy($E0); w=copy($W0); bb=copy($b0)) evals=1 samples=20

    gpu_trial = @benchmark gpu_sgd_synced!(
        e, w, bb, $dEg, $dWg, $dbg, $eta
    ) setup=(e=copy($Eg); w=copy($Wg); bb=copy($bg); CUDA.synchronize()) evals=1 samples=20

    cpu_us = median(cpu_trial).time / 1e3
    gpu_us = median(gpu_trial).time / 1e3
    @printf("%5d %5d %13.3f %13.3f %13.3fx\n", V, D, cpu_us, gpu_us, cpu_us / gpu_us)
end

println("\nSGD update benchmarks complete. 🦇💜")
