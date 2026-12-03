# Standalone Lesson 25.7 experiment (not included by the test runner).
using CUDA
using SyntherisML
using Test
using Printf

CUDA.functional() || error("No functional NVIDIA GPU found")
CUDA.allowscalar(false)

isdefined(SyntherisML, :gpu_sgd_model_step!) || error(
    "Define SyntherisML.gpu_sgd_model_step! in your model first."
)

println("=== SYNTHERIS GPU SGD EXPERIMENT 006 ===")
println("Device: ", CUDA.device())

# A previous gradient calculation already produced these averaged gradients.
E0 = Float32.([
     0.2 -0.4
     0.1  0.3
    -0.6  0.9
])
W0 = Float32.([
     1.0  0.0
    -0.5  1.0
     0.4 -0.2
])
b0 = Float32.([0.05, -0.10, 0.20])

dE0 = Float32.([
     1.5 -1.25
     0.0  0.00
    -0.5  2.00
])
dW0 = Float32.([
     0.50 -0.25
    -1.00  0.50
     0.25  1.50
])
db0 = Float32.([0.10, -0.20, 0.30])

eta = 0.1f0
E, W, b = CuArray(E0), CuArray(W0), CuArray(b0)
dE, dW, db = CuArray(dE0), CuArray(dW0), CuArray(db0)

result = SyntherisML.gpu_sgd_model_step!(E, W, b, dE, dW, db, eta)
CUDA.synchronize()

expected_E = E0 .- eta .* dE0
expected_W = W0 .- eta .* dW0
expected_b = b0 .- eta .* db0

@test result === nothing
@test E isa CuArray && W isa CuArray && b isa CuArray
@test isapprox(Array(E), expected_E; atol=1e-6, rtol=1e-6)
@test isapprox(Array(W), expected_W; atol=1e-6, rtol=1e-6)
@test isapprox(Array(b), expected_b; atol=1e-6, rtol=1e-6)
@test Array(dE) == dE0 && Array(dW) == dW0 && Array(db) == db0

println("\nUpdated embedding table:")
display(Array(E))
println("\nUpdated output weights:")
display(Array(W))
println("\nUpdated bias:")
display(Array(b))
println("\nGPU SGD parameter-update parity verified! 🦇💜⚡")
