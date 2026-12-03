using Test
using CUDA
using Random
using SyntherisML

if !isdefined(Main, :gpu_batch_logit_gradients)
    include(joinpath(
        @__DIR__,
        "..", "..", "..", "..",
        "research", "experiments",
        "gpu_backward_003.jl"
    ))
end

CUDA.functional() || error("CUDA is not functional on this system")
CUDA.allowscalar(false)

@testset "Syntheris GPU softmax/backpropagation · 003" begin
    @testset "Extreme logits and repeated targets" begin
        # Columns include logits near 1000, ensuring the stable softmax matters.
        cpu_logits = Float32.([
            2 1000 -1  0
            1 1001  0 -5
            0 1002  1  3
        ])
        targets = [0, 2, 1, 2]
        expected = SyntherisML.batch_logit_gradients(cpu_logits, targets)
        gpu_logits = CuArray(cpu_logits)

        # Convenience path: validate CPU IDs and upload internally.
        result_gpu = gpu_batch_logit_gradients(gpu_logits, targets)
        result = Array(result_gpu)

        @test result_gpu isa CuArray
        @test size(result) == (3, 4)
        @test eltype(result) == Float32
        @test isapprox(result, expected; atol=1e-5, rtol=1e-5)
        @test maximum(abs.(sum(result; dims=1))) < 1e-5
        @test all(isfinite, result)
        @test Array(gpu_logits) == cpu_logits  # Input was not mutated.

        # Hot path: targets are validated/transferred once, then stay on GPU.
        gpu_targets = prepare_gpu_target_ids(targets, size(cpu_logits, 1))
        fast_result_gpu = gpu_batch_logit_gradients(gpu_logits, gpu_targets)
        @test gpu_targets isa CuArray
        @test eltype(gpu_targets) == Int32
        @test isapprox(Array(fast_result_gpu), expected; atol=1e-5, rtol=1e-5)
    end

    @testset "Seeded random minibatch" begin
        rng = MersenneTwister(42)
        vocab_size, batch_size = 65, 32
        cpu_logits = 5f0 .* randn(rng, Float32, vocab_size, batch_size)
        targets = rand(rng, 0:(vocab_size - 1), batch_size)
        expected = SyntherisML.batch_logit_gradients(cpu_logits, targets)
        gpu_targets = prepare_gpu_target_ids(targets, vocab_size)
        actual = Array(gpu_batch_logit_gradients(CuArray(cpu_logits), gpu_targets))

        @test size(actual) == size(expected)
        @test isapprox(actual, expected; atol=1e-5, rtol=1e-5)
        @test maximum(abs.(sum(actual; dims=1))) < 1e-5
        @test all(isfinite, actual)
    end

    @testset "Single-example batch and zero-based IDs" begin
        cpu_logits = Float32.([3; -2; 1])
        cpu_logits = reshape(cpu_logits, 3, 1)
        targets = [0]
        expected = SyntherisML.batch_logit_gradients(cpu_logits, targets)
        actual = Array(gpu_batch_logit_gradients(CuArray(cpu_logits), targets))
        @test isapprox(actual, expected; atol=1e-6, rtol=1e-6)
        @test size(actual) == (3, 1)
    end

    @testset "Argument validation" begin
        normal_gpu_logits = CuArray(zeros(Float32, 3, 2))
        @test_throws ArgumentError gpu_batch_logit_gradients(normal_gpu_logits, [0])
        @test_throws ArgumentError gpu_batch_logit_gradients(normal_gpu_logits, [-1, 0])
        @test_throws ArgumentError gpu_batch_logit_gradients(normal_gpu_logits, [3, 0])
        @test_throws ArgumentError gpu_batch_logit_gradients(normal_gpu_logits, Int[])
        @test_throws ArgumentError gpu_batch_logit_gradients(
            CuArray(zeros(Float32, 0, 2)), [0, 0],
        )
        @test_throws ArgumentError gpu_batch_logit_gradients(
            CuArray(zeros(Float32, 3, 0)), Int[],
        )
        @test_throws ArgumentError gpu_batch_logit_gradients(
            normal_gpu_logits, CuArray(Int32[0]),
        )
    end
end

include(joinpath(
    @__DIR__, "..", "..", "..", "..",
    "research", "experiments",
    "gpu_output_gradients_004.jl"
))

@testset "GPU output gradients · 004" begin

    embeddings = Float32.([
        0.2 -0.5
        -0.3  0.8
        0.6  0.1
        0.4 -0.2
    ])

    weights = Float32.([
        0.2  0.3
        -0.4  0.1
        0.7 -0.5
        -0.2  0.9
    ])

    bias = Float32.([0.1, -0.1, 0.2, 0.05])

    # Zero-based token IDs.
    # Token 0 repeats deliberately.
    inputs  = [0, 2, 0, 3]
    targets = [1, 2, 3, 0]

    # CPU reference
    expected = SyntherisML.vectorized_output_gradients(
        embeddings, weights, bias,
        inputs, targets
    )

    batch_embeddings = permutedims(
        embeddings[inputs .+ 1, :]
    )

    cpu_logits = weights * batch_embeddings .+
    reshape(bias, :, 1)

    cpu_logit_grads = SyntherisML.batch_logit_gradients(
        cpu_logits, targets
    )

    # GPU calculation
    gpu_result = gpu_output_gradients(
        CuArray(cpu_logit_grads),
        CuArray(batch_embeddings)
    )

    recovered_weights = Array(gpu_result.weight_grads)
    recovered_bias = Array(gpu_result.bias_grads)

    @test gpu_result.weight_grads isa CuArray
    @test gpu_result.bias_grads isa CuArray

    @test size(recovered_weights) == size(weights)
    @test size(recovered_bias) == size(bias)

    @test eltype(recovered_weights) == Float32
    @test eltype(recovered_bias) == Float32

    @test isapprox(
        recovered_weights,
        expected.weight_grads;
            atol=1e-5,
            rtol=1e-5
    )

    @test isapprox(
        recovered_bias,
        expected.bias_grads;
            atol=1e-5,
            rtol=1e-5
    )

    @test all(isfinite, recovered_weights)
    @test all(isfinite, recovered_bias)

    # Validation
    @test_throws DimensionMismatch SyntherisML.gpu_output_gradients(
        CUDA.zeros(Float32, 4, 3),
        CUDA.zeros(Float32, 2, 2)
    )

    @test_throws ArgumentError SyntherisML.gpu_output_gradients(
        CUDA.zeros(Float32, 4, 0),
        CUDA.zeros(Float32, 2, 0)
    )
end
