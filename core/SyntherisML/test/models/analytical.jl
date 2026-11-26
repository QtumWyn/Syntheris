@testset "Analytical logit gradients" begin
    logits = zeros(Float32, 3)

    gradients = SyntherisML.analytical_logit_gradients(logits, 1)

    @test isapprox(
        gradients,
        Float32[1/3, -2/3, 1/3];
            atol=1e-6
    )

    @test isapprox(
        gradients,
        SyntherisML.logit_gradients(logits, 1);
            atol=1e-6
    )
end

@testset "Analytical bias gradients" begin
    embeddings = Float32.([
        1 2
        3 4
        5 6
    ])

    weights = Float32.([
        1 0
        0 1
        1 1
    ])

    bias = Float32[0.5, -1.0, 2.0]

    analytical = SyntherisML.analytical_bias_gradients(
        embeddings, weights, bias, 1, 1
    )

    automatic = SyntherisML.bias_gradients(
        embeddings, weights, bias, 1, 1
    )

    @test isapprox(analytical, automatic; atol=1e-6)
    @test size(analytical) == size(bias)
    @test eltype(analytical) == Float32
    @test isapprox(sum(analytical), 0; atol=1e-6)
end

@testset "Analytical weight gradients" begin
    embeddings = Float32.([
        1 2
        3 4
        5 6
    ])

    weights = zeros(Float32, 3, 2)
    bias = zeros(Float32, 3)

    analytical = SyntherisML.analytical_weight_gradients(
        embeddings, weights, bias, 1, 1
    )

    automatic = SyntherisML.weight_gradients(
        embeddings, weights, bias, 1, 1
    )

    expected = Float32.([
        1   4/3
        -2  -8/3
        1   4/3
    ])

    @test size(analytical) == size(weights)
    @test eltype(analytical) == Float32
    @test isapprox(analytical, expected; atol=1e-6)
    @test isapprox(analytical, automatic; atol=1e-6)
end

@testset "Analytical embedding gradients" begin
    embeddings = zeros(Float32, 3, 2)

    weights = Float32.([
        1 0
        0 1
        1 1
    ])

    bias = zeros(Float32, 3)

    analytical = SyntherisML.analytical_embedding_gradients(
        embeddings, weights, bias, 1, 1
    )

    automatic = SyntherisML.embedding_gradients(
        embeddings, weights, bias, 1, 1
    )

    expected = Float32.([
        0    0
        2/3 -1/3
        0    0
    ])

    @test size(analytical) == size(embeddings)
    @test eltype(analytical) == Float32
    @test isapprox(analytical, expected; atol=1e-6)
    @test isapprox(analytical, automatic; atol=1e-6)
    @test all(iszero, analytical[[1, 3], :])
end

@testset "Full analytical model gradients" begin
    embeddings = Float32.([
        1 2
        3 4
        5 6
    ])

    weights = Float32.([
        1 0
        0 1
        1 1
    ])

    bias = Float32[0.5, -1.0, 2.0]

    analytical = SyntherisML.analytical_model_gradients(
        embeddings, weights, bias, 1, 1
    )

    automatic = SyntherisML.model_gradients(
        embeddings, weights, bias, 1, 1
    )

    @test length(analytical) == 3

    @test isapprox(
        analytical[1], automatic[1]; atol=1e-6
    )

    @test isapprox(
        analytical[2], automatic[2]; atol=1e-6
    )

    @test isapprox(
        analytical[3], automatic[3]; atol=1e-6
    )
end

@testset "Analytical gradients preserve inputs" begin
    embeddings = randn(Float32, 3, 2)
    weights = randn(Float32, 3, 2)
    bias = zeros(Float32, 3)

    original_e = copy(embeddings)
    original_w = copy(weights)
    original_b = copy(bias)

    grads = SyntherisML.analytical_model_gradients(
        embeddings, weights, bias, 1, 2
    )

    @test embeddings == original_e
    @test weights == original_w
    @test bias == original_b

    @test all(iszero, grads[1][[1, 3], :])
end

@testset "Analytical gradient input-target distinction" begin
    embeddings = Float32.([
        1 2
        3 4
        5 6
    ])

    weights = Float32.([
        1 0
        0 1
        1 1
    ])

    bias = Float32[0.5, -1.0, 2.0]

    token_id = 0
    target_id = 2

    analytical = SyntherisML.analytical_model_gradients(
        embeddings, weights, bias, token_id, target_id
    )

    automatic = SyntherisML.model_gradients(
        embeddings, weights, bias, token_id, target_id
    )

    @test isapprox(analytical[1], automatic[1]; atol=1e-6)
    @test isapprox(analytical[2], automatic[2]; atol=1e-6)
    @test isapprox(analytical[3], automatic[3]; atol=1e-6)

    # Input token 0 corresponds to Julia row 1.
    @test !all(iszero, analytical[1][1, :])

    # Other embedding rows must remain zero.
    @test all(iszero, analytical[1][2:3, :])
end

