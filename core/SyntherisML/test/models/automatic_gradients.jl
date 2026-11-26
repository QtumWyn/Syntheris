@testset "Neural logit gradients" begin
    logits = Float32[2, 1, 0]

    gradients = SyntherisML.logit_gradients(logits, 0)

    @test length(gradients) == 3
    @test all(isfinite, gradients)
    @test gradients[1] < 0
    @test gradients[2] > 0
    @test gradients[3] > 0
    @test isapprox(sum(gradients), 0.0; atol=1e-6)
end

@testset "Neural bias gradients" begin
    embeddings = zeros(Float32, 3, 2)
    weights = zeros(Float32, 3, 2)
    bias = zeros(Float32, 3)

    gradients = SyntherisML.bias_gradients(
        embeddings, weights, bias, 0, 1
    )

    @test length(gradients) == 3
    @test all(isfinite, gradients)

    @test isapprox(
        gradients,
        Float32[1/3, -2/3, 1/3];
            atol=1e-6
    )
end

@testset "Neural weight gradients" begin
    embeddings = Float32.([
        1 2
        3 4
        5 6
    ])

    weights = zeros(Float32, 3, 2)
    bias = zeros(Float32, 3)

    gradients = SyntherisML.weight_gradients(
        embeddings, weights, bias, 1, 1
    )

    @test size(gradients) == (3, 2)
    @test all(isfinite, gradients)

    expected = Float32.([
        1   4/3
        -2  -8/3
        1   4/3
    ])

    @test isapprox(gradients, expected; atol=1e-6)
    @test weights == zeros(Float32, 3, 2)
end

@testset "Neural embedding gradients" begin
    embeddings = zeros(Float32, 3, 2)

    weights = Float32.([
        1 0
        0 1
        1 1
    ])

    bias = zeros(Float32, 3)

    gradients = SyntherisML.embedding_gradients(
        embeddings, weights, bias, 1, 1
    )

    expected = zeros(Float32, 3, 2)
    expected[2, :] .= Float32[2/3, -1/3]

    @test size(gradients) == (3, 2)
    @test all(isfinite, gradients)
    @test isapprox(gradients, expected; atol=1e-6)
    @test embeddings == zeros(Float32, 3, 2)
end

@testset "Full neural model gradients" begin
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

    token_id = 1
    target_id = 1

    embedding_grads, weight_grads, bias_grads =
    SyntherisML.model_gradients(
        embeddings, weights, bias, token_id, target_id
    )

    @test size(embedding_grads) == size(embeddings)
    @test size(weight_grads) == size(weights)
    @test size(bias_grads) == size(bias)

    @test all(isfinite, embedding_grads)
    @test all(isfinite, weight_grads)
    @test all(isfinite, bias_grads)

    @test isapprox(
        embedding_grads,
        SyntherisML.embedding_gradients(
            embeddings, weights, bias, token_id, target_id
        )
    )

    @test isapprox(
        weight_grads,
        SyntherisML.weight_gradients(
            embeddings, weights, bias, token_id, target_id
        )
    )

    @test isapprox(
        bias_grads,
        SyntherisML.bias_gradients(
            embeddings, weights, bias, token_id, target_id
        )
    )
end

