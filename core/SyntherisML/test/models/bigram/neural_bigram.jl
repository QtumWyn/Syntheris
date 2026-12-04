@testset "Neural embedding initialization" begin
    embeddings = SyntherisML.initialize_embeddings(60, 16)

    @test size(embeddings) == (60, 16)
    @test eltype(embeddings) == Float32
    @test length(embeddings) == 960
    @test all(isfinite, embeddings)
end

@testset "Neural embedding lookup" begin
    embeddings = Float32.([
        1 2 3
        4 5 6
        7 8 9
    ])
    @test SyntherisML.get_embedding(
        embeddings, 0
    ) == Float32[1, 2, 3]

    @test SyntherisML.get_embedding(
        embeddings, 1
    ) == Float32[4, 5, 6]

    @test SyntherisML.get_embedding(
        embeddings, 2
    ) == Float32[7, 8, 9]

    @test length(
        SyntherisML.get_embedding(embeddings, 0)
    ) == 3
end

@testset "Neural output initialization" begin
    weights, bias = SyntherisML.initialize_output_layer(16, 60)

    @test size(weights) == (60, 16)
    @test length(bias) == 60

    @test eltype(weights) == Float32
    @test eltype(bias) == Float32

    @test all(iszero, bias)
    @test all(isfinite, weights)
end

@testset "Neural forward pass" begin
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

    bias = Float32.([0.5, -1.0, 2.0])

    logits = SyntherisML.forward_logits(
        embeddings, weights, bias, 1
    )

    @test logits == Float32.([3.5, 3.0, 9.0])
    @test length(logits) == 3
    @test eltype(logits) == Float32
end

@testset "Neural softmax" begin
    probabilities = SyntherisML.softmax(
        Float32[1, 2, 3]
    )

    @test isapprox(sum(probabilities), 1.0)
    @test all(p -> 0.0 <= p <= 1.0, probabilities)
    @test probabilities[3] > probabilities[2] > probabilities[1]

    large_logits = SyntherisML.softmax(
        Float32[1000, 1001, 1002]
    )

    @test all(isfinite, large_logits)
    @test isapprox(sum(large_logits), 1.0)

    @test isapprox(
        large_logits,
        probabilities
    )
end

@testset "Neural next-token probabilities" begin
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

    probabilities = SyntherisML.predict_next_probabilities(
        embeddings, weights, bias, 1
    )

    @test length(probabilities) == 3
    @test isapprox(sum(probabilities), 1.0)
    @test all(isfinite, probabilities)
    @test argmax(probabilities) == 3
end

