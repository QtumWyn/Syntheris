@testset "Neural token sampling" begin
    rng = MersenneTwister(42)

    @test SyntherisML.sample_next_token(
        Float32[1, 0, 0], rng
    ) == 0

    @test SyntherisML.sample_next_token(
        Float32[0, 1, 0], rng
    ) == 1

    @test SyntherisML.sample_next_token(
        Float32[0, 0, 1], rng
    ) == 2
end

@testset "Neural autoregressive generation" begin
    embeddings = zeros(Float32, 1, 2)
    weights = zeros(Float32, 1, 2)
    bias = zeros(Float32, 1)

    tokens = SyntherisML.generate_neural_tokens(
        embeddings, weights, bias,
        0, 5, MersenneTwister(42)
    )

    @test tokens == [0, 0, 0, 0, 0, 0]
    @test length(tokens) == 6

    @test SyntherisML.generate_neural_tokens(
        embeddings, weights, bias,
        0, 0, MersenneTwister(42)
    ) == [0]

    @test_throws ArgumentError SyntherisML.generate_neural_tokens(
        embeddings, weights, bias,
        0, -1, MersenneTwister(42)
    )
end

