@testset "Neural token loss" begin
    embeddings = zeros(Float32, 3, 2)
    weights = zeros(Float32, 3, 2)
    bias = zeros(Float32, 3)

    @test isapprox(
        SyntherisML.neural_token_loss(
            embeddings, weights, bias, 0, 1
        ),
        log(3)
    )

    @test isapprox(
        SyntherisML.neural_token_loss(
            embeddings, weights, bias, 1, 2
        ),
        log(3)
    )

    @test isapprox(
        SyntherisML.neural_token_loss(
            embeddings, weights, bias, 2, 0
        ),
        log(3)
    )
end

@testset "LogSumExp" begin
    @test isapprox(
        SyntherisML.logsumexp(Float32[0, 0, 0]),
        log(3)
    )

    @test isapprox(
        SyntherisML.logsumexp(Float32[1000, 1001, 1002]),
        1002.407606;
            atol=1e-4
    )

    @test isapprox(
        SyntherisML.logsumexp(Float32[0, -1000]),
        0.0
    )
end

@testset "Stable cross-entropy" begin
    @test isapprox(
        SyntherisML.cross_entropy_loss(
            Float32[0, 0, 0], 1
        ),
        log(3)
    )

    @test isapprox(
        SyntherisML.cross_entropy_loss(
            Float32[2, 1, 0], 0
        ),
        0.4076059644
    )

    @test isapprox(
        SyntherisML.cross_entropy_loss(
            Float32[0, -1000], 1
        ),
        1000.0
    )
end

