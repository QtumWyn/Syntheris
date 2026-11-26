@testset "Negative log probability" begin
    @test SyntherisML.negative_log_probability(1.0) == 0.0

    @test isapprox(
        SyntherisML.negative_log_probability(0.5),
        0.6931471805599453
    )

    @test isapprox(
        SyntherisML.negative_log_probability(0.1),
        2.302585092994046
    )

    @test isapprox(
        SyntherisML.negative_log_probability(0.9),
        0.10536051565782628
    )
    @test isinf(SyntherisML.negative_log_probability(0.0))
end

@testset "Average negative log-likelihood" begin
    @test isapprox(
        SyntherisML.average_negative_log_likelihood(
            [0.9, 0.5, 0.3]
        ),
        0.6674935001812359
    )

    @test SyntherisML.average_negative_log_likelihood(
        [1.0, 1.0, 1.0]
    ) == 0.0

    @test isinf(
        SyntherisML.average_negative_log_likelihood(
            [0.5, 0.0, 0.9]
        )
    )
end

@testset "Transition probability collection" begin
    probabilities = Dict(
        'a' => Dict('b' => 0.75),
        'b' => Dict('a' => 1.0)
    )

    @test SyntherisML.collect_transition_probabilities(
        "aba", probabilities
    ) == [0.75, 1.0]

    @test SyntherisML.collect_transition_probabilities(
        "ac", probabilities
    ) == [0.0]

    @test SyntherisML.collect_transition_probabilities(
        "xy", probabilities
    ) == [0.0]
end

@testset "Text evaluation" begin
    probabilities = Dict(
        'a' => Dict('b' => 0.75),
        'b' => Dict('a' => 1.0)
    )

    @test isapprox(
        SyntherisML.evaluate_text("aba", probabilities),
        0.14384103622589045
    )

    @test isinf(
        SyntherisML.evaluate_text("ac", probabilities)
    )
end

