@testset "Bigram counting" begin
    @test SyntherisML.build_bigram_counts("banana") == Dict(
        'b' => Dict('a' => 1),
        'a' => Dict('n' => 2),
        'n' => Dict('a' => 2)
    )

    @test SyntherisML.build_bigram_counts("aaaa") == Dict(
        'a' => Dict('a' => 3)
    )

    @test isempty(SyntherisML.build_bigram_counts("a"))

    @test isempty(SyntherisML.build_bigram_counts(""))

    @test SyntherisML.build_bigram_counts("a🦇a") == Dict(
        'a' => Dict('🦇' => 1),
        '🦇' => Dict('a' => 1)
    )
end

@testset "Bigram probabilities" begin
    counts = Dict(
        'a' => Dict('b' => 3, 'c' => 1),
        'b' => Dict('a' => 2)
    )

    result = SyntherisML.calculate_probabilities(counts)

    @test result == Dict(
        'a' => Dict('b' => 0.75, 'c' => 0.25),
        'b' => Dict('a' => 1.0)
    )

    @test isapprox(sum(values(result['a'])), 1.0)

    @test SyntherisML.calculate_probabilities(
        Dict{Char, Dict{Char, Int}}()
    ) == Dict{Char, Dict{Char, Float64}}()

    @test SyntherisML.calculate_probabilities(
        Dict('a' => Dict{Char, Int}())
    ) == Dict('a' => Dict{Char, Float64}())

    @test counts == Dict(
        'a' => Dict('b' => 3, 'c' => 1),
        'b' => Dict('a' => 2)
    )
end

@testset "Laplace smoothing" begin
    counts = Dict('a' => Dict('b' => 3, 'c' => 1))
    vocabulary = Dict('a' => 0, 'b' => 1, 'c' => 2)

    result = SyntherisML.calculate_smoothed_probabilities(
        counts, vocabulary
    )

    @test isapprox(result['a']['a'], 1/7)
    @test isapprox(result['a']['b'], 4/7)
    @test isapprox(result['a']['c'], 2/7)

    @test isapprox(sum(values(result['a'])), 1.0)
end

@testset "Unseen source smoothing" begin
    counts = Dict(
        'a' => Dict('b' => 3, 'c' => 1)
    )

    vocabulary = Dict(
        'a' => 0,
        'b' => 1,
        'c' => 2
    )

    result = SyntherisML.calculate_smoothed_probabilities(
        counts, vocabulary
    )

    @test length(result) == 3

    @test all(
        isapprox(result['b'][char], 1/3)
        for char in keys(vocabulary)
    )

    @test isapprox(sum(values(result['c'])), 1.0)
end

