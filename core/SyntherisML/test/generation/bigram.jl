@testset "Weighted character sampling" begin
    transitions = Dict('🦇' => 1.0)

    @test SyntherisML.sample_next_char(transitions) == '🦇'
end

@testset "Single character generation" begin
    probabilities = Dict(
        'a' => Dict('b' => 1.0),
        'b' => Dict('a' => 1.0)
    )

    @test SyntherisML.generate_text(
        probabilities, 'a', 1
    ) == "ab"
end

@testset "Text generation" begin
    probabilities = Dict(
        'a' => Dict('b' => 1.0),
        'b' => Dict('a' => 1.0)
    )

    @test SyntherisML.generate_text(
        probabilities, 'a', 0
    ) == "a"

    @test SyntherisML.generate_text(
        probabilities, 'a', 1
    ) == "ab"

    @test SyntherisML.generate_text(
        probabilities, 'a', 5
    ) == "ababab"

    missing_transition = Dict(
        'a' => Dict('b' => 1.0)
    )

    @test SyntherisML.generate_text(
        missing_transition, 'a', 5
    ) == "ab"

    empty_transition = Dict(
        'a' => Dict{Char, Float64}()
    )

    @test SyntherisML.generate_text(
        empty_transition, 'a', 5
    ) == "a"
end

