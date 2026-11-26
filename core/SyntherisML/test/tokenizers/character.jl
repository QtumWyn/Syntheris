@testset "Character vocabulary" begin
    vocabulary = SyntherisML.build_vocabulary("banana")

    @test vocabulary == Dict(
        'a' => 0,
        'b' => 1,
        'n' => 2
    )

    @test SyntherisML.build_vocabulary("") == Dict{Char, Int}()

    unicode_vocab = SyntherisML.build_vocabulary("a🦇a")

    @test unicode_vocab['a'] == 0
    @test unicode_vocab['🦇'] == 1
end

@testset "Character encoding" begin
    vocabulary = SyntherisML.build_vocabulary("banana")

    @test SyntherisML.encode("banana", vocabulary) ==
          [1, 0, 2, 0, 2, 0]

    @test SyntherisML.encode("", vocabulary) == Int[]

    unicode_vocab = SyntherisML.build_vocabulary("a🦇")

    @test SyntherisML.encode("🦇a", unicode_vocab) ==
          [1, 0]
end

@testset "Character decoding" begin
    vocabulary = SyntherisML.build_vocabulary("banana")

    @test SyntherisML.decode(
        [1, 0, 2, 0, 2, 0],
        vocabulary
    ) == "banana"

    @test SyntherisML.decode(
        Int[],
        vocabulary
    ) == ""

    text = "Syntheris 🦇💜"
    unicode_vocab = SyntherisML.build_vocabulary(text)

    tokens = SyntherisML.encode(text, unicode_vocab)

    @test SyntherisML.decode(tokens, unicode_vocab) == text
end

