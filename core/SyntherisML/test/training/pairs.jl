@testset "Training and validation splitting" begin
    @test SyntherisML.split_text(
        "abcdefghij", 0.8
    ) == ("abcdefgh", "ij")

    @test SyntherisML.split_text(
        "abcdefgh", 0.5
    ) == ("abcd", "efgh")

    @test SyntherisML.split_text(
        "a🦇bcd", 0.6
    ) == ("a🦇b", "cd")

    @test SyntherisML.split_text(
        "", 0.8
    ) == ("", "")

    original = "Syntheris is learning! 🦇"
    training, validation = SyntherisML.split_text(original, 0.7)

    @test training * validation == original
end

@testset "Neural training pairs" begin
    vocabulary = SyntherisML.build_vocabulary("banana")

    inputs, targets = SyntherisML.build_training_pairs(
        "banana", vocabulary
    )

    @test inputs == [1, 0, 2, 0, 2]
    @test targets == [0, 2, 0, 2, 0]

    unicode_vocab = SyntherisML.build_vocabulary("a🦇a")

    @test SyntherisML.build_training_pairs(
        "a🦇a", unicode_vocab
    ) == ([0, 1], [1, 0])
end

