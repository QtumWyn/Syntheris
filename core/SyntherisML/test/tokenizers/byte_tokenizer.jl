
using Test
using SyntherisML

@testset "UTF-8 byte tokenizer" begin

    @testset "Fixed vocabulary" begin

        @test SyntherisML.byte_vocab_size() === 256

    end

    @testset "ASCII encoding" begin

        tokens = SyntherisML.byte_encode("ABC")

        @test tokens == UInt8.([65, 66, 67])
        @test tokens isa Vector{UInt8}

        @test SyntherisML.byte_decode(tokens) == "ABC"

    end

    @testset "Known Unicode encodings" begin

        examples = (
        ("é", UInt8.([195, 169])),
        ("Б", UInt8.([208, 145])),
        ("書", UInt8.([230, 155, 184])),
        ("🦇", UInt8.([240, 159, 166, 135]))
        )

        for (text, expected) in examples

            @test SyntherisML.byte_encode(text) == expected

            @test SyntherisML.byte_decode(expected) == text

        end

    end

    @testset "Multilingual round-trip" begin

        examples = (
        "",
        "Syntheris",
        "Maximum intelligence. Minimum matter.",
        "Привет, мир!",
        "გამარჯობა",
        "Sæll heimur",
        "你好世界",
        "Салам",
        "Syntheris 🦇💜",
        "Line one\nLine two\tTabbed",
        "Embedded\0null"
        )

        for text in examples

            tokens = SyntherisML.byte_encode(text)

            @test tokens isa Vector{UInt8}

            @test length(tokens) == ncodeunits(text)

            @test SyntherisML.byte_decode(tokens) == text

        end

    end

    @testset "Empty input" begin

        @test isempty(
            SyntherisML.byte_encode("")
        )

        @test SyntherisML.byte_decode(UInt8[]) == ""

    end

    @testset "Input preservation" begin

        tokens = SyntherisML.byte_encode(
            "Syntheris 🦇"
        )

        original = copy(tokens)

        original_pointer = pointer(tokens)

        for _ in 1:5

            decoded = SyntherisML.byte_decode(tokens)

            @test decoded == "Syntheris 🦇"

            @test tokens == original

            @test pointer(tokens) == original_pointer

        end

    end

    @testset "Independent encoded storage" begin

        text = "Syntheris"

        A = SyntherisML.byte_encode(text)
        B = SyntherisML.byte_encode(text)

        @test A == B
        @test A !== B

        A[1] = UInt8(0)

        @test B[1] == UInt8(83)

        @test text == "Syntheris"

    end

    @testset "Vector view decoding" begin

        backing = SyntherisML.byte_encode(
            "!Syntheris!"
        )

        tokens = @view backing[2:end-1]

        original = copy(backing)

        @test SyntherisML.byte_decode(tokens) ==
        "Syntheris"

        @test backing == original

    end

    @testset "Invalid UTF-8 decoding" begin

        invalid_sequences = (
        UInt8.([0xFF]),
        UInt8.([0x80]),
        UInt8.([0xC3]),
        UInt8.([0xC0, 0xAF]),
        UInt8.([0xED, 0xA0, 0x80]),
        UInt8.([0xF4, 0x90, 0x80, 0x80])
        )

        for tokens in invalid_sequences

            original = copy(tokens)

            @test_throws ArgumentError SyntherisML.byte_decode(
                tokens
            )

            @test tokens == original

        end

    end

    @testset "Invalid UTF-8 input string" begin

        invalid = String(UInt8.([0xFF]))

        @test_throws ArgumentError SyntherisML.byte_encode(
            invalid
        )

    end

end

@testset "Byte tokens and RNN embedding integration" begin

    for T in (Float32, Float64)

        D = 32
        V = SyntherisML.byte_vocab_size()

        embeddings = reshape(
            T.(1:(D * V)), D, V
        )

        tokens = UInt8.([0, 127, 128, 255])

        destination = Matrix{T}(undef, D, 4)

        SyntherisML.rnn_sequence_embeddings!(
            destination, embeddings, tokens
        )

        expected = embeddings[:, [1, 128, 129, 256]]

        @test destination == expected

        @test destination[:, 4] == embeddings[:, 256]

    end

end