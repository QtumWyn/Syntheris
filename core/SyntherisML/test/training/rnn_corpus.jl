
using Test
using SyntherisML

@testset "Recurrent corpus traversal" begin

    @testset "Sequence counts" begin

        for (N, L, expected) in (
        (0, 4, 0),
        (1, 4, 0),
        (4, 4, 0),
        (5, 4, 1),
        (8, 4, 1),
        (9, 4, 2),
        (10, 4, 2),
        (129, 128, 1),
        (257, 128, 2),
        (10_927_796, 128, 85_373)
        )

            @test SyntherisML.rnn_corpus_sequence_count(
                N, L
            ) == expected

        end

    end

    @testset "Known sequence boundaries" begin

        corpus = UInt8.(0:8)

        first = SyntherisML.rnn_corpus_sequence(
            corpus, 4, 1
        )

        second = SyntherisML.rnn_corpus_sequence(
            corpus, 4, 2
        )

        @test first.tokens == UInt8.([0, 1, 2, 3])
        @test first.targets == UInt8.([1, 2, 3, 4])

        @test second.tokens == UInt8.([4, 5, 6, 7])
        @test second.targets == UInt8.([5, 6, 7, 8])

        @test eltype(first.tokens) === UInt8
        @test eltype(first.targets) === UInt8

    end

    @testset "Non-copying sequence views" begin

        corpus = UInt8.(0:8)

        sequence = SyntherisML.rnn_corpus_sequence(
            corpus, 4, 1
        )

        @test sequence.tokens isa SubArray
        @test sequence.targets isa SubArray

        @test parent(sequence.tokens) === corpus
        @test parent(sequence.targets) === corpus

        corpus[2] = UInt8(255)

        @test sequence.tokens[2] == UInt8(255)
        @test sequence.targets[1] == UInt8(255)

    end

    @testset "Complete prediction-pair coverage" begin

        corpus = collect(0:36)

        for L in (1, 2, 4, 7, 16, 36)

            count =
            SyntherisML.rnn_corpus_sequence_count(
                length(corpus), L
            )

            all_inputs = Int[]
            all_targets = Int[]

            for k in 1:count

                sequence =
                SyntherisML.rnn_corpus_sequence(
                    corpus, L, k
                )

                append!(all_inputs, sequence.tokens)
                append!(all_targets, sequence.targets)

            end

            processed = count * L

            @test all_inputs == corpus[1:processed]

            @test all_targets ==
            corpus[2:(processed + 1)]

        end

    end

    @testset "Unused tail" begin

        corpus = UInt8.(0:9)

        count = SyntherisML.rnn_corpus_sequence_count(
            length(corpus), 4
        )

        @test count == 2

        sequence = SyntherisML.rnn_corpus_sequence(
            corpus, 4, count
        )

        @test sequence.targets[end] == UInt8(8)

        @test corpus[end] == UInt8(9)

        @test length(corpus) - 1 - count * 4 == 1

    end

    @testset "Invalid arguments" begin

        @test_throws ArgumentError SyntherisML.rnn_corpus_sequence_count(
            -1, 4
        )

        for L in (0, -1)

            @test_throws ArgumentError SyntherisML.rnn_corpus_sequence_count(
                10, L
            )

        end

        corpus = UInt8.(0:8)

        for k in (-1, 0, 3, typemax(Int))

            @test_throws ArgumentError SyntherisML.rnn_corpus_sequence(
                corpus, 4, k
            )

        end

        @test_throws ArgumentError SyntherisML.rnn_corpus_sequence(
            UInt8[], 4, 1
        )

        @test_throws ArgumentError SyntherisML.rnn_corpus_sequence(
            UInt8.([1]), 4, 1
        )

    end

end
