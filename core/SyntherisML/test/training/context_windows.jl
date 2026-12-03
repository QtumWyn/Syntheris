
using Test
using SyntherisML

@testset "Syntheris-0.2 context windows" begin

    @testset "Basic ordering" begin
        tokens = Int32.([0, 1, 2, 3, 4])
        original = copy(tokens)

        X, y = SyntherisML.build_context_windows(tokens, 2)

        @test size(X) == (2, 3)
        @test y == Int32.([2, 3, 4])

        @test X == Int32.([
            0 1 2
            1 2 3
        ])

        @test eltype(X) == Int32
        @test eltype(y) == Int32
        @test tokens == original
    end

    @testset "Overlapping and repeated contexts" begin
        tokens = Int32.([0, 1, 0, 1, 0])

        X, y = SyntherisML.build_context_windows(tokens, 2)

        @test X == Int32.([
            0 1 0
            1 0 1
        ])

        @test y == Int32.([0, 1, 0])
    end

    @testset "Exactly one training example" begin
        tokens = Int32.([5, 6, 7, 8])

        X, y = SyntherisML.build_context_windows(tokens, 3)

        @test size(X) == (3, 1)
        @test vec(X) == Int32.([5, 6, 7])
        @test y == Int32.([8])
    end

    @testset "General context alignment" begin
        tokens = Int32.(collect(0:19))
        C = 8

        X, y = SyntherisML.build_context_windows(tokens, C)

        @test size(X) == (C, length(tokens) - C)

        for j in eachindex(y)
            @test X[:, j] == tokens[j:(j + C - 1)]
            @test y[j] == tokens[j + C]
        end
    end

    @testset "Argument validation" begin
        tokens = Int32.([0, 1, 2])

        @test_throws ArgumentError SyntherisML.build_context_windows(tokens, 0)
        @test_throws ArgumentError SyntherisML.build_context_windows(tokens, -1)
        @test_throws ArgumentError SyntherisML.build_context_windows(tokens, 3)
        @test_throws ArgumentError SyntherisML.build_context_windows(tokens, 4)
        @test_throws ArgumentError SyntherisML.build_context_windows(Int32[], 2)
    end
end
