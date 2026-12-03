using Test
using SyntherisML

@testset "Context embedding lookup · 26.2" begin
    E = Float32.([
        1 10
        2 20
        3 30
        4 40
    ])

    X = Int32.([
        0 1 2
        1 2 3
    ])

    E_original = copy(E)
    X_original = copy(X)

    H = SyntherisML.gather_context_embeddings(E, X)

    expected = Float32.([
        1  2  3
        10 20 30
        2  3  4
        20 30 40
    ])

    @test size(H) == (4, 3)
    @test eltype(H) == Float32
    @test H == expected
    @test E == E_original
    @test X == X_original
end


@testset "In-place context embedding gathering · 27.2B" begin

    gather! = SyntherisML.gather_context_embeddings!

    @testset "Known embedding values" begin

        for T in (Float32, Float64)

            E = T.([
                1 2 3;
                4 5 6;
                7 8 9;
                10 11 12
            ])

            X = Int32.([
                0 2;
                3 1
            ])

            destination = zeros(T, 6, 2)

            expected = T.([
                1  7;
                2  8;
                3  9;
                10 4;
                11 5;
                12 6
            ])

            @test gather!(destination, E, X) === nothing

            @test destination == expected

            @test eltype(destination) === T

        end

    end

    @testset "Reference implementation parity" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(2026)

            for (V, C, D, B) in (
            (4, 2, 3, 1),
            (17, 4, 8, 7),
            (65, 8, 32, 32),
            (65, 8, 32, 256)
            )

                E = randn(rng, T, V, D)

                X = Int32.(
                    rand(rng, 0:(V - 1), C, B)
                )

                destination = zeros(T, C * D, B)

                original_E = copy(E)
                original_X = copy(X)

                expected =
                SyntherisML.gather_context_embeddings(
                    E, X
                )

                gather!(destination, E, X)

                @test destination == expected
                @test E == original_E
                @test X == original_X
                @test size(destination) == (C * D, B)

            end

        end

    end

    @testset "Repeated token IDs" begin

        E = Float32.([
            1 2;
            3 4;
            5 6
        ])

        X = zeros(Int32, 3, 2)

        destination = zeros(Float32, 6, 2)

        expected = Float32.([
            1 1;
            2 2;
            1 1;
            2 2;
            1 1;
            2 2
        ])

        gather!(destination, E, X)

        @test destination == expected

    end

    @testset "Persistent workspace reuse" begin

        E = Float32.([
            1 2;
            3 4;
            5 6
        ])

        w = SyntherisML.ContextWorkspace(
            Float32, 3, 2, 2, 4, 2
        )

        original_buffer = w.context_features

        X1 = Int32.([
            0 1;
            2 0
        ])

        X2 = Int32.([
            2 0;
            1 2
        ])

        gather!(w.context_features, E, X1)

        @test w.context_features === original_buffer

        @test w.context_features ==
        SyntherisML.gather_context_embeddings(E, X1)

        gather!(w.context_features, E, X2)

        @test w.context_features === original_buffer

        @test w.context_features ==
        SyntherisML.gather_context_embeddings(E, X2)

    end

    @testset "Partial batch views" begin

        rng = MersenneTwister(42)

        V = 65
        C = 8
        D = 32
        F = 128
        capacity = 32
        B = 7

        E = randn(rng, Float32, V, D)

        X = Int32.(
            rand(rng, 0:(V - 1), C, B)
        )

        w = SyntherisML.ContextWorkspace(
            Float32, V, C, D, F, capacity
        )

        fill!(w.context_features, -999.0f0)

        destination = @view w.context_features[:, 1:B]

        gather!(destination, E, X)

        expected =
        SyntherisML.gather_context_embeddings(E, X)

        @test destination == expected

        unused = @view w.context_features[:, (B + 1):capacity]

        @test all(==(-999.0f0), unused)

    end

    @testset "Input validation" begin

        E = zeros(Float32, 4, 3)
        X = zeros(Int32, 2, 2)
        destination = zeros(Float32, 6, 2)

        @test_throws DimensionMismatch gather!(
            zeros(Float32, 5, 2), E, X
        )

        @test_throws DimensionMismatch gather!(
            zeros(Float32, 6, 3), E, X
        )

        invalid = copy(X)
        invalid[end] = -1

        @test_throws ArgumentError gather!(
            destination, E, invalid
        )

        invalid[end] = 4

        @test_throws ArgumentError gather!(
            destination, E, invalid
        )

        @test_throws ArgumentError gather!(
            zeros(Float32, 0, 2),
            zeros(Float32, 4, 0),
            X
        )

        @test_throws ArgumentError gather!(
            zeros(Float32, 0, 2),
            E,
            zeros(Int32, 0, 2)
        )

        @test_throws ArgumentError gather!(
            zeros(Float32, 6, 0),
            E,
            zeros(Int32, 2, 0)
        )

        square = zeros(Float32, 4, 4)

        @test_throws ArgumentError gather!(
            square,
            square,
            zeros(Int32, 1, 4)
        )

    end
end
