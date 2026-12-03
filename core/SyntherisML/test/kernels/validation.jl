using Test
using SyntherisML

@testset "Specialized alias validation · 27.2J" begin

    f = SyntherisML.kernel_require_no_alias
    g = SyntherisML.kernel_require_no_alias_between

    A = zeros(Float32, 4, 4)
    B = zeros(Float32, 4, 4)
    C = zeros(Float32, 4)

    A_view = @view A[:, 1:2]
    A_column = @view A[:, 1]

    @testset "Individual arrays" begin

        @test f(A, B) === nothing
        @test f(A, C) === nothing

        @test_throws ArgumentError f(A, A)
        @test_throws ArgumentError f(A, A_view)
        @test_throws ArgumentError f(A, A_column)

    end

    @testset "Heterogeneous tuples" begin

        @test f(A, ()) === nothing
        @test f(A, (B,)) === nothing
        @test f(A, (B, C)) === nothing

        @test_throws ArgumentError f(
            A, (A, B, C)
        )

        @test_throws ArgumentError f(
            A, (B, A_view, C)
        )

        @test_throws ArgumentError f(
            A, (B, C, A_column)
        )

    end

    @testset "Multiple destinations and sources" begin

        D = zeros(Float32, 4, 4)
        E = zeros(Float32, 4)

        @test g((), ()) === nothing
        @test g((), (A, B)) === nothing
        @test g((A, B), ()) === nothing

        @test g(
            (A, C),
            (B, D, E)
        ) === nothing

        @test_throws ArgumentError g(
            (A, C),
            (B, D, A_column)
        )

        @test_throws ArgumentError g(
            (A, C),
            (B, D, C)
        )

        @test_throws ArgumentError g(
            (B, C, A),
            (D, A_view, E)
        )

    end

end

@testset "Pairwise alias validation" begin

    f = SyntherisML.kernel_require_pairwise_no_alias

    for T in (Float32, Float64)

        A = zeros(T, 4, 4)
        B = zeros(T, 4, 4)
        C = zeros(T, 4)

        A_view = @view A[:, 1:2]
        A_column = @view A[:, 1]

        @test f(()) === nothing
        @test f((A,)) === nothing
        @test f((A, B)) === nothing
        @test f((A, B, C)) === nothing
        @test f((A_view, B, C)) === nothing

        @test_throws ArgumentError f((A, A))
        @test_throws ArgumentError f((A, A_view))
        @test_throws ArgumentError f((A, A_column))

        @test_throws ArgumentError f((A, B, A))
        @test_throws ArgumentError f((A, B, A_view))
        @test_throws ArgumentError f((B, A, A_column))
        @test_throws ArgumentError f((B, C, B))

        @test all(iszero, A)
        @test all(iszero, B)
        @test all(iszero, C)

    end

end

@testset "Specialized tuple traversal" begin

    f = SyntherisML.kernel_foreach

    A = zeros(Float32, 2, 2)
    B = zeros(Float32, 3)
    C = zeros(Float32, 4, 4)

    arrays = (A, B, C)

    @test f(identity, ()) === nothing

    @test f(arrays) do array
        fill!(array, 2.0f0)
    end === nothing

    @test all(==(2.0f0), A)
    @test all(==(2.0f0), B)
    @test all(==(2.0f0), C)

    names = Symbol[]

    entries = (
    (:embeddings, A),
    (:bias, B),
    (:weights, C)
    )

    f(entries) do entry
        name, array = entry

        push!(names, name)
        fill!(array, 3.0f0)
    end

    @test names == [
        :embeddings,
        :bias,
        :weights
    ]

    @test all(==(3.0f0), A)
    @test all(==(3.0f0), B)
    @test all(==(3.0f0), C)

    @test_throws ArgumentError f(entries) do entry
        throw(ArgumentError("Validation failed"))
    end

end