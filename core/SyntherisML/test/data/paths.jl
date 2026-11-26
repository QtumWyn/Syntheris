@testset "Portable dataset identifiers" begin
    mktempdir() do directory
        raw_root = joinpath(directory, "datasets", "raw")
        physics = joinpath(raw_root, "physics")

        mkpath(physics)

        dataset = joinpath(
            physics,
            "galactic_evolution.txt"
        )

        write(dataset, "ΛCDM")

        @test SyntherisML.dataset_identifier(
            dataset, raw_root
        ) == joinpath("physics", "galactic_evolution.txt")

        outside = joinpath(directory, "outside.txt")
        write(outside, "Not part of dataset library")

        @test_throws ArgumentError SyntherisML.dataset_identifier(
            outside, raw_root
        )

        @test_throws ArgumentError SyntherisML.dataset_identifier(
            joinpath(directory, "missing.txt"), raw_root
        )

        @test_throws ArgumentError SyntherisML.dataset_identifier(
            dataset, joinpath(directory, "missing")
        )
    end
end

@testset "Portable dataset path resolution" begin
    mktempdir() do directory
        raw_root = joinpath(directory, "raw")
        physics = joinpath(raw_root, "physics")
        mkpath(physics)

        dataset = joinpath(physics, "galaxies.txt")
        write(dataset, "ΛCDM")

        @test SyntherisML.resolve_dataset_path(
            raw_root, "physics/galaxies.txt"
        ) == realpath(dataset)

        @test_throws ArgumentError SyntherisML.resolve_dataset_path(
            raw_root, "../outside.txt"
        )

        @test_throws ArgumentError SyntherisML.resolve_dataset_path(
            raw_root, abspath(dataset)
        )

        @test_throws ArgumentError SyntherisML.resolve_dataset_path(
            raw_root, ""
        )

        @test_throws ArgumentError SyntherisML.resolve_dataset_path(
            raw_root, "physics/missing.txt"
        )
    end
end

@testset "Dataset symlink containment" begin
    mktempdir() do directory
        raw_root = joinpath(directory, "raw")
        mkpath(raw_root)

        outside = joinpath(directory, "private.txt")
        write(outside, "Private data")

        link = joinpath(raw_root, "linked.txt")
        symlink(outside, link)

        @test_throws ArgumentError SyntherisML.resolve_dataset_path(
            raw_root, "linked.txt"
        )
    end
end

@testset "Dataset identifier round-trip" begin
    mktempdir() do directory
        raw_root = joinpath(directory, "raw")
        physics = joinpath(raw_root, "physics")

        mkpath(physics)

        original = joinpath(physics, "galaxies.txt")
        write(original, "Galactic evolution")

        identifier = SyntherisML.dataset_identifier(
            original, raw_root
        )

        resolved = SyntherisML.resolve_dataset_path(
            raw_root, identifier
        )

        @test identifier == joinpath("physics", "galaxies.txt")
        @test resolved == realpath(original)
    end
end

