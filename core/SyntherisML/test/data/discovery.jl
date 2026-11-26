@testset "Dataset discovery" begin
    mktempdir() do temp
        raw = joinpath(temp, "raw")

        physics = joinpath(raw, "physics")
        linguistics = joinpath(raw, "linguistics")
        empty = joinpath(raw, "mathematics")

        mkpath(physics)
        mkpath(linguistics)
        mkpath(empty)

        physics_file = joinpath(physics, "galaxies.txt")
        linguistics_file = joinpath(linguistics, "manx.TXT")

        write(physics_file, "Galactic evolution")
        write(linguistics_file, "Gaelg")

        # This file should be ignored.
        write(joinpath(physics, "notes.md"), "Notes")

        found = SyntherisML.discover_datasets(raw)

        expected = sort([
            abspath(physics_file),
            abspath(linguistics_file)
        ])

        @test found == expected
        @test length(found) == 2
        @test all(isfile, found)

        @test isempty(
            SyntherisML.discover_datasets(empty)
        )

        @test_throws ArgumentError SyntherisML.discover_datasets(
            joinpath(temp, "missing")
        )
    end
end

@testset "Dataset metadata inspection" begin
    mktempdir() do directory
        path = joinpath(directory, "physics.txt")
        write(path, "ΛCDM")

        metadata = SyntherisML.inspect_dataset(path)

        @test metadata.path == abspath(path)
        @test metadata.bytes == 5
        @test metadata.characters == 4
        @test length(metadata.sha256) == 64
        @test all(isxdigit, metadata.sha256)
    end
end

@testset "Dataset checksum changes" begin
    mktempdir() do directory
        path = joinpath(directory, "example.txt")

        write(path, "galaxy")
        first = SyntherisML.inspect_dataset(path)

        write(path, "galaxies")
        second = SyntherisML.inspect_dataset(path)

        @test first.sha256 != second.sha256
        @test first.bytes != second.bytes
    end
end

