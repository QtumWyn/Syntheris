@testset "Dataset partition sizes" begin
    ids = ["document_$i.txt" for i in 1:20]

    splits = SyntherisML.split_dataset_ids(
        ids, 0.8, 0.1, MersenneTwister(42)
    )

    @test length(splits.train) == 16
    @test length(splits.validation) == 2
    @test length(splits.test) == 2

    @test length(unique(vcat(
        splits.train,
        splits.validation,
        splits.test
    ))) == 20

    @test sort(vcat(
        splits.train,
        splits.validation,
        splits.test
    )) == sort(ids)
end

@testset "Reproducible dataset splitting" begin
    ids = ["document_$i.txt" for i in 1:20]
    original = copy(ids)

    first = SyntherisML.split_dataset_ids(
        ids, 0.8, 0.1, MersenneTwister(42)
    )

    second = SyntherisML.split_dataset_ids(
        ids, 0.8, 0.1, MersenneTwister(42)
    )

    reordered = SyntherisML.split_dataset_ids(
        reverse(ids), 0.8, 0.1, MersenneTwister(42)
    )

    combined = vcat(
        first.train,
        first.validation,
        first.test
    )

    @test first == second
    @test first == reordered
    @test ids == original

    @test length(combined) == length(ids)
    @test length(unique(combined)) == length(ids)
    @test sort(combined) == sort(ids)
end

@testset "Small dataset splitting" begin
    ids = ["physics.txt", "linguistics.txt"]

    splits = SyntherisML.split_dataset_ids(
        ids, 0.8, 0.1, MersenneTwister(42)
    )

    @test length(splits.train) == 1
    @test isempty(splits.validation)
    @test length(splits.test) == 1
end

@testset "Invalid dataset splitting" begin
    rng = MersenneTwister(42)

    @test_throws ArgumentError SyntherisML.split_dataset_ids(
        String[], 0.8, 0.1, rng
    )

    @test_throws ArgumentError SyntherisML.split_dataset_ids(
        ["a", "a"], 0.8, 0.1, rng
    )

    @test_throws ArgumentError SyntherisML.split_dataset_ids(
        ["a", "b"], -0.1, 0.1, rng
    )

    @test_throws ArgumentError SyntherisML.split_dataset_ids(
        ["a", "b"], 0.9, 0.3, rng
    )
end

@testset "Split manifest creation" begin
    ids = ["document_$i.txt" for i in 1:20]

    splits = SyntherisML.split_dataset_ids(
        ids, 0.8, 0.1, MersenneTwister(42)
    )

    manifest = SyntherisML.create_split_manifest(
        splits, 42, 0.8, 0.1, "MersenneTwister"
    )

    @test manifest.schema_version == 1
    @test manifest.seed == 42
    @test manifest.rng == "MersenneTwister"

    @test manifest.splits["train"] == splits.train
    @test manifest.splits["validation"] == splits.validation
    @test manifest.splits["test"] == splits.test
end

@testset "Split manifest persistence" begin
    mktempdir() do directory
        ids = ["document_$i.txt" for i in 1:20]

        splits = SyntherisML.split_dataset_ids(
            ids, 0.8, 0.1, MersenneTwister(42)
        )

        manifest = SyntherisML.create_split_manifest(
            splits, 42, 0.8, 0.1, "MersenneTwister"
        )

        destination = joinpath(directory, "split_001.toml")

        saved = SyntherisML.save_dataset_manifest(
            manifest, destination
        )

        loaded = SyntherisML.load_dataset_manifest(saved)

        @test isfile(saved)
        @test loaded["schema_version"] == 1
        @test loaded["split_algorithm"] == "sorted-shuffle-floor-v1"
        @test loaded["seed"] == 42
        @test loaded["rng"] == "MersenneTwister"

        @test loaded["splits"]["train"] == splits.train
        @test loaded["splits"]["validation"] == splits.validation
        @test loaded["splits"]["test"] == splits.test
    end
end

@testset "Split dataset fingerprints" begin
    mktempdir() do directory
        raw_root = joinpath(directory, "raw")
        physics = joinpath(raw_root, "physics")
        general = joinpath(raw_root, "general")

        mkpath(physics)
        mkpath(general)

        galaxy = joinpath(physics, "galaxies.txt")
        shakespeare = joinpath(general, "shakespeare.txt")

        write(galaxy, "Galactic evolution")
        write(shakespeare, "To be or not to be")

        splits = (
        train = ["physics/galaxies.txt"],
        validation = ["general/shakespeare.txt"],
        test = String[]
        )

        hashes = SyntherisML.fingerprint_split_datasets(
            splits, raw_root
        )

        @test length(hashes) == 2

        @test hashes["physics/galaxies.txt"] ==
        SyntherisML.inspect_dataset(galaxy).sha256

        @test hashes["general/shakespeare.txt"] ==
        SyntherisML.inspect_dataset(shakespeare).sha256

        @test all(length(hash) == 64 for hash in values(hashes))
    end
end

@testset "Fingerprint-aware split manifests" begin
    mktempdir() do directory
        raw_root = joinpath(directory, "raw")
        mkpath(joinpath(raw_root, "physics"))

        dataset = joinpath(raw_root, "physics", "galaxies.txt")
        write(dataset, "ΛCDM")

        splits = (
        train = ["physics/galaxies.txt"],
        validation = String[],
        test = String[]
        )

        manifest = SyntherisML.create_split_manifest(
            splits, 42, 0.8, 0.1,
            "MersenneTwister", raw_root
        )

        @test manifest.schema_version == 2
        @test manifest.split_algorithm == "sorted-shuffle-floor-v1"
        @test manifest.splits["train"] == splits.train

        @test manifest.dataset_sha256["physics/galaxies.txt"] ==
        SyntherisML.inspect_dataset(dataset).sha256

        destination = joinpath(directory, "split_v2.toml")

        SyntherisML.save_dataset_manifest(manifest, destination)
        loaded = SyntherisML.load_dataset_manifest(destination)

        @test loaded["schema_version"] == 2
        @test loaded["dataset_sha256"] == manifest.dataset_sha256
    end
end

#=@testset "Split manifest integrity verification" begin
    mktempdir() do directory
        raw_root = joinpath(directory, "raw")
        physics = joinpath(raw_root, "physics")
        mkpath(physics)

        dataset = joinpath(physics, "galaxies.txt")
        write(dataset, "ΛCDM")

        splits = (
        train = ["physics/galaxies.txt"],
        validation = String[],
        test = String[]
        )

        manifest = SyntherisML.create_split_manifest(
            splits, 42, 0.8, 0.1,
            "MersenneTwister", raw_root
        )

        path = joinpath(directory, "split_v2.toml")
        SyntherisML.save_dataset_manifest(manifest, path)

        @test SyntherisML.verify_split_manifest(path, raw_root)

        # Change contents without changing byte count.
        write(dataset, "ΩCDM")
        @test !SyntherisML.verify_split_manifest(path, raw_root)

        # Missing dataset should raise an error.
        rm(dataset)
        @test_throws ArgumentError SyntherisML.verify_split_manifest(
            path, raw_root
        )

        # Old schema lacks dataset hashes.
        old_manifest = SyntherisML.create_split_manifest(
            splits, 42, 0.8, 0.1, "MersenneTwister"
        )
        old_path = joinpath(directory, "split_v1.toml")
        SyntherisML.save_dataset_manifest(old_manifest, old_path)

        @test_throws ArgumentError SyntherisML.verify_split_manifest(
            old_path, raw_root
        )

        # A document must not belong to multiple partitions.
        write(dataset, "ΛCDM")
        duplicates = (
        train = ["physics/galaxies.txt"],
        validation = ["physics/galaxies.txt"],
        test = String[]
        )

        duplicate_manifest = SyntherisML.create_split_manifest(
            duplicates, 42, 0.8, 0.1,
            "MersenneTwister", raw_root
        )

        duplicate_path = joinpath(directory, "duplicates.toml")
        SyntherisML.save_dataset_manifest(
            duplicate_manifest, duplicate_path
        )

        @test_throws ArgumentError SyntherisML.verify_split_manifest(
            duplicate_path, raw_root
        )
    end
end=#

