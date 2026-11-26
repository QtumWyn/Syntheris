@testset "Dataset manifest creation" begin
    mktempdir() do directory
        path = joinpath(directory, "physics.txt")
        write(path, "ΛCDM")

        manifest = SyntherisML.create_dataset_manifest(
            path,
            "physics",
            "User-authored research",
            "unknown"
        )

        @test manifest.path == abspath(path)
        @test manifest.bytes == 5
        @test manifest.characters == 4

        @test manifest.sha256 ==
        SyntherisML.inspect_dataset(path).sha256

        @test manifest.subject == "physics"
        @test manifest.source == "User-authored research"
        @test manifest.license == "unknown"

        @test keys(manifest) == (
        :path, :bytes, :characters, :sha256,
        :subject, :source, :license
        )
    end
end

@testset "Dataset manifest persistence" begin
    mktempdir() do directory
        dataset_path = joinpath(directory, "galaxies.txt")
        write(dataset_path, "ΛCDM")

        manifest = SyntherisML.create_dataset_manifest(
            dataset_path,
            "physics",
            "User-authored research",
            "unknown"
        )

        destination = joinpath(
            directory,
            "manifests",
            "galaxies.toml"
        )

        saved = SyntherisML.save_dataset_manifest(
            manifest, destination
        )

        @test saved == abspath(destination)
        @test isfile(saved)

        # Verify we can read the saved TOML.
        loaded = TOML.parsefile(saved)

        @test loaded["subject"] == "physics"
        @test loaded["characters"] == 4
        @test loaded["bytes"] == 5
        @test loaded["sha256"] == manifest.sha256

        # Existing manifests cannot be overwritten.
        @test_throws ArgumentError SyntherisML.save_dataset_manifest(
            manifest, destination
        )
    end
end

@testset "Dataset manifest loading" begin
    mktempdir() do directory
        dataset_path = joinpath(directory, "galaxies.txt")
        write(dataset_path, "ΛCDM")

        original = SyntherisML.create_dataset_manifest(
            dataset_path,
            "physics",
            "User-authored research",
            "unknown"
        )

        manifest_path = joinpath(directory, "galaxies.toml")

        SyntherisML.save_dataset_manifest(
            original, manifest_path
        )

        loaded = SyntherisML.load_dataset_manifest(
            manifest_path
        )

        @test loaded["path"] == original.path
        @test loaded["bytes"] == original.bytes
        @test loaded["characters"] == original.characters
        @test loaded["sha256"] == original.sha256
        @test loaded["subject"] == original.subject
        @test loaded["source"] == original.source
        @test loaded["license"] == original.license

        @test_throws ArgumentError SyntherisML.load_dataset_manifest(
            joinpath(directory, "missing.toml")
        )
    end
end

@testset "Dataset integrity verification" begin
    mktempdir() do directory
        dataset_path = joinpath(directory, "galaxies.txt")
        manifest_path = joinpath(directory, "galaxies.toml")

        write(dataset_path, "ΛCDM")

        manifest = SyntherisML.create_dataset_manifest(
            dataset_path,
            "physics",
            "User-authored research",
            "unknown"
        )

        SyntherisML.save_dataset_manifest(
            manifest, manifest_path
        )

        # Original dataset should pass.
        @test SyntherisML.verify_dataset_manifest(
            manifest_path
        ) == true

        # Change the original dataset.
        write(dataset_path, "ΛCDM and dark matter")

        # Fingerprint should no longer match.
        @test SyntherisML.verify_dataset_manifest(
            manifest_path
        ) == false

        # Missing manifest should raise an error.
        @test_throws ArgumentError SyntherisML.verify_dataset_manifest(
            joinpath(directory, "missing.toml")
        )
    end
end

@testset "Portable dataset manifests" begin
    mktempdir() do directory
        raw_root = joinpath(directory, "raw")
        physics = joinpath(raw_root, "physics")
        mkpath(physics)

        dataset = joinpath(physics, "galaxies.txt")
        write(dataset, "ΛCDM")

        manifest = SyntherisML.create_portable_dataset_manifest(
            dataset,
            raw_root,
            "physics",
            "User-authored research",
            "unknown"
        )

        @test manifest.schema_version == 2
        @test manifest.dataset_id == joinpath("physics", "galaxies.txt")
        @test manifest.bytes == 5
        @test manifest.characters == 4
        @test length(manifest.sha256) == 64

        # Portable manifests must not store absolute paths.
        @test !hasproperty(manifest, :path)
        @test propertynames(manifest) == (
            :schema_version,
            :dataset_id,
            :bytes,
            :characters,
            :sha256,
            :subject,
            :source,
            :license
        )
    end
end

@testset "Schema-aware dataset verification" begin
    mktempdir() do directory
        raw_root = joinpath(directory, "raw")
        physics = joinpath(raw_root, "physics")
        mkpath(physics)

        dataset = joinpath(physics, "galaxies.txt")
        write(dataset, "ΛCDM")

        # Create both manifest versions.
        v1 = SyntherisML.create_dataset_manifest(
            dataset, "physics", "User-authored", "unknown"
        )

        v2 = SyntherisML.create_portable_dataset_manifest(
            dataset, raw_root,
            "physics", "User-authored", "unknown"
        )

        v1_path = joinpath(directory, "v1.toml")
        v2_path = joinpath(directory, "v2.toml")

        SyntherisML.save_dataset_manifest(v1, v1_path)
        SyntherisML.save_dataset_manifest(v2, v2_path)

        # Both versions must verify successfully.
        @test SyntherisML.verify_dataset_manifest(
            v1_path, raw_root
        )

        @test SyntherisML.verify_dataset_manifest(
            v2_path, raw_root
        )

        @test SyntherisML.load_dataset_manifest(
            v2_path
        )["dataset_id"] == joinpath("physics", "galaxies.txt")

        # Simulate moving the dataset library.
        new_root = joinpath(directory, "relocated_raw")
        new_physics = joinpath(new_root, "physics")
        mkpath(new_physics)

        cp(dataset, joinpath(new_physics, "galaxies.txt"))

        @test SyntherisML.verify_dataset_manifest(
            v2_path, new_root
        )

        # Changing original data invalidates both manifests.
        write(dataset, "Galaxies and dark matter")

        @test !SyntherisML.verify_dataset_manifest(
            v1_path, raw_root
        )

        @test !SyntherisML.verify_dataset_manifest(
            v2_path, raw_root
        )

        # Unsupported schema version.
        invalid_path = joinpath(directory, "invalid.toml")
        write(invalid_path, "schema_version = 99\n")

        @test_throws ArgumentError SyntherisML.verify_dataset_manifest(
            invalid_path, raw_root
        )

        # Missing manifest.
        @test_throws ArgumentError SyntherisML.verify_dataset_manifest(
            joinpath(directory, "missing.toml"), raw_root
        )
    end
end

