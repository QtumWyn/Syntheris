using Test
using Random
using SHA
using TOML
using SyntherisML

@testset "Syntheris-0.4 checkpoints" begin

    @testset "Exact checkpoint round trip" begin

        for T in (Float32, Float64)

            V, D, H, L = 256, 4, 8, 16

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=MersenneTwister(491)
            )

            mktempdir() do directory

                path = joinpath(directory, "model.s04")

                saved = SyntherisML.gru_save_checkpoint(
                    path,
                    parameters;
                        sequence_length=L,
                        epoch=3,
                        validation_loss=1.25,
                        metadata=Dict("experiment" => "049")
                )

                @test saved == abspath(path)
                @test isfile(path)

                restored =
                SyntherisML.gru_load_checkpoint(path)

                @test restored.parameters == parameters

                header = restored.header

                @test header["format_version"] == 1
                @test header["model_version"] == "Syntheris-0.4"
                @test header["architecture"] == "gru"
                @test header["tokenizer"] == "utf8-bytes"
                @test header["precision"] == string(T)

                @test header["vocab_size"] == V
                @test header["embedding_dim"] == D
                @test header["hidden_dim"] == H
                @test header["sequence_length"] == L
                @test header["epoch"] == 3

                @test header["validation_loss"] == 1.25

                @test header["metadata"]["experiment"] ==
                "049"

                original_arrays =
                SyntherisML._gru_language_parameter_arrays(
                    parameters
                )

                restored_arrays =
                SyntherisML._gru_language_parameter_arrays(
                    restored.parameters
                )

                @test length(restored_arrays) == 12

                for (a, b) in zip(
                    original_arrays,
                    restored_arrays
                )

                    @test a == b
                    @test a !== b

                    @test size(a) == size(b)

                    @test eltype(b) === T

                    U = T === Float32 ? UInt32 : UInt64

                    @test reinterpret(U, vec(a)) ==
                    reinterpret(U, vec(b))

                end

                tokens = UInt8.([0, 65, 128, 255])

                initial_hidden = zeros(T, H)

                before = SyntherisML.gru_language_forward(
                    parameters,
                    tokens,
                    initial_hidden
                )

                after = SyntherisML.gru_language_forward(
                    restored.parameters,
                    tokens,
                    initial_hidden
                )

                @test before.logits == after.logits

                # Verify complete checkpoint framing.

                bytes = read(path)

                @test String(bytes[1:8]) == "SYN04GRU"

                @test sha256(bytes[1:end-32]) ==
                bytes[end-31:end]

                # Existing checkpoints cannot be overwritten.

                @test_throws ArgumentError SyntherisML.gru_save_checkpoint(
                    path,
                    parameters;
                        sequence_length=L,
                        validation_loss=1.0
                )

                @test read(path) == bytes

            end

        end

    end


    @testset "Checkpoint corruption detection" begin

        parameters =
        SyntherisML.initialize_gru_language_model(
            Float32, 256, 4, 8;
            rng=MersenneTwister(492)
        )

        mktempdir() do directory

            path = joinpath(directory, "original.s04")

            SyntherisML.gru_save_checkpoint(
                path,
                parameters;
                sequence_length=16,
                validation_loss=2.0
            )

            bytes = read(path)

            # =====================================
            # CORRUPTED NUMERICAL PAYLOAD
            # =====================================

            corrupted = copy(bytes)

            corrupted[end - 40] ⊻= UInt8(1)

            corrupted_path = joinpath(
                directory,
                "corrupted.s04"
            )

            write(corrupted_path, corrupted)

            @test_throws ArgumentError SyntherisML.gru_load_checkpoint(
                corrupted_path
            )

            # =====================================
            # TRUNCATED CHECKPOINT
            # =====================================

            truncated_path = joinpath(
                directory,
                "truncated.s04"
            )

            write(truncated_path, bytes[1:end-5])

            @test_throws ArgumentError SyntherisML.gru_load_checkpoint(
                truncated_path
            )

            # =====================================
            # INVALID MAGIC, VALID CHECKSUM
            # =====================================

            altered = copy(bytes[1:end-32])

            altered[1] ⊻= UInt8(1)

            invalid_magic_path = joinpath(
                directory,
                "invalid-magic.s04"
            )

            write(
                invalid_magic_path,
                vcat(altered, sha256(altered))
            )

            @test_throws ArgumentError SyntherisML.gru_load_checkpoint(
                invalid_magic_path
            )

            # =====================================
            # INVALID HEADER LENGTH
            # =====================================

            altered = copy(bytes[1:end-32])

            fill!(@view(altered[9:12]), UInt8(255))

            invalid_length_path = joinpath(
                directory,
                "invalid-length.s04"
            )

            write(
                invalid_length_path,
                vcat(altered, sha256(altered))
            )

            @test_throws ArgumentError SyntherisML.gru_load_checkpoint(
                invalid_length_path
            )

            # =====================================
            # INVALID PAYLOAD LENGTH
            # =====================================

            altered = copy(bytes[1:end-33])

            invalid_payload_path = joinpath(
                directory,
                "invalid-payload.s04"
            )

            write(
                invalid_payload_path,
                vcat(altered, sha256(altered))
            )

            @test_throws ArgumentError SyntherisML.gru_load_checkpoint(
                invalid_payload_path
            )

        end

    end


    @testset "Malformed checkpoint metadata" begin

        parameters =
        SyntherisML.initialize_gru_language_model(
            Float32, 256, 4, 8;
            rng=MersenneTwister(493)
        )

        mktempdir() do directory

            original_path = joinpath(
                directory,
                "original.s04"
            )

            SyntherisML.gru_save_checkpoint(
                original_path,
                parameters;
                sequence_length=16,
                validation_loss=2.0
            )

            bytes = read(original_path)

            io = IOBuffer(bytes[1:end-32])

            magic = read(io, 8)

            n = Int(ltoh(read(io, UInt32)))

            original_header = TOML.parse(
                String(read(io, n))
            )

            payload = read(io)

            invalid_fields = (
            ("format_version", 999),
            ("model_version", "unknown"),
            ("architecture", "transformer"),
            ("tokenizer", "unknown"),
            ("precision", "Float16"),
            ("vocab_size", 128),
            ("embedding_dim", -1),
            ("hidden_dim", typemax(Int)),
            ("sequence_length", 0),
            ("epoch", -1),
            ("validation_loss", -1.0),
            ("validation_loss", Inf),
            ("metadata", "invalid")
            )

            for (i, (key, value)) in enumerate(invalid_fields)

                header = deepcopy(original_header)

                header[key] = value

                header_io = IOBuffer()

                TOML.print(header_io, header)

                header_bytes = take!(header_io)

                content = IOBuffer()

                write(content, magic)

                write(
                    content,
                    htol(UInt32(length(header_bytes)))
                )

                write(content, header_bytes)

                write(content, payload)

                altered = take!(content)

                path = joinpath(
                    directory,
                    "invalid-$i.s04"
                )

                write(
                    path,
                    vcat(altered, sha256(altered))
                )

                @test_throws ArgumentError SyntherisML.gru_load_checkpoint(
                    path
                )

            end

        end

    end


    @testset "Invalid checkpoint parameters" begin

        parameters =
        SyntherisML.initialize_gru_language_model(
            Float32, 256, 4, 8;
            rng=MersenneTwister(494)
        )

        mktempdir() do directory

            path = joinpath(directory, "invalid.s04")

            for loss in (-1.0, Inf, NaN)

                @test_throws ArgumentError SyntherisML.gru_save_checkpoint(
                    path,
                    parameters;
                        sequence_length=16,
                        validation_loss=loss
                )

            end

            @test_throws ArgumentError SyntherisML.gru_save_checkpoint(
                path,
                parameters;
                    sequence_length=0,
                    validation_loss=1.0
            )

            @test_throws ArgumentError SyntherisML.gru_save_checkpoint(
                path,
                parameters;
                    sequence_length=16,
                    epoch=-1,
                    validation_loss=1.0
            )

            parameters.embeddings[1, 1] = Float32(NaN)

            @test_throws ArgumentError SyntherisML.gru_save_checkpoint(
                path,
                parameters;
                    sequence_length=16,
                    validation_loss=1.0
            )

            @test !isfile(path)

        end

    end

end