using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "Syntheris-0.3 release components" begin
    for T in (Float32, Float64)
        @testset "$T" begin
            V, D, H, L = 256, 4, 8, 5
            p = SyntherisML.rnn_initialize_parameters(MersenneTwister(346), T, V, D, H)
            original = deepcopy(p)
            h0 = T(0.1) .* randn(MersenneTwister(347), T, H)
            hidden_original = copy(h0)
            prompt = UInt8.([0, 255, 65, 22])
            prompt_original = copy(prompt)
            w = SyntherisML.RNNGenerationWorkspace(T, V, H)

            @testset "Stateful greedy decoding" begin
                expected = copy(prompt)
                for _ in 1:12
                    forward = SyntherisML.rnn_language_forward(p, expected, h0)
                    push!(expected, UInt8(argmax(@view(forward.logits[:, end])) - 1))
                end
                generated = Vector{UInt8}(undef, 12)
                SyntherisML.rnn_generate_bytes!(generated, w, p, prompt, h0;
                    rng=MersenneTwister(348), temperature=0.0)
                @test generated == expected[(length(prompt) + 1):end]
                @test p == original
                @test h0 == hidden_original
                @test prompt == prompt_original
                @test SyntherisML.rnn_generate_bytes(p, prompt, h0, 0;
                    rng=MersenneTwister(1)) == UInt8[]
            end

            @testset "Sampling and deterministic ties" begin
                a = SyntherisML.rnn_generate_bytes(p, prompt, h0, 32;
                    rng=MersenneTwister(349), temperature=0.8)
                b = SyntherisML.rnn_generate_bytes(p, prompt, h0, 32;
                    rng=MersenneTwister(349), temperature=0.8)
                @test a == b
                @test length(a) == 32
                tied = deepcopy(p)
                for array in values(tied)
                    fill!(array, zero(T))
                end
                @test SyntherisML.rnn_generate_bytes(tied, prompt, h0, 4;
                    rng=MersenneTwister(1), temperature=0.0) == zeros(UInt8, 4)
                tied.output_bias[end] = T(100)
                @test SyntherisML.rnn_generate_bytes(tied, prompt, h0, 4;
                    rng=MersenneTwister(1), temperature=0.0) == fill(UInt8(255), 4)
                # Extreme finite logits and small temperature: stable max subtraction.
                fill!(tied.output_bias, -floatmax(T))
                tied.output_bias[end] = floatmax(T)
                @test SyntherisML.rnn_generate_bytes(tied, prompt, h0, 4;
                    rng=MersenneTwister(1), temperature=0.001) == fill(UInt8(255), 4)
                @test p == original
            end

            @testset "Generation validation" begin
                out = fill(UInt8(17), 4)
                for temperature in (-1.0, Inf, NaN)
                    @test_throws ArgumentError SyntherisML.rnn_generate_bytes!(out, w, p, prompt, h0;
                        rng=MersenneTwister(1), temperature=temperature)
                    @test out == fill(UInt8(17), 4)
                end
                @test_throws ArgumentError SyntherisML.rnn_generate_bytes!(out, w, p, UInt8[], h0;
                    rng=MersenneTwister(1))
                @test_throws ArgumentError SyntherisML.rnn_generate_bytes!(prompt, w, p, prompt, h0;
                    rng=MersenneTwister(1))
                @test_throws DimensionMismatch SyntherisML.rnn_generate_bytes!(out,
                    SyntherisML.RNNGenerationWorkspace(T, V, H + 1), p, prompt, h0;
                    rng=MersenneTwister(1))
                @test p == original
            end

            @testset "Checkpoint roundtrip and corruption" begin
                mktempdir() do dir
                    path = joinpath(dir, "model.s03")
                    metadata = Dict("seed" => 346, "description" => "roundtrip")
                    SyntherisML.rnn_save_checkpoint(path, p; sequence_length=L,
                        epoch=2, validation_loss=3.0, metadata=metadata)
                    restored = SyntherisML.rnn_load_checkpoint(path)
                    @test keys(restored.parameters) == keys(p)
                    for name in keys(p)
                        a = getproperty(p, name)
                        b = getproperty(restored.parameters, name)
                        @test typeof(a) == typeof(b)
                        @test size(a) == size(b)
                        @test a == b
                        @test a !== b
                        @test collect(reinterpret(UInt8, vec(a))) == collect(reinterpret(UInt8, vec(b)))
                    end
                    @test restored.header["epoch"] == 2
                    @test restored.header["sequence_length"] == L
                    @test restored.header["validation_loss"] == 3.0
                    @test restored.header["metadata"]["seed"] == 346
                    @test SyntherisML.rnn_generate_bytes(p, prompt, h0, 8;
                        rng=MersenneTwister(1)) == SyntherisML.rnn_generate_bytes(
                        restored.parameters, prompt, h0, 8; rng=MersenneTwister(1))
                    @test_throws ArgumentError SyntherisML.rnn_save_checkpoint(path, p;
                        sequence_length=L, validation_loss=3.0)
                    bad = read(path)
                    bad[end] = xor(bad[end], UInt8(1))
                    badpath = joinpath(dir, "bad.s03")
                    write(badpath, bad)
                    @test_throws ArgumentError SyntherisML.rnn_load_checkpoint(badpath)
                    write(badpath, UInt8[1, 2, 3])
                    @test_throws ArgumentError SyntherisML.rnn_load_checkpoint(badpath)
                    @test_throws ArgumentError SyntherisML.rnn_save_checkpoint(joinpath(dir, "badloss.s03"), p;
                        sequence_length=L, validation_loss=NaN)
                    @test !isfile(joinpath(dir, "badloss.s03"))
                end
            end
        end
    end
    @testset "UTF-8 display" begin
        text = "Syntheris • საქართველო • 日本語"
        bytes = collect(codeunits(text))
        @test SyntherisML.rnn_display_bytes(bytes) == text
        malformed = UInt8[0xff, 0x41, 0xe2, 0x82]
        copy_before = copy(malformed)
        rendered = SyntherisML.rnn_display_bytes(malformed)
        @test isvalid(rendered)
        @test occursin('\ufffd', rendered)
        @test occursin('A', rendered)
        @test malformed == copy_before
    end
end
