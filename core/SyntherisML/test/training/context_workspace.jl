using Test

@testset "Context workspace architecture · 27.2A" begin

    Workspace = SyntherisML.ContextWorkspace
    buffer_bytes = SyntherisML.workspace_buffer_bytes

    @testset "Dimensions and precision" begin

        for T in (Float32, Float64)

            V = 65
            C = 8
            D = 32
            F = 128
            B = 256
            U = C * D

            w = Workspace(T, V, C, D, F, B)

            @test w isa Workspace{T}

            @test w.vocabulary_size == V
            @test w.context_length == C
            @test w.embedding_dim == D
            @test w.hidden_units == F
            @test w.batch_capacity == B

            @test size(w.context_features) == (U, B)
            @test size(w.hidden_representations) == (F, B)
            @test size(w.logits) == (V, B)

            @test size(w.logit_grads) == (V, B)
            @test size(w.hidden_grads) == (F, B)
            @test size(w.context_grads) == (U, B)

            @test size(w.embedding_grads) == (V, D)
            @test size(w.hidden_weight_grads) == (F, U)
            @test size(w.hidden_bias_grads) == (F,)
            @test size(w.output_weight_grads) == (V, F)
            @test size(w.output_bias_grads) == (V,)

            buffers = (
            w.context_features,
            w.hidden_representations,
            w.logits,
            w.logit_grads,
            w.hidden_grads,
            w.context_grads,
            w.embedding_grads,
            w.hidden_weight_grads,
            w.hidden_bias_grads,
            w.output_weight_grads,
            w.output_bias_grads
            )

            for buffer in buffers

                @test eltype(buffer) === T
                @test all(iszero, buffer)

            end

            # Raw tensor storage verification.

            expected_elements = (
            2 * U * B +
            2 * F * B +
            2 * V * B +
            V * D +
            F * U +
            F +
            V * F +
            V
            )

            @test buffer_bytes(w) ==
            expected_elements * sizeof(T)

            @test buffer_bytes(w) ==
            sum(length, buffers) * sizeof(T)

        end

    end

    @testset "Independent buffer ownership" begin

        w = Workspace(Float32, 17, 4, 8, 16, 32)

        buffers = (
        w.context_features,
        w.hidden_representations,
        w.logits,
        w.logit_grads,
        w.hidden_grads,
        w.context_grads,
        w.embedding_grads,
        w.hidden_weight_grads,
        w.hidden_bias_grads,
        w.output_weight_grads,
        w.output_bias_grads
        )

        for i in eachindex(buffers)

            for j in (i + 1):length(buffers)

                @test !Base.mightalias(
                    buffers[i],
                    buffers[j]
                )

            end

        end

        @test !ismutabletype(typeof(w))

    end

    @testset "Independent workspace ownership" begin

        w1 = Workspace(Float32, 17, 4, 8, 16, 32)
        w2 = Workspace(Float32, 17, 4, 8, 16, 32)

        w1.logits .= 42.0f0

        @test all(==(42.0f0), w1.logits)
        @test all(iszero, w2.logits)
        @test !Base.mightalias(w1.logits, w2.logits)

    end

    @testset "Buffer reuse" begin

        w = Workspace(Float32, 17, 4, 8, 16, 32)

        original_buffer = w.logits

        fill!(w.logits, 5.0f0)

        @test w.logits === original_buffer
        @test all(==(5.0f0), w.logits)

        fill!(w.logits, -3.0f0)

        @test w.logits === original_buffer
        @test all(==(-3.0f0), w.logits)

    end

    @testset "Batch capacity scaling" begin

        V = 65
        C = 8
        D = 32
        F = 128
        U = C * D

        small = Workspace(Float32, V, C, D, F, 32)
        large = Workspace(Float32, V, C, D, F, 256)

        @test size(small.embedding_grads) ==
        size(large.embedding_grads)

        @test size(small.hidden_weight_grads) ==
        size(large.hidden_weight_grads)

        @test size(small.output_weight_grads) ==
        size(large.output_weight_grads)

        expected_difference =
        (2 * U + 2 * F + 2 * V) *
        (256 - 32) *
        sizeof(Float32)

        @test buffer_bytes(large) - buffer_bytes(small) ==
        expected_difference

    end

    @testset "Minimum workspace dimensions" begin

        w = Workspace(Float32, 1, 1, 1, 1, 1)

        @test size(w.context_features) == (1, 1)
        @test size(w.logits) == (1, 1)
        @test size(w.embedding_grads) == (1, 1)
        @test buffer_bytes(w) == 11 * sizeof(Float32)

    end

    @testset "Input validation" begin

        @test_throws ArgumentError Workspace(
            Float32, 0, 8, 32, 128, 256
        )

        @test_throws ArgumentError Workspace(
            Float32, 65, 0, 32, 128, 256
        )

        @test_throws ArgumentError Workspace(
            Float32, 65, 8, 0, 128, 256
        )

        @test_throws ArgumentError Workspace(
            Float32, 65, 8, 32, 0, 256
        )

        @test_throws ArgumentError Workspace(
            Float32, 65, 8, 32, 128, 0
        )

        @test_throws ArgumentError Workspace(
            Float32, 65, 8, 32, 128, -1
        )

        @test_throws ArgumentError Workspace(
            Float16, 65, 8, 32, 128, 256
        )

        @test_throws OverflowError Workspace(
            Float32, 1, typemax(Int), 2, 1, 1
        )

    end

end