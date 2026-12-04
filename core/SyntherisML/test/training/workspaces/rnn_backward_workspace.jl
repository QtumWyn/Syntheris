
using Test
using SyntherisML

@testset "RNN backward workspace" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            @testset "Workspace construction" begin

                for L in (0, 1, 7, 128)

                    D, H = 3, 5

                    workspace = SyntherisML.RNNBackwardWorkspace(
                        T, D, H, L
                    )

                    @test workspace isa
                    SyntherisML.RNNBackwardWorkspace{T}

                    @test workspace.input_dim == D
                    @test workspace.hidden_dim == H
                    @test workspace.sequence_length == L

                    @test size(workspace.delta_history) == (H, L)
                    @test size(workspace.input_grads) == (D, L)
                    @test length(workspace.initial_hidden_grads) == H
                    @test size(workspace.input_weight_grads) == (H, D)
                    @test size(workspace.recurrent_weight_grads) == (H, H)
                    @test length(workspace.hidden_bias_grads) == H

                    @test workspace.delta_history isa Matrix{T}
                    @test workspace.input_grads isa Matrix{T}
                    @test workspace.initial_hidden_grads isa Vector{T}
                    @test workspace.input_weight_grads isa Matrix{T}
                    @test workspace.recurrent_weight_grads isa Matrix{T}
                    @test workspace.hidden_bias_grads isa Vector{T}

                    buffers = (
                    workspace.delta_history,
                    workspace.input_grads,
                    workspace.initial_hidden_grads,
                    workspace.input_weight_grads,
                    workspace.recurrent_weight_grads,
                    workspace.hidden_bias_grads
                    )

                    expected_elements = (
                    H * L +
                    D * L +
                    H +
                    H * D +
                    H * H +
                    H
                    )

                    actual_elements = sum(length, buffers)

                    @test actual_elements == expected_elements

                    @test sum(sizeof, buffers) ==
                    expected_elements * sizeof(T)

                end

            end

            @testset "Independent buffer storage" begin

                D, H, L = 3, 5, 7

                workspace = SyntherisML.RNNBackwardWorkspace(
                    T, D, H, L
                )

                buffers = (
                workspace.delta_history,
                workspace.input_grads,
                workspace.initial_hidden_grads,
                workspace.input_weight_grads,
                workspace.recurrent_weight_grads,
                workspace.hidden_bias_grads
                )

                for i in eachindex(buffers)

                    for j in (i + 1):length(buffers)

                        @test !Base.mightalias(
                            buffers[i], buffers[j]
                        )

                    end

                end

                # Populate each buffer with a distinct value.

                for (index, buffer) in enumerate(buffers)

                    fill!(buffer, T(index))

                end

                for (index, buffer) in enumerate(buffers)

                    @test all(==(T(index)), buffer)

                end

            end

            @testset "Independent workspaces" begin

                D, H, L = 3, 5, 7

                first_workspace = SyntherisML.RNNBackwardWorkspace(
                    T, D, H, L
                )

                second_workspace = SyntherisML.RNNBackwardWorkspace(
                    T, D, H, L
                )

                fields = (
                :delta_history,
                :input_grads,
                :initial_hidden_grads,
                :input_weight_grads,
                :recurrent_weight_grads,
                :hidden_bias_grads
                )

                for field in fields

                    first_buffer = getproperty(
                        first_workspace, field
                    )

                    second_buffer = getproperty(
                        second_workspace, field
                    )

                    @test !Base.mightalias(
                        first_buffer, second_buffer
                    )

                    fill!(first_buffer, T(42))
                    fill!(second_buffer, T(-1))

                    @test all(==(T(42)), first_buffer)
                    @test all(==(T(-1)), second_buffer)

                end

            end

            @testset "Invalid dimensions" begin

                @test_throws ArgumentError SyntherisML.RNNBackwardWorkspace(
                    T, 0, 5, 7
                )

                @test_throws ArgumentError SyntherisML.RNNBackwardWorkspace(
                    T, -1, 5, 7
                )

                @test_throws ArgumentError SyntherisML.RNNBackwardWorkspace(
                    T, 3, 0, 7
                )

                @test_throws ArgumentError SyntherisML.RNNBackwardWorkspace(
                    T, 3, -1, 7
                )

                @test_throws ArgumentError SyntherisML.RNNBackwardWorkspace(
                    T, 3, 5, -1
                )

            end

        end

    end

    @testset "Benchmark workspace memory footprint" begin

        workspace = SyntherisML.RNNBackwardWorkspace(
            Float32, 32, 128, 128
        )

        buffers = (
        workspace.delta_history,
        workspace.input_grads,
        workspace.initial_hidden_grads,
        workspace.input_weight_grads,
        workspace.recurrent_weight_grads,
        workspace.hidden_bias_grads
        )

        @test sum(length, buffers) == 41216
        @test sum(sizeof, buffers) == 164864

    end

end
