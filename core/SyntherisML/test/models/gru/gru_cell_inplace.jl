
using Test
using Random
using LinearAlgebra
using SyntherisML

function gru_inplace_test_parameters(
rng::AbstractRNG,
::Type{T},
D::Int,
H::Int
) where {T<:AbstractFloat}

    scale = T(0.2)

    return (;
    reset_input_weights = scale .* randn(rng, T, H, D),
    reset_recurrent_weights = scale .* randn(rng, T, H, H),
    reset_bias = scale .* randn(rng, T, H),

    update_input_weights = scale .* randn(rng, T, H, D),
    update_recurrent_weights = scale .* randn(rng, T, H, H),
    update_bias = scale .* randn(rng, T, H),

    candidate_input_weights = scale .* randn(rng, T, H, D),
    candidate_recurrent_weights = scale .* randn(rng, T, H, H),
    candidate_bias = scale .* randn(rng, T, H)
    )
end

@testset "Preallocated GRU cell" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 5e-6 : 1e-12

            rng = MersenneTwister(351)

            @testset "Workspace construction" begin

                workspace = SyntherisML.GRUCellWorkspace(
                    T, 32, 128
                )

                @test workspace.input_dim == 32
                @test workspace.hidden_dim == 128

                buffers = (
                workspace.reset_gate,
                workspace.update_gate,
                workspace.reset_hidden,
                workspace.candidate_hidden,
                workspace.hidden
                )

                for buffer in buffers

                    @test length(buffer) == 128
                    @test eltype(buffer) === T

                end

                for i in eachindex(buffers)
                    for j in (i + 1):length(buffers)

                        @test !Base.mightalias(
                            buffers[i],
                            buffers[j]
                        )

                    end
                end

                @test SyntherisML.workspace_buffer_bytes(
                    workspace
                ) == 5 * 128 * sizeof(T)

            end

            @testset "Reference equivalence and reuse" begin

                for (D, H) in (
                (1, 1),
                (3, 5),
                (5, 3),
                (8, 16),
                (32, 128)
                )

                    parameters = gru_inplace_test_parameters(
                        rng, T, D, H
                    )

                    original_parameters = deepcopy(parameters)

                    workspace = SyntherisML.GRUCellWorkspace(
                        T, D, H
                    )

                    buffers = (
                    workspace.reset_gate,
                    workspace.update_gate,
                    workspace.reset_hidden,
                    workspace.candidate_hidden,
                    workspace.hidden
                    )

                    pointers = map(pointer, buffers)

                    for repetition in 1:5

                        input = randn(rng, T, D)

                        previous_hidden = tanh.(
                            randn(rng, T, H)
                        )

                        original_input = copy(input)
                        original_hidden = copy(previous_hidden)

                        expected = SyntherisML.gru_cell_forward(
                            input,
                            previous_hidden,
                            parameters
                        )

                        # Force every buffer to be overwritten.

                        for buffer in buffers
                            fill!(buffer, T(NaN))
                        end

                        result = SyntherisML.gru_cell_forward!(
                            workspace,
                            input,
                            previous_hidden,
                            parameters
                        )

                        @test result === nothing

                        actual = (
                        workspace.reset_gate,
                        workspace.update_gate,
                        workspace.candidate_hidden,
                        workspace.hidden
                        )

                        for (a, b) in zip(
                            actual, values(expected)
                        )

                            @test isapprox(
                                a, b;
                                    rtol=tolerance,
                                    atol=tolerance
                            )

                            @test all(isfinite, a)

                        end

                        expected_reset_hidden =
                        expected.reset_gate .* previous_hidden

                        @test isapprox(
                            workspace.reset_hidden,
                            expected_reset_hidden;
                                rtol=tolerance,
                                atol=tolerance
                        )

                        @test map(pointer, buffers) == pointers

                        @test input == original_input
                        @test previous_hidden == original_hidden
                        @test parameters == original_parameters

                    end

                end

            end

            @testset "Extreme gate activations" begin

                D, H = 1, 2

                parameters = gru_inplace_test_parameters(
                    rng, T, D, H
                )

                for buffer in values(parameters)
                    fill!(buffer, zero(T))
                end

                parameters.update_bias .= T.([1000, -1000])

                parameters.reset_bias .= T.([-1000, 1000])

                fill!(
                    parameters.candidate_bias,
                    atanh(T(0.2))
                )

                workspace = SyntherisML.GRUCellWorkspace(
                    T, D, H
                )

                input = T.([0.0])
                previous_hidden = T.([0.6, -0.4])

                SyntherisML.gru_cell_forward!(
                    workspace,
                    input,
                    previous_hidden,
                    parameters
                )

                @test workspace.reset_gate == T.([0, 1])
                @test workspace.update_gate == T.([1, 0])

                @test workspace.hidden[1] == previous_hidden[1]

                @test workspace.hidden[2] ≈ T(0.2)

            end

            @testset "Invalid arguments before mutation" begin

                D, H = 3, 5

                parameters = gru_inplace_test_parameters(
                    rng, T, D, H
                )

                workspace = SyntherisML.GRUCellWorkspace(
                    T, D, H
                )

                input = zeros(T, D)
                previous_hidden = zeros(T, H)

                buffers = (
                workspace.reset_gate,
                workspace.update_gate,
                workspace.reset_hidden,
                workspace.candidate_hidden,
                workspace.hidden
                )

                for buffer in buffers
                    fill!(buffer, T(42))
                end

                @test_throws DimensionMismatch SyntherisML.gru_cell_forward!(
                    workspace,
                    zeros(T, D + 1),
                    previous_hidden,
                    parameters
                )

                @test_throws ArgumentError SyntherisML.gru_cell_forward!(
                    workspace,
                    input,
                    workspace.hidden,
                    parameters
                )

                aliased_parameters = merge(
                    parameters,
                    (; reset_bias = workspace.reset_gate)
                )

                @test_throws ArgumentError SyntherisML.gru_cell_forward!(
                    workspace,
                    input,
                    previous_hidden,
                    aliased_parameters
                )

                invalid_input = copy(input)
                invalid_input[1] = T(NaN)

                @test_throws ArgumentError SyntherisML.gru_cell_forward!(
                    workspace,
                    invalid_input,
                    previous_hidden,
                    parameters
                )

                for buffer in buffers
                    @test all(==(T(42)), buffer)
                end

            end

            @testset "Invalid workspace dimensions" begin

                for (D, H) in (
                (0, 5),
                (-1, 5),
                (3, 0),
                (3, -1)
                )

                    @test_throws ArgumentError SyntherisML.GRUCellWorkspace(
                        T, D, H
                    )

                end

            end

        end

    end

    @test_throws ArgumentError SyntherisML.GRUCellWorkspace(
        Float16, 3, 5
    )

end
