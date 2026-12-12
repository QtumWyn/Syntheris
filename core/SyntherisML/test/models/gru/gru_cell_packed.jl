
using Test
using Random
using LinearAlgebra
using SyntherisML

function gru_packed_test_parameters(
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

@testset "Packed GRU cell" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 5e-6 : 1e-12

            rng = MersenneTwister(392)

            @testset "Packing and numerical equivalence" begin

                for (D, H) in (
                (1, 1),
                (3, 5),
                (5, 3),
                (8, 16),
                (32, 128)
                )

                    @testset "D=$D H=$H" begin

                        parameters = gru_packed_test_parameters(
                            rng, T, D, H
                        )

                        # Validate the original parameters
                        # before creating the packed snapshot.

                        SyntherisML._validate_gru_cell(
                            zeros(T, D),
                            zeros(T, H),
                            parameters
                        )

                        packed =
                        SyntherisML._gru_pack_parameters_prevalidated(
                            parameters
                        )

                        # =============================================
                        # PACKED PARAMETER LAYOUT
                        # =============================================

                        @test size(packed.input_weights) == (3 * H, D)

                        @test size(
                            packed.gate_recurrent_weights
                        ) == (2 * H, H)

                        @test packed.input_weights[1:H, :] ==
                        parameters.reset_input_weights

                        @test packed.input_weights[
                            (H + 1):(2 * H), :
                        ] == parameters.update_input_weights

                        @test packed.input_weights[
                            (2 * H + 1):(3 * H), :
                        ] == parameters.candidate_input_weights

                        @test packed.gate_recurrent_weights[1:H, :] ==
                        parameters.reset_recurrent_weights

                        @test packed.gate_recurrent_weights[
                            (H + 1):(2 * H), :
                        ] == parameters.update_recurrent_weights

                        @test packed.candidate_recurrent_weights ==
                        parameters.candidate_recurrent_weights

                        @test packed.reset_bias == parameters.reset_bias
                        @test packed.update_bias == parameters.update_bias
                        @test packed.candidate_bias == parameters.candidate_bias

                        @test all(
                            buffer -> eltype(buffer) === T,
                            values(packed)
                        )

                        @test sum(length, values(packed)) ==
                        sum(length, values(parameters))

                        for original in values(parameters)
                            for packed_buffer in values(packed)

                                @test !Base.mightalias(
                                    original,
                                    packed_buffer
                                )

                            end
                        end

                        # =============================================
                        # WORKSPACE VALIDATION
                        # =============================================

                        workspace =
                        SyntherisML.GRUPackedCellWorkspace(T, D, H)

                        @test workspace.input_dim == D
                        @test workspace.hidden_dim == H

                        @test length(workspace.input_projection) == 3 * H
                        @test length(workspace.recurrent_projection) == 2 * H
                        @test length(workspace.reset_hidden) == H
                        @test length(workspace.hidden) == H

                        buffers = (
                        workspace.input_projection,
                        workspace.recurrent_projection,
                        workspace.reset_hidden,
                        workspace.hidden
                        )

                        @test all(
                            buffer -> eltype(buffer) === T,
                            buffers
                        )

                        @test SyntherisML.workspace_buffer_bytes(
                            workspace
                        ) == 7 * H * sizeof(T)

                        for i in eachindex(buffers)
                            for j in (i + 1):length(buffers)

                                @test !Base.mightalias(
                                    buffers[i],
                                    buffers[j]
                                )

                            end
                        end

                        pointers = map(pointer, buffers)

                        packed_before = deepcopy(packed)

                        # =============================================
                        # REPEATED NUMERICAL EQUIVALENCE
                        # =============================================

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

                            # Detect incomplete buffer initialization.

                            for buffer in buffers
                                fill!(buffer, T(NaN))
                            end

                            result =
                            SyntherisML._gru_cell_forward_packed_prevalidated!(
                                workspace,
                                input,
                                previous_hidden,
                                packed
                            )

                            @test result === nothing

                            reset_gate = @view workspace.input_projection[1:H]

                            update_gate = @view workspace.input_projection[
                                (H + 1):(2 * H)
                            ]

                            candidate_hidden = @view workspace.input_projection[
                                (2 * H + 1):(3 * H)
                            ]

                            actual = (
                            reset_gate,
                            update_gate,
                            candidate_hidden,
                            workspace.hidden
                            )

                            for (a, b) in zip(actual, values(expected))

                                @test isapprox(
                                    a, b;
                                        rtol=tolerance,
                                        atol=tolerance
                                )

                                @test all(isfinite, a)

                            end

                            @test isapprox(
                                workspace.reset_hidden,
                                expected.reset_gate .* previous_hidden;
                                    rtol=tolerance,
                                    atol=tolerance
                            )

                            @test map(pointer, buffers) == pointers

                            @test input == original_input
                            @test previous_hidden == original_hidden
                            @test packed == packed_before

                        end

                        # =============================================
                        # PACKED SNAPSHOT INDEPENDENCE
                        # =============================================

                        for buffer in values(parameters)
                            buffer[1] += one(T)
                        end

                        @test packed == packed_before

                    end

                end

            end

            @testset "Extreme gate activations" begin

                D, H = 1, 2

                parameters = gru_packed_test_parameters(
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

                input = T.([0])
                previous_hidden = T.([0.6, -0.4])

                SyntherisML._validate_gru_cell(
                    input, previous_hidden, parameters
                )

                packed =
                SyntherisML._gru_pack_parameters_prevalidated(
                    parameters
                )

                workspace =
                SyntherisML.GRUPackedCellWorkspace(T, D, H)

                SyntherisML._gru_cell_forward_packed_prevalidated!(
                    workspace,
                    input,
                    previous_hidden,
                    packed
                )

                @test workspace.input_projection[1:H] ==
                T.([0, 1])

                @test workspace.input_projection[
                    (H + 1):(2 * H)
                ] == T.([1, 0])

                @test workspace.hidden[1] == previous_hidden[1]

                @test workspace.hidden[2] ≈ T(0.2)

            end

            @testset "Invalid workspace dimensions" begin

                for (D, H) in (
                (0, 5),
                (-1, 5),
                (3, 0),
                (3, -1)
                )

                    @test_throws ArgumentError SyntherisML.GRUPackedCellWorkspace(
                        T, D, H
                    )

                end

            end

        end

    end

    @test_throws ArgumentError SyntherisML.GRUPackedCellWorkspace(
        Float16, 3, 5
    )

end



@testset "Packed accumulating GRU cell" begin

    for T in (Float32, Float64)

        tolerance = T === Float32 ? 5e-6 : 1e-12

        rng = MersenneTwister(393)

        for (D, H) in (
        (1, 1),
        (3, 5),
        (5, 3),
        (8, 16),
        (32, 128),
        (64, 256)
        )

            @testset "$T D=$D H=$H" begin

                parameters = gru_packed_test_parameters(
                    rng, T, D, H
                )

                SyntherisML._validate_gru_cell(
                    zeros(T, D),
                    zeros(T, H),
                    parameters
                )

                packed =
                SyntherisML._gru_pack_parameters_prevalidated(
                    parameters
                )

                workspace =
                SyntherisML.GRUPackedCellWorkspace(T, D, H)

                packed_before = deepcopy(packed)

                for repetition in 1:5

                    input = randn(rng, T, D)
                    previous_hidden = tanh.(randn(rng, T, H))

                    original_input = copy(input)
                    original_hidden = copy(previous_hidden)

                    expected = SyntherisML.gru_cell_forward(
                        input,
                        previous_hidden,
                        parameters
                    )

                    # Force complete buffer initialization.

                    fill!(workspace.input_projection, T(NaN))
                    fill!(workspace.recurrent_projection, T(NaN))
                    fill!(workspace.reset_hidden, T(NaN))
                    fill!(workspace.hidden, T(NaN))

                    result =
                    SyntherisML._gru_cell_forward_packed_accumulating_prevalidated!(
                        workspace,
                        input,
                        previous_hidden,
                        packed
                    )

                    @test result === nothing

                    reset_gate = @view workspace.input_projection[1:H]

                    update_gate = @view workspace.input_projection[
                        (H + 1):(2 * H)
                    ]

                    candidate_hidden = @view workspace.input_projection[
                        (2 * H + 1):(3 * H)
                    ]

                    actual = (
                    reset_gate,
                    update_gate,
                    candidate_hidden,
                    workspace.hidden
                    )

                    for (a, b) in zip(actual, values(expected))

                        @test isapprox(
                            a, b;
                                rtol=tolerance,
                                atol=tolerance
                        )

                        @test all(isfinite, a)

                    end

                    @test isapprox(
                        workspace.reset_hidden,
                        expected.reset_gate .* previous_hidden;
                            rtol=tolerance,
                            atol=tolerance
                    )

                    # The redundant recurrent buffer must
                    # remain completely untouched.

                    @test all(
                        isnan,
                        workspace.recurrent_projection
                    )

                    @test input == original_input
                    @test previous_hidden == original_hidden
                    @test packed == packed_before

                end

            end

        end

    end

end
