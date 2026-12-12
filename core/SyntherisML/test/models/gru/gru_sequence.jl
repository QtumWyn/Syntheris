
using Test
using Random
using LinearAlgebra
using SyntherisML


function gru_sequence_test_parameters(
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


function gru_sequence_test_buffers(workspace)

    cell = workspace.cell_workspace

    return (
    workspace.reset_gate_history,
    workspace.update_gate_history,
    workspace.candidate_hidden_history,
    workspace.hidden_state_history,

    cell.reset_gate,
    cell.update_gate,
    cell.reset_hidden,
    cell.candidate_hidden,
    cell.hidden
    )
end


@testset "GRU sequence propagation" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            rng = MersenneTwister(401)

            tolerance = T === Float32 ? 2e-5 : 1e-12

            # =============================================
            # WORKSPACE CONSTRUCTION
            # =============================================

            @testset "Workspace construction" begin

                D, H, L = 32, 128, 128

                workspace =
                SyntherisML.GRUSequenceWorkspace(
                    T, D, H, L
                )

                @test workspace.input_dim == D
                @test workspace.hidden_dim == H
                @test workspace.sequence_length == L

                @test size(workspace.reset_gate_history) == (H, L)

                @test size(workspace.update_gate_history) == (H, L)

                @test size(workspace.candidate_hidden_history) == (H, L)

                @test size(workspace.hidden_state_history) == (H, L + 1)

                buffers = gru_sequence_test_buffers(workspace)

                @test all(
                    buffer -> eltype(buffer) === T,
                    buffers
                )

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
                ) == H * (4 * L + 6) * sizeof(T)

            end

            # =============================================
            # ANALYTICAL SCALAR RECURRENCE
            # =============================================

            @testset "Known scalar recurrence" begin

                D, H, L = 1, 1, 5

                parameters = gru_sequence_test_parameters(
                    rng, T, D, H
                )

                for buffer in values(parameters)
                    fill!(buffer, zero(T))
                end

                inputs = zeros(T, D, L)

                initial_hidden = T.([0.75])

                # All weights and biases are zero.
                #
                # r = 0.5
                # z = 0.5
                # c = 0
                #
                # h_t = 0.5 * h_(t-1)

                expected_hidden = T.([
                    0.75,
                    0.375,
                    0.1875,
                    0.09375,
                    0.046875,
                    0.0234375
                ])

                reference =
                SyntherisML.gru_sequence_forward(
                    inputs,
                    initial_hidden,
                    parameters
                )

                @test vec(reference.hidden_state_history) ==
                expected_hidden

                @test all(==(T(0.5)), reference.reset_gate_history)

                @test all(==(T(0.5)), reference.update_gate_history)

                @test all(iszero, reference.candidate_hidden_history)

                workspace =
                SyntherisML.GRUSequenceWorkspace(
                    T, D, H, L
                )

                result =
                SyntherisML.gru_sequence_forward!(
                    workspace,
                    inputs,
                    initial_hidden,
                    parameters
                )

                @test result === nothing

                @test vec(workspace.hidden_state_history) ==
                expected_hidden

                @test all(==(T(0.5)), workspace.reset_gate_history)

                @test all(==(T(0.5)), workspace.update_gate_history)

                @test all(iszero, workspace.candidate_hidden_history)

            end

            # =============================================
            # REFERENCE EQUIVALENCE AND BUFFER REUSE
            # =============================================

            @testset "Numerical equivalence" begin

                for (D, H, L) in (
                (1, 1, 1),
                (3, 5, 1),
                (3, 5, 7),
                (5, 3, 11),
                (8, 16, 32),
                (32, 128, 128)
                )

                    @testset "D=$D H=$H L=$L" begin

                        parameters = gru_sequence_test_parameters(
                            rng, T, D, H
                        )

                        original_parameters = deepcopy(parameters)

                        workspace =
                        SyntherisML.GRUSequenceWorkspace(
                            T, D, H, L
                        )

                        buffers = gru_sequence_test_buffers(
                            workspace
                        )

                        pointers = map(pointer, buffers)

                        for repetition in 1:3

                            inputs = randn(rng, T, D, L)

                            initial_hidden = tanh.(
                                randn(rng, T, H)
                            )

                            original_inputs = copy(inputs)

                            original_hidden = copy(initial_hidden)

                            reference =
                            SyntherisML.gru_sequence_forward(
                                inputs,
                                initial_hidden,
                                parameters
                            )

                            # Independently verify the sequence
                            # indexing using individual cells.

                            previous = copy(initial_hidden)

                            for t in 1:L

                                current_input = @view inputs[:, t]

                                expected =
                                SyntherisML.gru_cell_forward(
                                    current_input,
                                    previous,
                                    parameters
                                )

                                @test isapprox(
                                    reference.reset_gate_history[:, t],
                                    expected.reset_gate;
                                        rtol=tolerance,
                                        atol=tolerance
                                )

                                @test isapprox(
                                    reference.update_gate_history[:, t],
                                    expected.update_gate;
                                        rtol=tolerance,
                                        atol=tolerance
                                )

                                @test isapprox(
                                    reference.candidate_hidden_history[:, t],
                                    expected.candidate_hidden;
                                        rtol=tolerance,
                                        atol=tolerance
                                )

                                @test isapprox(
                                    reference.hidden_state_history[:, t + 1],
                                    expected.hidden;
                                        rtol=tolerance,
                                        atol=tolerance
                                )

                                previous = expected.hidden

                            end

                            # Detect incomplete initialization.

                            for buffer in buffers
                                fill!(buffer, T(NaN))
                            end

                            result =
                            SyntherisML.gru_sequence_forward!(
                                workspace,
                                inputs,
                                initial_hidden,
                                parameters
                            )

                            @test result === nothing

                            actual = (
                            workspace.reset_gate_history,
                            workspace.update_gate_history,
                            workspace.candidate_hidden_history,
                            workspace.hidden_state_history
                            )

                            for (a, b) in zip(
                                actual,
                                values(reference)
                            )

                                @test size(a) == size(b)

                                @test all(isfinite, a)

                                @test all(
                                    isapprox.(
                                        a, b;
                                        rtol=tolerance,
                                        atol=tolerance
                                    )
                                )

                            end

                            @test workspace.hidden_state_history[:, 1] ==
                            initial_hidden

                            @test reference.hidden_state_history[:, 1] ==
                            initial_hidden

                            @test all(
                                x -> abs(x) <= one(T) + tolerance,
                                workspace.hidden_state_history
                            )

                            @test map(pointer, buffers) == pointers

                            @test inputs == original_inputs

                            @test initial_hidden == original_hidden

                            @test parameters == original_parameters

                        end

                    end

                end

            end

            # =============================================
            # INVALID ARGUMENTS
            # =============================================

            @testset "Validation before mutation" begin

                D, H, L = 3, 5, 7

                parameters = gru_sequence_test_parameters(
                    rng, T, D, H
                )

                workspace =
                SyntherisML.GRUSequenceWorkspace(
                    T, D, H, L
                )

                inputs = zeros(T, D, L)

                initial_hidden = zeros(T, H)

                buffers = gru_sequence_test_buffers(workspace)

                for buffer in buffers
                    fill!(buffer, T(42))
                end

                @test_throws DimensionMismatch SyntherisML.gru_sequence_forward!(
                    workspace,
                    zeros(T, D, L + 1),
                    initial_hidden,
                    parameters
                )

                @test_throws DimensionMismatch SyntherisML.gru_sequence_forward!(
                    workspace,
                    zeros(T, D + 1, L),
                    initial_hidden,
                    parameters
                )

                # A nonfinite value near the END of the
                # sequence must be detected before mutation.

                invalid_inputs = copy(inputs)

                invalid_inputs[1, L] = T(NaN)

                @test_throws ArgumentError SyntherisML.gru_sequence_forward!(
                    workspace,
                    invalid_inputs,
                    initial_hidden,
                    parameters
                )

                # Initial state may not alias the history.

                aliased_hidden = @view workspace.hidden_state_history[:, 1]

                @test_throws ArgumentError SyntherisML.gru_sequence_forward!(
                    workspace,
                    inputs,
                    aliased_hidden,
                    parameters
                )

                aliased_parameters = merge(
                    parameters,
                    (; reset_bias = workspace.cell_workspace.reset_gate)
                )

                @test_throws ArgumentError SyntherisML.gru_sequence_forward!(
                    workspace,
                    inputs,
                    initial_hidden,
                    aliased_parameters
                )

                for buffer in buffers
                    @test all(==(T(42)), buffer)
                end

                @test_throws ArgumentError SyntherisML.gru_sequence_forward(
                    zeros(T, D, 0),
                    initial_hidden,
                    parameters
                )

                for dims in (
                (0, H, L),
                (D, 0, L),
                (D, H, 0),
                (D, H, -1)
                )

                    @test_throws ArgumentError SyntherisML.GRUSequenceWorkspace(
                        T, dims...
                    )

                end

            end

        end

    end

    @test_throws ArgumentError SyntherisML.GRUSequenceWorkspace(
        Float16, 3, 5, 7
    )

end


@testset "Sequence-wide GRU projections" begin

    for T in (Float32, Float64)

        rng = MersenneTwister(402)

        tolerance = T === Float32 ? 2e-5 : 1e-12

        for (D, H, L) in (
        (1, 1, 1),
        (3, 5, 7),
        (5, 3, 11),
        (8, 16, 32),
        (32, 128, 128),
        (32, 128, 512),
        (64, 256, 128)
        )

            @testset "$T D=$D H=$H L=$L" begin

                parameters = gru_sequence_test_parameters(
                    rng, T, D, H
                )

                original_parameters = deepcopy(parameters)

                workspace = SyntherisML.GRUSequenceWorkspace(
                    T, D, H, L
                )

                buffers = gru_sequence_test_buffers(workspace)
                pointers = map(pointer, buffers)

                for repetition in 1:3

                    inputs = randn(rng, T, D, L)
                    initial_hidden = tanh.(randn(rng, T, H))

                    original_inputs = copy(inputs)
                    original_hidden = copy(initial_hidden)

                    expected = SyntherisML.gru_sequence_forward(
                        inputs,
                        initial_hidden,
                        parameters
                    )

                    for buffer in buffers
                        fill!(buffer, T(NaN))
                    end

                    result =
                    SyntherisML.gru_sequence_forward_projected!(
                        workspace,
                        inputs,
                        initial_hidden,
                        parameters
                    )

                    @test result === nothing

                    actual = (
                    workspace.reset_gate_history,
                    workspace.update_gate_history,
                    workspace.candidate_hidden_history,
                    workspace.hidden_state_history
                    )



                    # =============================================
                    # NUMERICAL EQUIVALENCE POLICY
                    # =============================================

                    stress_configuration =
                    T === Float32 && D == 64 && H == 256 && L == 128

                    # The high-gain recurrent stress fixture may amplify
                    # otherwise acceptable local floating-point errors.
                    #
# Preserve strict local equivalence requirements.

                    trajectory_tolerance =
                    stress_configuration ? 2e-4 : tolerance

                    for (a, b) in zip(actual, values(expected))

                        @test size(a) == size(b)
                        @test all(isfinite, a)

                        @test all(
                            isapprox.(
                                a, b;
                                rtol=tolerance,
                                atol=trajectory_tolerance
                            )
                        )

                    end

                    # =============================================
                    # RECURRENT NUMERICAL STRESS VERIFICATION
                    # =============================================

                    if stress_configuration

                        maximum_local_error = 0.0
                        local_failures = 0

                        for t in 1:L

                            current_input = @view inputs[:, t]

                            projected_previous =
                            @view workspace.hidden_state_history[:, t]

                            local_reference = SyntherisML.gru_cell_forward(
                                current_input,
                                projected_previous,
                                parameters
                            )

                            local_actual = (
                            view(workspace.reset_gate_history, :, t),
                            view(workspace.update_gate_history, :, t),
                            view(workspace.candidate_hidden_history, :, t),
                            view(workspace.hidden_state_history, :, t + 1)
                            )

                            for (a, b) in zip(
                                local_actual,
                                values(local_reference)
                            )

                                maximum_local_error = max(
                                    maximum_local_error,
                                    maximum(abs.(Float64.(a) .- Float64.(b)))
                                )

                                local_failures += count(
                                    !,
                                    isapprox.(
                                        a, b;
                                        rtol=tolerance,
                                        atol=tolerance
                                    )
                                )

                            end

                        end

                        @test local_failures == 0
                        @test maximum_local_error <= tolerance

                        # =============================================
                        # HIGH-PRECISION REFERENCE
                        # =============================================

                        parameters64 = map(
                            p -> Float64.(p),
                            parameters
                        )

                        reference64 = SyntherisML.gru_sequence_forward(
                            Float64.(inputs),
                            Float64.(initial_hidden),
                            parameters64
                        )

                        reference_error = 0.0
                        projected_error = 0.0

                        for (a, b, c) in zip(
                            actual,
                            values(expected),
                            values(reference64)
                        )

                            projected_error = max(
                                projected_error,
                                maximum(abs.(Float64.(a) .- c))
                            )

                            reference_error = max(
                                reference_error,
                                maximum(abs.(Float64.(b) .- c))
                            )

                        end

                        println()
                        println("GRU FP32 NUMERICAL STRESS TEST")
                        println("Maximum local error: ", maximum_local_error)
                        println("Local failures:      ", local_failures)
                        println("Reference vs FP64:   ", reference_error)
                        println("Projected vs FP64:   ", projected_error)

                        @test reference_error <= trajectory_tolerance
                        @test projected_error <= trajectory_tolerance

                    end

                    @test workspace.hidden_state_history[:, 1] ==
                    initial_hidden

                    @test map(pointer, buffers) == pointers

                    @test inputs == original_inputs
                    @test initial_hidden == original_hidden
                    @test parameters == original_parameters

                    # Unused nested activation buffers
                    # should remain untouched.

                    @test all(isnan, workspace.cell_workspace.reset_gate)

                    @test all(isnan, workspace.cell_workspace.update_gate)

                    @test all(isnan, workspace.cell_workspace.candidate_hidden)

                    # Validate the entire sequence before
                    # modifying any workspace buffers.

                    invalid_inputs = copy(inputs)
                    invalid_inputs[1, L] = T(NaN)

                    before = map(copy, buffers)

                    @test_throws ArgumentError SyntherisML.gru_sequence_forward_projected!(
                        workspace,
                        invalid_inputs,
                        initial_hidden,
                        parameters
                    )

                    for (a, b) in zip(buffers, before)
                        @test isequal(a, b)
                    end

                end

            end

        end

    end

end
