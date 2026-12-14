
using Test
using Random
using LinearAlgebra
using SyntherisML

function gru_bptt_test_parameters(
rng, ::Type{T}, D, H
) where {T<:AbstractFloat}

    scale = T(0.15)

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


function gru_bptt_finite_difference!(
objective, source, index;
step=1e-6
)

    original = source[index]

    try
        source[index] = original + step
        positive = objective()

        source[index] = original - step
        negative = objective()

        return (positive - negative) / (2 * step)

    finally
        source[index] = original
    end
end


@testset "GRU backpropagation through time" begin

    # =============================================
    # INDEPENDENT FINITE DIFFERENCES
    # =============================================

    @testset "Finite differences" begin

        T = Float64
        D, H, L = 2, 3, 4

        rng = MersenneTwister(431)

        parameters = gru_bptt_test_parameters(
            rng, T, D, H
        )

        inputs = randn(rng, T, D, L)
        initial_hidden = tanh.(randn(rng, T, H))
        hidden_gradients = randn(rng, T, H, L)

        forward = SyntherisML.gru_sequence_forward(
            inputs, initial_hidden, parameters
        )

        analytical = SyntherisML.gru_sequence_backward(
            inputs, forward, hidden_gradients, parameters
        )

        workspace =
        SyntherisML.GRUSequenceBackwardWorkspace(
            T, D, H, L
        )

        SyntherisML.gru_sequence_backward!(
            workspace,
            inputs,
            forward,
            hidden_gradients,
            parameters
        )

        objective = () -> begin
            result = SyntherisML.gru_sequence_forward(
                inputs, initial_hidden, parameters
            )

            states = @view result.hidden_state_history[:, 2:(L+1)]

            dot(hidden_gradients, states)
        end

        sources = (
        inputs,
        initial_hidden,
        values(parameters)...
        )

        references = (
        analytical.input_grads,
        analytical.initial_hidden_grads,
        values(analytical.parameter_grads)...
        )

        optimized = (
        workspace.input_grads,
        workspace.initial_hidden_grads,
        values(workspace.parameter_grads)...
        )

        derivative_count = 0
        maximum_error = 0.0

        for (source, reference, actual) in zip(
            sources, references, optimized
        )

            for i in eachindex(source)

                numerical = gru_bptt_finite_difference!(
                    objective, source, i
                )

                maximum_error = max(
                    maximum_error,
                    abs(reference[i] - numerical),
                    abs(actual[i] - numerical)
                )

                @test isapprox(
                    reference[i], numerical;
                        atol=2e-8, rtol=2e-6
                )

                @test isapprox(
                    actual[i], numerical;
                        atol=2e-8, rtol=2e-6
                )

                derivative_count += 1
            end
        end

        @test derivative_count == 65

        println("BPTT derivatives checked: ", derivative_count)
        println("Maximum numerical error: ", maximum_error)

    end


    # =============================================
    # KNOWN RECURRENT GRADIENT PATHWAY
    # =============================================

    @testset "Analytical retention pathway" begin

        for T in (Float32, Float64)

            D, H, L = 1, 1, 3

            parameters = gru_bptt_test_parameters(
                MersenneTwister(432), T, D, H
            )

            for buffer in values(parameters)
                fill!(buffer, zero(T))
            end

            inputs = zeros(T, D, L)
            initial_hidden = T[0.5]

            hidden_gradients = reshape(
                T[1, 2, 3], H, L
            )

            forward = SyntherisML.gru_sequence_forward(
                inputs, initial_hidden, parameters
            )

            reference =
            SyntherisML.gru_sequence_backward(
                inputs,
                forward,
                hidden_gradients,
                parameters
            )

            workspace =
            SyntherisML.GRUSequenceBackwardWorkspace(
                T, D, H, L
            )

            SyntherisML.gru_sequence_backward!(
                workspace,
                inputs,
                forward,
                hidden_gradients,
                parameters
            )

            @test reference.initial_hidden_grads == T[1.375]

            @test workspace.initial_hidden_grads == T[1.375]

            @test all(iszero, reference.input_grads)
            @test all(iszero, workspace.input_grads)

        end

    end


    # =============================================
    # REFERENCE PARITY AND WORKSPACE REUSE
    # =============================================

    @testset "Preallocated parity" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(433)

            tolerance = T === Float32 ? 2e-5 : 1e-12

            for (D, H, L) in (
            (1, 1, 1),
            (3, 5, 1),
            (3, 5, 4),
            (5, 3, 8),
            (8, 16, 32)
            )

                @testset "$T D=$D H=$H L=$L" begin

                    parameters = gru_bptt_test_parameters(
                        rng, T, D, H
                    )

                    workspace =
                    SyntherisML.GRUSequenceBackwardWorkspace(
                        T, D, H, L
                    )

                    buffers =
                    SyntherisML._gru_sequence_backward_buffers(
                        workspace
                    )

                    pointers = map(pointer, buffers)

                    @test length(buffers) == 17

                    @test SyntherisML.workspace_buffer_bytes(
                        workspace
                    ) == (
                    4 * H * L +
                    D * L +
                    3 * H +
                    3 * H * (D + H + 1)
                    ) * sizeof(T)

                    for i in eachindex(buffers)
                        for j in (i+1):length(buffers)
                            @test !Base.mightalias(
                                buffers[i], buffers[j]
                            )
                        end
                    end

                    for mode in (:dense, :last_only, :zero)

                        inputs = randn(rng, T, D, L)
                        initial_hidden = tanh.(randn(rng, T, H))

                        hidden_gradients = randn(rng, T, H, L)

                        if mode === :last_only
                            hidden_gradients[:, 1:(L-1)] .= zero(T)
                        elseif mode === :zero
                            fill!(hidden_gradients, zero(T))
                        end

                        forward =
                        SyntherisML.gru_sequence_forward(
                            inputs, initial_hidden, parameters
                        )

                        args = (
                        inputs,
                        forward,
                        hidden_gradients,
                        parameters
                        )

                        original_args = deepcopy(args)

                        reference =
                        SyntherisML.gru_sequence_backward(
                            args...
                        )

                        for buffer in buffers
                            fill!(buffer, T(NaN))
                        end

                        @test SyntherisML.gru_sequence_backward!(
                            workspace, args...
                        ) === nothing

                        expected = (
                        reference.input_grads,
                        reference.initial_hidden_grads,
                        values(reference.parameter_grads)...
                        )

                        actual = (
                        workspace.input_grads,
                        workspace.initial_hidden_grads,
                        values(workspace.parameter_grads)...
                        )

                        for (a, b) in zip(actual, expected)

                            @test size(a) == size(b)

                            @test all(
                                isapprox.(
                                    a, b;
                                    atol=tolerance,
                                    rtol=tolerance
                                )
                            )

                            if mode === :zero
                                @test all(iszero, a)
                            end

                        end

                        @test all(
                            buffer -> all(isfinite, buffer),
                            buffers
                        )

                        @test map(pointer, buffers) == pointers

                        @test args == original_args

                    end
                end
            end
        end
    end


    # =============================================
    # VALIDATION BEFORE MUTATION
    # =============================================

    @testset "Validation" begin

        T = Float32
        D, H, L = 3, 5, 4

        rng = MersenneTwister(434)

        parameters = gru_bptt_test_parameters(
            rng, T, D, H
        )

        inputs = randn(rng, T, D, L)
        initial_hidden = zeros(T, H)

        forward = SyntherisML.gru_sequence_forward(
            inputs, initial_hidden, parameters
        )

        workspace =
        SyntherisML.GRUSequenceBackwardWorkspace(
            T, D, H, L
        )

        buffers =
        SyntherisML._gru_sequence_backward_buffers(
            workspace
        )

        for buffer in buffers
            fill!(buffer, T(42))
        end

        @test_throws DimensionMismatch SyntherisML.gru_sequence_backward!(
            workspace,
            inputs,
            forward,
            zeros(T, H, L-1),
            parameters
        )

        @test_throws ArgumentError SyntherisML.gru_sequence_backward!(
            workspace,
            inputs,
            forward,
            fill(T(NaN), H, L),
            parameters
        )

        @test_throws ArgumentError SyntherisML.gru_sequence_backward!(
            workspace,
            inputs,
            forward,
            workspace.reset_delta_history,
            parameters
        )

        for buffer in buffers
            @test all(==(T(42)), buffer)
        end

        @test_throws ArgumentError SyntherisML.GRUSequenceBackwardWorkspace(
            T, D, H, 0
        )

        @test_throws ArgumentError SyntherisML.GRUSequenceBackwardWorkspace(
            Float16, D, H, L
        )

    end

end
