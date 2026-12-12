
using Test
using Random
using LinearAlgebra
using SyntherisML

function gru_backward_test_parameters(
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


function gru_backward_test_arguments(
input,
previous_hidden,
hidden_gradient,
parameters
)

    forward = SyntherisML.gru_cell_forward(
        input,
        previous_hidden,
        parameters
    )

    return (
    input,
    previous_hidden,
    forward.reset_gate,
    forward.update_gate,
    forward.candidate_hidden,
    hidden_gradient,
    parameters
    )
end


function gru_backward_test_objective(
input,
previous_hidden,
hidden_gradient,
parameters
)

    result = SyntherisML.gru_cell_forward(
        input,
        previous_hidden,
        parameters
    )

    return dot(hidden_gradient, result.hidden)
end


function gru_backward_finite_difference!(
objective,
buffer,
index;
step=1e-6
)

    original = buffer[index]

    try

        buffer[index] = original + step
        positive = objective()

        buffer[index] = original - step
        negative = objective()

        return (positive - negative) / (2 * step)

    finally

        buffer[index] = original

    end
end


@testset "GRU analytical cell differentiation" begin

    # =============================================
    # INDEPENDENT FINITE-DIFFERENCE CERTIFICATION
    # =============================================

    @testset "Finite differences" begin

        T = Float64
        D, H = 3, 5

        rng = MersenneTwister(411)

        parameters = gru_backward_test_parameters(
            rng, T, D, H
        )

        input = randn(rng, T, D)
        previous_hidden = tanh.(randn(rng, T, H))
        hidden_gradient = randn(rng, T, H)

        args = gru_backward_test_arguments(
            input,
            previous_hidden,
            hidden_gradient,
            parameters
        )

        analytical = SyntherisML.gru_cell_backward(args...)

        objective = () -> gru_backward_test_objective(
            input,
            previous_hidden,
            hidden_gradient,
            parameters
        )

        sources = (
        input,
        previous_hidden,
        values(parameters)...
        )

        gradients = (
        analytical.input_grads,
        analytical.previous_hidden_grads,
        values(analytical.parameter_grads)...
        )

        @test keys(analytical.parameter_grads) ==
        keys(parameters)

        maximum_error = 0.0
        derivative_count = 0

        for (source, gradient) in zip(sources, gradients)

            @test size(source) == size(gradient)

            for i in eachindex(source, gradient)

                numerical = gru_backward_finite_difference!(
                    objective,
                    source,
                    i
                )

                error = abs(numerical - gradient[i])

                maximum_error = max(maximum_error, error)

                derivative_count += 1

                @test isapprox(
                    numerical,
                    gradient[i];
                        rtol=2e-6,
                        atol=2e-8
                )

            end

        end

        @test derivative_count == 143

        println("GRU derivatives checked: ", derivative_count)
        println("Maximum finite-difference error: ", maximum_error)

    end


    # =============================================
    # KNOWN ANALYTICAL SCALAR CASE
    # =============================================

    @testset "Known scalar gradient" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(412)

            parameters = gru_backward_test_parameters(
                rng, T, 1, 1
            )

            for buffer in values(parameters)
                fill!(buffer, zero(T))
            end

            input = T.([0.25])
            previous_hidden = T.([0.5])
            hidden_gradient = T.([2.0])

            args = gru_backward_test_arguments(
                input,
                previous_hidden,
                hidden_gradient,
                parameters
            )

            gradients = SyntherisML.gru_cell_backward(args...)

            # r = z = 0.5
            # c = 0
            # q = 0.25
            #
            # δc = 1
            # δz = 0.25
            # δr = 0

            @test gradients.input_grads == T.([0])

            @test gradients.previous_hidden_grads == T.([1])

            p = gradients.parameter_grads

            @test all(iszero, p.reset_input_weights)
            @test all(iszero, p.reset_recurrent_weights)
            @test all(iszero, p.reset_bias)

            @test p.update_input_weights[1, 1] == T(0.0625)
            @test p.update_recurrent_weights[1, 1] == T(0.125)
            @test p.update_bias == T.([0.25])

            @test p.candidate_input_weights[1, 1] == T(0.25)
            @test p.candidate_recurrent_weights[1, 1] == T(0.25)
            @test p.candidate_bias == T.([1])

        end

    end


    # =============================================
    # PREALLOCATED BACKWARD PASS
    # =============================================

    @testset "Preallocated equivalence and reuse" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(413)

            tolerance = T === Float32 ? 2e-5 : 1e-12

            for (D, H) in (
            (1, 1),
            (3, 5),
            (5, 3),
            (8, 16),
            (32, 128)
            )

                @testset "$T D=$D H=$H" begin

                    parameters = gru_backward_test_parameters(
                        rng, T, D, H
                    )

                    workspace =
                    SyntherisML.GRUCellBackwardWorkspace(
                        T, D, H
                    )

                    buffers = SyntherisML._gru_backward_buffers(
                        workspace
                    )

                    pointers = map(pointer, buffers)

                    @test workspace.input_dim == D
                    @test workspace.hidden_dim == H

                    @test length(buffers) == 16

                    @test SyntherisML.workspace_buffer_bytes(
                        workspace
                    ) == (
                    D + 6 * H + 3 * H * (D + H + 1)
                    ) * sizeof(T)

                    for i in eachindex(buffers)
                        for j in (i + 1):length(buffers)

                            @test !Base.mightalias(
                                buffers[i],
                                buffers[j]
                            )

                        end
                    end

                    for repetition in 1:3

                        input = randn(rng, T, D)
                        previous_hidden = tanh.(randn(rng, T, H))
                        hidden_gradient = randn(rng, T, H)

                        args = gru_backward_test_arguments(
                            input,
                            previous_hidden,
                            hidden_gradient,
                            parameters
                        )

                        original_args = deepcopy(args)

                        reference =
                        SyntherisML.gru_cell_backward(args...)

                        for buffer in buffers
                            fill!(buffer, T(NaN))
                        end

                        result = SyntherisML.gru_cell_backward!(
                            workspace,
                            args...
                        )

                        @test result === nothing

                        actual = (
                        workspace.input_grads,
                        workspace.previous_hidden_grads,
                        values(workspace.parameter_grads)...
                        )

                        expected = (
                        reference.input_grads,
                        reference.previous_hidden_grads,
                        values(reference.parameter_grads)...
                        )

                        for (a, b) in zip(actual, expected)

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

                        @test all(
                            buffer -> all(isfinite, buffer),
                            buffers
                        )

                        @test map(pointer, buffers) == pointers

                        @test args == original_args

                    end

                    # Zero incoming gradient must produce
                    # zero input, hidden and parameter gradients.

                    input = randn(rng, T, D)
                    previous_hidden = tanh.(randn(rng, T, H))

                    args = gru_backward_test_arguments(
                        input,
                        previous_hidden,
                        zeros(T, H),
                        parameters
                    )

                    SyntherisML.gru_cell_backward!(
                        workspace,
                        args...
                    )

                    @test all(iszero, workspace.input_grads)

                    @test all(iszero, workspace.previous_hidden_grads)

                    for gradient in values(workspace.parameter_grads)
                        @test all(iszero, gradient)
                    end

                end

            end

        end

    end


    # =============================================
    # VALIDATION BEFORE MUTATION
    # =============================================

    @testset "Backward validation" begin

        for T in (Float32, Float64)

            D, H = 3, 5

            rng = MersenneTwister(414)

            parameters = gru_backward_test_parameters(
                rng, T, D, H
            )

            workspace = SyntherisML.GRUCellBackwardWorkspace(
                T, D, H
            )

            args = gru_backward_test_arguments(
                zeros(T, D),
                zeros(T, H),
                ones(T, H),
                parameters
            )

            buffers = SyntherisML._gru_backward_buffers(workspace)

            for buffer in buffers
                fill!(buffer, T(42))
            end

            @test_throws DimensionMismatch SyntherisML.gru_cell_backward!(
                workspace,
                args[1:5]...,
                zeros(T, H + 1),
                parameters
            )

            @test_throws ArgumentError SyntherisML.gru_cell_backward!(
                workspace,
                args[1:5]...,
                fill(T(NaN), H),
                parameters
            )

            @test_throws ArgumentError SyntherisML.gru_cell_backward!(
                workspace,
                args[1:2]...,
                fill(T(2), H),
                args[4:7]...
            )

            # Incoming gradient must not alias its destination.

            @test_throws ArgumentError SyntherisML.gru_cell_backward!(
                workspace,
                args[1:5]...,
                workspace.previous_hidden_grads,
                parameters
            )

            for buffer in buffers
                @test all(==(T(42)), buffer)
            end

            @test_throws ArgumentError SyntherisML.GRUCellBackwardWorkspace(
                T, 0, H
            )

            @test_throws ArgumentError SyntherisML.GRUCellBackwardWorkspace(
                T, D, 0
            )

        end

        @test_throws ArgumentError SyntherisML.GRUCellBackwardWorkspace(
            Float16, 3, 5
        )

    end

end
