
using Test
using Random
using SyntherisML

function gru_test_zero_parameters(
::Type{T},
D::Int,
H::Int
) where {T<:AbstractFloat}

    return (;
    reset_input_weights = zeros(T, H, D),
    reset_recurrent_weights = zeros(T, H, H),
    reset_bias = zeros(T, H),

    update_input_weights = zeros(T, H, D),
    update_recurrent_weights = zeros(T, H, H),
    update_bias = zeros(T, H),

    candidate_input_weights = zeros(T, H, D),
    candidate_recurrent_weights = zeros(T, H, H),
    candidate_bias = zeros(T, H)
    )
end

@testset "Gated recurrent unit reference cell" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            tolerance = T === Float32 ? 2e-6 : 1e-12

            @testset "Stable sigmoid" begin

                sigmoid = SyntherisML._gru_sigmoid

                @test sigmoid(zero(T)) == T(0.5)

                @test sigmoid(T(1000)) == one(T)

                @test sigmoid(T(-1000)) == zero(T)

                @test sigmoid(T(1)) isa T

                for x in T.([-10, -3, -1, 0, 1, 3, 10])

                    actual = sigmoid(x)

                    expected = 1.0 /
                    (1.0 + exp(-Float64(x)))

                    @test isapprox(
                        actual,
                        expected;
                            atol=tolerance,
                            rtol=tolerance
                    )

                    @test zero(T) <= actual <= one(T)

                    @test isapprox(
                        sigmoid(x) + sigmoid(-x),
                        one(T);
                            atol=tolerance,
                            rtol=tolerance
                    )

                end

            end

            @testset "Zero parameters" begin

                D, H = 3, 5

                parameters = gru_test_zero_parameters(
                    T, D, H
                )

                input = T.([0.1, 0.2, -0.3])

                previous_hidden = T.([
                    0.8, -0.6, 0.2, 0.0, -0.4
                ])

                result = SyntherisML.gru_cell_forward(
                    input,
                    previous_hidden,
                    parameters
                )

                @test result.reset_gate == fill(T(0.5), H)

                @test result.update_gate == fill(T(0.5), H)

                @test all(iszero, result.candidate_hidden)

                @test result.hidden ==
                T(0.5) .* previous_hidden

                @test all(
                    buffer -> eltype(buffer) === T,
                    values(result)
                )

            end

            @testset "Known scalar result" begin

                parameters = gru_test_zero_parameters(
                    T, 1, 1
                )

                input = T.([0.5])
                previous_hidden = T.([0.8])

                parameters.reset_bias[1] = -log(T(3))

                parameters.update_bias[1] = log(T(3))

                parameters.candidate_bias[1] = atanh(T(0.4))

                result = SyntherisML.gru_cell_forward(
                    input,
                    previous_hidden,
                    parameters
                )

                @test result.reset_gate ≈ T.([0.25])

                @test result.update_gate ≈ T.([0.75])

                @test result.candidate_hidden ≈ T.([0.4])

                @test result.hidden ≈ T.([0.7])

            end

            @testset "Reset gate matrix ordering" begin

                parameters = gru_test_zero_parameters(
                    T, 1, 2
                )

                input = T.([0.0])
                previous_hidden = T.([0.4, -0.2])

                parameters.reset_bias .= T.([
                    -log(3.0),
                    log(3.0)
                ])

                parameters.candidate_recurrent_weights .= T.([
                    0 2
                    3 0
                ])

                result = SyntherisML.gru_cell_forward(
                    input,
                    previous_hidden,
                    parameters
                )

                expected_candidate = tanh.(T.([-0.3, 0.3]))

                expected_hidden =
                T(0.5) .* previous_hidden .+
                T(0.5) .* expected_candidate

                @test result.reset_gate ≈ T.([0.25, 0.75])

                @test isapprox(
                    result.candidate_hidden,
                    expected_candidate;
                        atol=tolerance,
                        rtol=tolerance
                )

                @test isapprox(
                    result.hidden,
                    expected_hidden;
                        atol=tolerance,
                        rtol=tolerance
                )

            end

            @testset "Extreme update gates" begin

                parameters = gru_test_zero_parameters(
                    T, 1, 2
                )

                input = T.([0.0])
                previous_hidden = T.([0.6, -0.4])

                parameters.update_bias .= T.([
                    1000, -1000
                ])

                fill!(
                    parameters.candidate_bias,
                    atanh(T(0.2))
                )

                result = SyntherisML.gru_cell_forward(
                    input,
                    previous_hidden,
                    parameters
                )

                @test result.update_gate ==
                T.([1, 0])

                @test result.hidden[1] ==
                previous_hidden[1]

                @test result.hidden[2] ≈ T(0.2)

                @test all(isfinite, result.hidden)

            end

            @testset "Randomized reference agreement" begin

                rng = MersenneTwister(350)

                for (D, H) in (
                (1, 1),
                (3, 5),
                (5, 3),
                (8, 16)
                )

                    parameters = gru_test_zero_parameters(
                        T, D, H
                    )

                    for buffer in values(parameters)

                        buffer .= T(0.2) .* randn(
                            rng, T, size(buffer)...
                        )

                    end

                    originals = deepcopy(parameters)

                    input = randn(rng, T, D)

                    previous_hidden = tanh.(
                        randn(rng, T, H)
                    )

                    original_input = copy(input)
                    original_hidden = copy(previous_hidden)

                    p = parameters

                    sigmoid_reference = a ->
                    one(T) ./ (one(T) .+ exp.(-a))

                    expected_reset = sigmoid_reference(
                        p.reset_input_weights * input +
                        p.reset_recurrent_weights * previous_hidden +
                        p.reset_bias
                    )

                    expected_update = sigmoid_reference(
                        p.update_input_weights * input +
                        p.update_recurrent_weights * previous_hidden +
                        p.update_bias
                    )

                    expected_candidate = tanh.(
                        p.candidate_input_weights * input +
                        p.candidate_recurrent_weights *
                        (expected_reset .* previous_hidden) +
                        p.candidate_bias
                    )

                    expected_hidden =
                    expected_update .* previous_hidden .+
                    (one(T) .- expected_update) .* expected_candidate

                    result = SyntherisML.gru_cell_forward(
                        input,
                        previous_hidden,
                        parameters
                    )

                    expected = (
                    expected_reset,
                    expected_update,
                    expected_candidate,
                    expected_hidden
                    )

                    @test keys(result) == (
                    :reset_gate,
                    :update_gate,
                    :candidate_hidden,
                    :hidden
                    )

                    for (actual, reference) in zip(
                        values(result),
                        expected
                    )

                        @test size(actual) == (H,)

                        @test eltype(actual) === T

                        @test isapprox(
                            actual,
                            reference;
                                atol=tolerance,
                                rtol=tolerance
                        )

                        @test all(isfinite, actual)

                    end

                    @test all(
                        x -> zero(T) <= x <= one(T),
                        result.reset_gate
                    )

                    @test all(
                        x -> zero(T) <= x <= one(T),
                        result.update_gate
                    )

                    @test all(
                        x -> abs(x) <= one(T) + tolerance,
                        result.hidden
                    )

                    @test parameters == originals
                    @test input == original_input
                    @test previous_hidden == original_hidden

                end

            end

            @testset "Invalid arguments" begin

                D, H = 3, 5

                p = gru_test_zero_parameters(T, D, H)

                input = zeros(T, D)
                previous_hidden = zeros(T, H)

                forward = SyntherisML.gru_cell_forward

                @test_throws ArgumentError forward(
                    T[], previous_hidden, p
                )

                @test_throws ArgumentError forward(
                    input, T[], p
                )

                invalid = merge(
                    p,
                    (; reset_input_weights = zeros(T, H, D + 1))
                )

                @test_throws DimensionMismatch forward(
                    input, previous_hidden, invalid
                )

                invalid = merge(
                    p,
                    (; update_recurrent_weights = zeros(T, H, H + 1))
                )

                @test_throws DimensionMismatch forward(
                    input, previous_hidden, invalid
                )

                invalid = merge(
                    p,
                    (; candidate_bias = zeros(T, H + 1))
                )

                @test_throws DimensionMismatch forward(
                    input, previous_hidden, invalid
                )

                invalid = merge(
                    p,
                    (; candidate_bias = zeros(Int, H))
                )

                @test_throws ArgumentError forward(
                    input, previous_hidden, invalid
                )

                @test_throws ArgumentError forward(
                    input,
                    previous_hidden,
                    (; reset_bias = zeros(T, H))
                )

                invalid_input = copy(input)
                invalid_input[1] = T(NaN)

                @test_throws ArgumentError forward(
                    invalid_input, previous_hidden, p
                )

                invalid_hidden = copy(previous_hidden)
                invalid_hidden[1] = T(Inf)

                @test_throws ArgumentError forward(
                    input, invalid_hidden, p
                )

                invalid = deepcopy(p)
                invalid.reset_bias[1] = T(NaN)

                @test_throws ArgumentError forward(
                    input, previous_hidden, invalid
                )

            end

        end

    end

    @test_throws ArgumentError SyntherisML.gru_cell_forward(
        zeros(Float16, 1),
        zeros(Float16, 1),
        gru_test_zero_parameters(Float16, 1, 1)
    )

end
