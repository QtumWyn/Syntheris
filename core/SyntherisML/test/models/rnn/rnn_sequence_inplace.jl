
using Test
using Random
using SyntherisML

@testset "Preallocated recurrent sequence" begin

    for forward! in (
    SyntherisML.rnn_sequence_forward!,
    SyntherisML.rnn_sequence_forward_projected!
    )

        @testset "$(forward!)" begin

            for T in (Float32, Float64)

                rng = MersenneTwister(282)

                tolerance = T === Float32 ? 2e-5 : 1e-12

                @testset "$T" begin

                    @testset "Reference equivalence and reuse" begin

                        for L in (0, 1, 7, 128)

                            D, H = 3, 5

                            X = randn(rng, T, D, L)
                            h0 = randn(rng, T, H)

                            Wx = T(0.05) .* randn(rng, T, H, D)
                            Wh = T(0.05) .* randn(rng, T, H, H)

                            bias = randn(rng, T, H)

                            arguments = (X, h0, Wx, Wh, bias)
                            originals = deepcopy(arguments)

                            expected = SyntherisML.rnn_sequence_forward(
                                arguments...
                            )

                            destination = Matrix{T}(undef, H, L + 1)

                            original_pointer = pointer(destination)

                            for initial in (T(NaN), T(42))

                                fill!(destination, initial)

                                result = forward!(
                                    destination, arguments...
                                )

                                @test result === nothing

                                @test isapprox(
                                    destination,
                                    expected;
                                        rtol=tolerance,
                                        atol=tolerance
                                )

                                @test destination[:, 1] == h0
                                @test all(isfinite, destination)

                                @test pointer(destination) ==
                                original_pointer

                                @test arguments == originals

                            end

                        end

                    end

                    @testset "Preallocated history views" begin

                        D, H, L = 3, 5, 7

                        X = randn(rng, T, D, L)
                        h0 = randn(rng, T, H)

                        Wx = T(0.05) .* randn(rng, T, H, D)
                        Wh = T(0.05) .* randn(rng, T, H, H)

                        bias = zeros(T, H)

                        storage = fill(T(NaN), H + 2, L + 3)

                        destination = @view storage[1:H, 2:(L + 2)]

                        expected = SyntherisML.rnn_sequence_forward(
                            X, h0, Wx, Wh, bias
                        )

                        forward!(
                            destination, X, h0, Wx, Wh, bias
                        )

                        @test isapprox(
                            destination,
                            expected;
                                rtol=tolerance,
                                atol=tolerance
                        )

                        @test all(isnan, @view(storage[:, 1]))
                        @test all(isnan, @view(storage[:, end]))

                        @test all(
                            isnan,
                            @view(storage[(H + 1):end, :])
                        )

                    end

                    @testset "Aliasing protection" begin

                        D, H, L = 3, 3, 2

                        X = ones(T, D, L)
                        h0 = ones(T, H)

                        Wx = ones(T, H, D)
                        Wh = ones(T, H, H)

                        bias = zeros(T, H)

                        destination = fill(T(42), H, L + 1)

                        original = copy(destination)

                        aliased_arguments = (
                        (
                        view(destination, :, 1:L),
                        h0, Wx, Wh, bias
                        ),
                        (
                        X, view(destination, :, 1),
                        Wx, Wh, bias
                        ),
                        (
                        X, h0, destination, Wh, bias
                        ),
                        (
                        X, h0, Wx, destination, bias
                        ),
                        (
                        X, h0, Wx, Wh,
                        view(destination, :, 1)
                        )
                        )

                        for arguments in aliased_arguments

                            @test_throws ArgumentError forward!(
                                destination, arguments...
                            )

                            @test destination == original

                        end

                    end

                    @testset "Validation before mutation" begin

                        D, H, L = 3, 5, 7

                        X = ones(T, D, L)
                        h0 = ones(T, H)

                        Wx = ones(T, H, D)
                        Wh = ones(T, H, H)

                        bias = zeros(T, H)

                        destination = fill(T(42), H, L + 1)
                        original = copy(destination)

                        arguments = (X, h0, Wx, Wh, bias)

                        wrong_size = zeros(T, H, L)

                        @test_throws DimensionMismatch forward!(
                            wrong_size, arguments...
                        )

                        @test_throws DimensionMismatch forward!(
                            destination,
                            X, h0, zeros(T, H, D + 1),
                            Wh, bias
                        )

                        @test destination == original

                        storage = zeros(T, 2 * H, L + 1)

                        strided_destination = @view storage[1:2:(2 * H), :]

                        @test_throws ArgumentError forward!(
                            strided_destination, arguments...
                        )

                        @test all(iszero, storage)

                        for i in eachindex(arguments)

                            for invalid in (T(NaN), T(Inf), T(-Inf))

                                corrupted = deepcopy(arguments)
                                corrupted[i][end] = invalid

                                @test_throws ArgumentError forward!(
                                    destination, corrupted...
                                )

                                @test destination == original

                            end

                        end

                    end

                end

            end

        end

    end

end

# =============================================
# WHOLE-SEQUENCE PROJECTION PARITY
# =============================================

@testset "Whole-sequence projection parity" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            rng = MersenneTwister(282)

            D, H, L = 32, 128, 128

            X = randn(rng, T, D, L)
            h0 = randn(rng, T, H)

            Wx = T(0.05) .* randn(rng, T, H, D)
            Wh = T(0.05) .* randn(rng, T, H, H)

            bias = randn(rng, T, H)

            expected = Matrix{T}(undef, H, L + 1)
            candidate = Matrix{T}(undef, H, L + 1)

            arguments = (X, h0, Wx, Wh, bias)
            originals = deepcopy(arguments)

            SyntherisML.rnn_sequence_forward!(
                expected, arguments...
            )

            tolerance = T === Float32 ? 2e-5 : 1e-12

            for initial in (T(NaN), T(42))

                fill!(candidate, initial)

                result = SyntherisML.rnn_sequence_forward_projected!(
                    candidate, arguments...
                )

                @test result === nothing

                @test isapprox(
                    candidate,
                    expected;
                        rtol=tolerance,
                        atol=tolerance
                )

                @test all(isfinite, candidate)
                @test candidate[:, 1] == h0
                @test arguments == originals

            end

        end

    end

end
