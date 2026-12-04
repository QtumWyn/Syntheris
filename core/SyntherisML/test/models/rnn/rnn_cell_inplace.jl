
using Test
using Random
using SyntherisML

@testset "Preallocated recurrent cell" begin

    for T in (Float32, Float64)

        @testset "$T" begin

            rng = MersenneTwister(281)

            tolerance = T === Float32 ? 2e-5 : 1e-12

            @testset "Reference equivalence" begin

                for (D, H) in (
                (1, 1),
                (3, 2),
                (32, 128),
                (128, 256)
                )

                    x = randn(rng, T, D)
                    previous = randn(rng, T, H)

                    Wx = T(0.05) .* randn(rng, T, H, D)
                    Wh = T(0.05) .* randn(rng, T, H, H)

                    bias = randn(rng, T, H)

                    arguments = (x, previous, Wx, Wh, bias)
                    originals = deepcopy(arguments)

                    expected = SyntherisML.rnn_cell_forward(
                        arguments...
                    )

                    destination = Vector{T}(undef, H)

                    original_pointer = pointer(destination)

                    # The old destination contents must never
                    # influence the new hidden state.
                    for initial in (T(NaN), T(100), T(-100))

                        fill!(destination, initial)

                        result = SyntherisML.rnn_cell_forward!(
                            destination, arguments...
                        )

                        @test result === nothing

                        @test isapprox(
                            destination,
                            expected;
                                rtol=tolerance,
                                atol=tolerance
                        )

                        @test all(isfinite, destination)

                        @test pointer(destination) ==
                        original_pointer

                        @test arguments == originals

                    end

                end

            end

            @testset "Destination views" begin

                D, H = 8, 16

                x = randn(rng, T, D)
                previous = randn(rng, T, H)

                Wx = randn(rng, T, H, D)
                Wh = randn(rng, T, H, H)

                bias = randn(rng, T, H)

                storage = fill(T(NaN), H, 3)

                destination = @view storage[:, 2]

                expected = SyntherisML.rnn_cell_forward(
                    x, previous, Wx, Wh, bias
                )

                SyntherisML.rnn_cell_forward!(
                    destination,
                    x,
                    previous,
                    Wx,
                    Wh,
                    bias
                )

                @test isapprox(
                    destination,
                    expected;
                        rtol=tolerance,
                        atol=tolerance
                )

                @test all(isnan, @view(storage[:, 1]))
                @test all(isnan, @view(storage[:, 3]))

            end

            @testset "Aliasing protection" begin

                x = randn(rng, T, 4)
                previous = randn(rng, T, 4)

                Wx = randn(rng, T, 4, 4)
                Wh = randn(rng, T, 4, 4)

                bias = randn(rng, T, 4)

                arguments = (x, previous, Wx, Wh, bias)
                originals = deepcopy(arguments)

                for destination in (
                x,
                previous,
                bias,
                view(Wx, :, 1),
                view(Wh, :, 1)
                )

                    @test_throws ArgumentError SyntherisML.rnn_cell_forward!(
                        destination, arguments...
                    )

                    @test arguments == originals

                end

            end

            @testset "Validation before mutation" begin

                x = ones(T, 3)
                previous = ones(T, 4)

                Wx = ones(T, 4, 3)
                Wh = ones(T, 4, 4)

                bias = zeros(T, 4)
                destination = fill(T(42), 4)

                original = copy(destination)

                @test_throws DimensionMismatch SyntherisML.rnn_cell_forward!(
                    destination,
                    x,
                    previous,
                    zeros(T, 4, 2),
                    Wh,
                    bias
                )

                @test destination == original

                @test_throws DimensionMismatch SyntherisML.rnn_cell_forward!(
                    zeros(T, 3),
                    x,
                    previous,
                    Wx,
                    Wh,
                    bias
                )

                arguments = (x, previous, Wx, Wh, bias)

                for i in eachindex(arguments)

                    corrupted = deepcopy(arguments)
                    corrupted[i][1] = T(NaN)

                    @test_throws ArgumentError SyntherisML.rnn_cell_forward!(
                        destination, corrupted...
                    )

                    @test destination == original

                end

            end

        end

    end

end
