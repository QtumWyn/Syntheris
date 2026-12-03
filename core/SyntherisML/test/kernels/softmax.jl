
using Test
using Random
using SyntherisML

@testset "Fused softmax cross-entropy · 27.1" begin

    f = SyntherisML.fused_softmax_cross_entropy!

    @testset "Uniform distribution" begin

        logits = zeros(Float64, 4, 2)
        targets = Int32.([0, 2])
        buffer = similar(logits)

        loss = f(buffer, logits, targets)

        expected = Float64.([
            -0.75   0.25
            0.25   0.25
            0.25  -0.75
            0.25   0.25
        ])

        @test loss isa Float64
        @test loss ≈ log(4)
        @test buffer ≈ expected
        @test vec(sum(buffer; dims=1)) ≈ zeros(2)
    end

    @testset "Reference implementation parity" begin

        for T in (Float32, Float64)

            rng = MersenneTwister(42)

            for (V, B) in (
            (3, 1),
            (65, 32),
            (65, 256),
            (128, 7)
            )
                logits = randn(rng, T, V, B)

                targets = Int32.(rand(rng, 0:(V - 1), B))

                original = copy(logits)
                buffer = similar(logits)

                reference =
                SyntherisML.batch_softmax_loss_and_gradients(
                    logits,
                    targets
                )

                loss = f(buffer, logits, targets)

                tolerance = T === Float32 ? 1e-6 : 1e-12

                @test isapprox(
                    loss,
                    reference.loss;
                        atol=tolerance,
                        rtol=tolerance
                )

                @test isapprox(
                    buffer,
                    reference.logit_grads;
                        atol=tolerance,
                        rtol=tolerance
                )

                column_sums = vec(sum(buffer; dims=1))
                max_error = maximum(abs, column_sums)

                @test max_error <= tolerance * V
                @test logits == original
                @test eltype(buffer) === T
            end
        end
    end

    @testset "Numerical stability" begin

        logits = Float64.([
            1000  -1000
            0      0
            -1000   1000
        ])

        targets = Int32.([2, 0])
        buffer = similar(logits)

        loss = f(buffer, logits, targets)

        @test isfinite(loss)
        @test loss ≈ 2000.0
        @test all(isfinite, buffer)

        @test buffer ≈ Float64.([
            1  -1
            0   0
            -1   1
        ])
    end

    @testset "Shift invariance" begin

        logits = Float64.([
            1.0  -2.0
            0.5   3.0
            -1.0   1.0
        ])

        targets = Int32.([1, 2])

        shifted = logits .+ reshape(
            Float64.([1000, -1000]), 1, 2
        )

        a = similar(logits)
        b = similar(logits)

        loss_a = f(a, logits, targets)
        loss_b = f(b, shifted, targets)

        @test loss_a ≈ loss_b
        @test a ≈ b
    end

    @testset "Single-token vocabulary" begin

        logits = Float64.([
            1.0  5.0  -7.0
        ])

        buffer = similar(logits)
        targets = Int32.([0, 0, 0])

        @test f(buffer, logits, targets) == 0.0
        @test all(iszero, buffer)
    end

    @testset "Reusable destination" begin

        rng = MersenneTwister(42)

        logits = randn(rng, Float32, 65, 32)
        targets = Int32.(rand(rng, 0:64, 32))

        buffer = fill(Float32(NaN), 65, 32)

        first_loss = f(buffer, logits, targets)
        first_grads = copy(buffer)

        fill!(buffer, 999.0f0)

        second_loss = f(buffer, logits, targets)

        @test first_loss == second_loss
        @test buffer == first_grads
        @test all(isfinite, buffer)
    end

    @testset "Validation" begin

        logits = zeros(Float64, 3, 2)
        buffer = similar(logits)
        targets = Int32.([0, 1])

        @test_throws ArgumentError f(
            zeros(0, 2),
            zeros(0, 2),
            targets
        )

        @test_throws ArgumentError f(
            zeros(3, 0),
            zeros(3, 0),
            Int32.([])
        )

        @test_throws DimensionMismatch f(
            zeros(3, 3),
            logits,
            targets
        )

        @test_throws DimensionMismatch f(
            buffer,
            logits,
            Int32.([0])
        )

        @test_throws ArgumentError f(
            buffer,
            logits,
            Int32.([-1, 0])
        )

        @test_throws ArgumentError f(
            buffer,
            logits,
            Int32.([0, 3])
        )

        @test_throws ArgumentError f(
            logits,
            logits,
            targets
        )

        invalid = copy(logits)
        invalid[1, 1] = NaN

        @test_throws ArgumentError f(
            buffer,
            invalid,
            targets
        )

        invalid[1, 1] = Inf

        @test_throws ArgumentError f(
            buffer,
            invalid,
            targets
        )
    end


    @testset "Large-vocabulary SIMD accuracy" begin
        for T in (Float32, Float64)
            rng = MersenneTwister(2026)
            tolerance = T === Float32 ? 1e-6 : 1e-12
            for V in (65, 257, 4096, 32768, 65536)
                B = 8
                for scale in (1, 10, 100)
                    logits = T(scale) .* randn(rng, T, V, B)
                    targets = Int32.(rand(rng, 0:(V - 1), B))
                    original = copy(logits)
                    buffer = similar(logits)
                    reference = SyntherisML.batch_softmax_loss_and_gradients(
                        Float64.(logits),
                        targets
                    )
                    loss = f(buffer, logits, targets)
                    max_gradient_error = maximum(
                        abs,
                        Float64.(buffer) .- reference.logit_grads
                    )
                    column_sums = vec(
                        sum(Float64.(buffer); dims=1)
                    )
                    max_sum_error = maximum(abs, column_sums)

                    if max_gradient_error > tolerance || max_sum_error > tolerance

                        println("\n=== NUMERICAL REGRESSION ===")
                        println("Precision: ", T)
                        println("Vocabulary: ", V)
                        println("Batch size: ", B)
                        println("Logit scale: ", scale)
                        println("Gradient error: ", max_gradient_error)
                        println("Conservation error: ", max_sum_error)
                        println("Loss error: ", abs(loss - reference.loss))
                        println("Tolerance: ", tolerance)

                    end
                    @test isfinite(loss)
                    @test loss >= 0.0
                    @test all(isfinite, buffer)
                    @test isapprox(
                        loss,
                        reference.loss;
                            atol=tolerance,
                            rtol=tolerance
                    )
                    @test max_gradient_error <= tolerance
                    @test max_sum_error <= tolerance
                    @test logits == original

                end
            end
        end
    end


    @testset "Vectorized finite-value validation" begin
        validate = SyntherisML.kernel_all_finite
        for T in (Float32, Float64)
            @test validate(zeros(T, 0))
            @test validate(zeros(T, 65, 256))
            @test validate(ones(T, 65, 256))
            @test validate(T.([
                0.0,
                -0.0,
                1.0,
                -1.0
            ]))
            @test validate(T.([
                floatmax(T),
                -floatmax(T),
                floatmin(T),
                -floatmin(T),
                nextfloat(zero(T))
            ]))
            for invalid in (T(NaN), T(Inf), T(-Inf))
                for position in (1, 33, 65, 16640)
                    values = ones(T, 65, 256)
                    values[position] = invalid
                    @test !validate(values)
                end
            end

            for n in (1, 7, 8, 9, 15, 16, 17, 31, 32, 33)
                values = ones(T, n)
                @test validate(values)
                values[end] = T(NaN)
                @test !validate(values)
            end
            values = ones(T, 16, 16)
            submatrix = @view values[1:2:16, :]
            @test validate(submatrix)
            values[3, 4] = T(Inf)
            @test !validate(submatrix)

        end
    end

    @testset "Validation before buffer mutation" begin
        logits = zeros(Float32, 65, 32)
        targets = zeros(Int32, 32)
        buffer = fill(42.0f0, 65, 32)
        logits[end] = Float32(NaN)

        @test_throws ArgumentError f(
            buffer,
            logits,
            targets
        )
        @test all(==(42.0f0), buffer)
    end
end
