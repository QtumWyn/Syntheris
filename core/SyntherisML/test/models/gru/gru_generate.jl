using Test
using Random
using LinearAlgebra
using SyntherisML

@testset "GRU autoregressive generation" begin

    @testset "Generation workspace" begin

        for T in (Float32, Float64)

            V, D, H = 256, 32, 128

            workspace =
            SyntherisML.GRUGenerationWorkspace(
                T, V, D, H
            )

            expected =
            (6 * H + V) * sizeof(T) +
            V * sizeof(Float64) +
            V * sizeof(Int)

            @test SyntherisML.workspace_buffer_bytes(
                workspace
            ) == expected

            @test length(workspace.previous_hidden) == H

            @test length(workspace.logits) == V

            @test length(workspace.probabilities) == V

            @test length(workspace.selected_rows) == V

            @test workspace.previous_hidden !==
            workspace.cell_workspace.hidden

        end

        @test_throws ArgumentError SyntherisML.GRUGenerationWorkspace(
            Float32, 0, 4, 8
        )

        @test_throws ArgumentError SyntherisML.GRUGenerationWorkspace(
            Float32, 256, 0, 8
        )

        @test_throws ArgumentError SyntherisML.GRUGenerationWorkspace(
            Float32, 256, 4, 0
        )

        @test_throws ArgumentError SyntherisML.GRUGenerationWorkspace(
            Float16, 256, 4, 8
        )

    end


    @testset "Known greedy generation" begin

        for T in (Float32, Float64)

            V, D, H = 256, 4, 8

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=MersenneTwister(495)
            )

            fill!(parameters.output_weights, zero(T))

            fill!(parameters.output_bias, zero(T))

            # Always favor ASCII A.

            parameters.output_bias[66] = T(10)

            workspace =
            SyntherisML.GRUGenerationWorkspace(
                T, V, D, H
            )

            destination = Vector{UInt8}(undef, 32)

            prompt = collect(codeunits("Syntheris"))

            hidden = zeros(T, H)

            original = deepcopy(parameters)

            original_prompt = copy(prompt)

            @test SyntherisML.gru_generate_bytes!(
                destination,
                workspace,
                parameters,
                prompt,
                hidden;
                    rng=MersenneTwister(496),
                    temperature=0.0
            ) === nothing

            @test all(==(UInt8(65)), destination)

            @test parameters == original

            @test prompt == original_prompt

            @test all(iszero, hidden)

            @test SyntherisML.rnn_display_bytes(
                destination
            ) == repeat("A", 32)

            # Top-k one must produce identical output.

            fill!(destination, UInt8(0))

            SyntherisML.gru_generate_bytes!(
                destination,
                workspace,
                parameters,
                prompt,
                hidden;
                rng=MersenneTwister(497),
                temperature=1.0,
                top_k=1
            )

            @test all(==(UInt8(65)), destination)

        end

    end


    @testset "Stateful versus full-context inference" begin

        for T in (Float32, Float64)

            V, D, H = 256, 8, 16

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=MersenneTwister(498)
            )

            prompt = collect(codeunits("The universe"))

            initial_hidden = T.(
                collect(range(-0.1, 0.1; length=H))
            )

            original_hidden = copy(initial_hidden)

            context = copy(prompt)

            expected = UInt8[]

            # Independent allocating reference.
            # Recompute the entire context every step.

            for i in 1:16

                result =
                SyntherisML.gru_language_forward(
                    parameters,
                    context,
                    initial_hidden
                )

                row = argmax(
                    @view result.logits[:, end]
                )

                token = UInt8(row - 1)

                push!(expected, token)

                push!(context, token)

            end

            actual = SyntherisML.gru_generate_bytes(
                parameters,
                prompt,
                initial_hidden,
                16;
                    rng=MersenneTwister(499),
                    temperature=0.0
            )

            @test actual == expected

            @test initial_hidden == original_hidden

        end

    end


    @testset "Stateful hidden-state parity" begin

        for T in (Float32, Float64)

            V, D, H = 256, 8, 16

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=MersenneTwister(500)
            )

            workspace =
            SyntherisML.GRUGenerationWorkspace(
                T, V, D, H
            )

            prompt = collect(codeunits("Neural evolution"))

            initial_hidden = zeros(T, H)

            copyto!(
                workspace.previous_hidden,
                initial_hidden
            )

            reference = SyntherisML.gru_language_forward(
                parameters,
                prompt,
                initial_hidden
            )

            tolerance =
            T === Float32 ? 3e-5 : 1e-12

            for i in eachindex(prompt)

                SyntherisML._gru_advance_byte!(
                    workspace,
                    parameters,
                    prompt[i]
                )

                expected_hidden = @view(
                reference.forward.hidden_state_history[:, i+1]
                )

                @test isapprox(
                    workspace.previous_hidden,
                    expected_hidden;
                        atol=tolerance,
                        rtol=tolerance
                )

            end

        end

    end


    @testset "Deterministic top-k ordering" begin

        logits = Float32.([
            1.0, 3.0, 2.0, 3.0, -1.0
        ])

        rows = Vector{Int}(undef, 5)

        SyntherisML._gru_select_top_rows!(
            rows,
            logits,
            3
        )

        @test rows[1:3] == [2, 4, 3]

        @test sort(rows) == collect(1:5)

        SyntherisML._gru_select_top_rows!(
            rows,
            logits,
            5
        )

        @test rows == [2, 4, 3, 1, 5]

        fill!(logits, 0.0f0)

        SyntherisML._gru_select_top_rows!(
            rows,
            logits,
            5
        )

        @test rows == collect(1:5)

        @test_throws ArgumentError SyntherisML._gru_select_top_rows!(
            rows,
            logits,
            0
        )

        @test_throws ArgumentError SyntherisML._gru_select_top_rows!(
            rows,
            logits,
            6
        )

    end


    @testset "Seeded sampling reproducibility" begin

        for T in (Float32, Float64)

            V, D, H = 256, 8, 16

            parameters =
            SyntherisML.initialize_gru_language_model(
                T, V, D, H;
                rng=MersenneTwister(501)
            )

            prompt = collect(codeunits("Syntheris"))

            hidden = zeros(T, H)

            for top_k in (1, 20, 256)

                a = SyntherisML.gru_generate_bytes(
                    parameters,
                    prompt,
                    hidden,
                    64;
                        rng=MersenneTwister(502),
                        temperature=0.8,
                        top_k=top_k
                )

                b = SyntherisML.gru_generate_bytes(
                    parameters,
                    prompt,
                    hidden,
                    64;
                        rng=MersenneTwister(502),
                        temperature=0.8,
                        top_k=top_k
                )

                @test a == b

            end

        end

    end


    @testset "Top-k sampling restriction" begin

        workspace =
        SyntherisML.GRUGenerationWorkspace(
            Float32, 5, 2, 3
        )

        workspace.logits .= Float32.([
            1, 5, 4, 2, 3
        ])

        rng = MersenneTwister(503)

        for i in 1:100

            row = SyntherisML._gru_sample_row!(
                rng,
                workspace,
                1.0,
                2
            )

            @test row in (2, 3)

        end

        # Top-k one must always select the best row.

        for i in 1:20

            row = SyntherisML._gru_sample_row!(
                rng,
                workspace,
                2.0,
                1
            )

            @test row == 2

        end

    end


    @testset "Extreme sampling temperatures" begin

        workspace =
        SyntherisML.GRUGenerationWorkspace(
            Float64, 5, 2, 3
        )

        workspace.logits .= Float64.([
            -1000, 1000, 500, -500, 0
        ])

        rng = MersenneTwister(504)

        for temperature in (0.0, 1e-12, 1e-6)

            for i in 1:20

                row = SyntherisML._gru_sample_row!(
                    rng,
                    workspace,
                    temperature,
                    3
                )

                @test row == 2

            end

        end

    end


    @testset "Empty continuation" begin

        parameters =
        SyntherisML.initialize_gru_language_model(
            Float32, 256, 4, 8;
            rng=MersenneTwister(505)
        )

        result = SyntherisML.gru_generate_bytes(
            parameters,
            UInt8.([65, 66]),
            zeros(Float32, 8),
            0;
                rng=MersenneTwister(506)
        )

        @test isempty(result)

    end


    @testset "Invalid generation arguments" begin

        T = Float32

        V, D, H = 256, 4, 8

        parameters =
        SyntherisML.initialize_gru_language_model(
            T, V, D, H;
            rng=MersenneTwister(507)
        )

        workspace =
        SyntherisML.GRUGenerationWorkspace(
            T, V, D, H
        )

        destination = fill(UInt8(42), 16)

        prompt = UInt8.([65, 66])

        hidden = zeros(T, H)

        for temperature in (-1.0, Inf, NaN)

            @test_throws ArgumentError SyntherisML.gru_generate_bytes!(
                destination,
                workspace,
                parameters,
                prompt,
                hidden;
                    rng=MersenneTwister(508),
                    temperature=temperature
            )

        end

        for k in (0, 257)

            @test_throws ArgumentError SyntherisML.gru_generate_bytes!(
                destination,
                workspace,
                parameters,
                prompt,
                hidden;
                    rng=MersenneTwister(508),
                    top_k=k
            )

        end

        @test_throws ArgumentError SyntherisML.gru_generate_bytes!(
            destination,
            workspace,
            parameters,
            UInt8[],
            hidden;
                rng=MersenneTwister(508)
        )

        @test_throws ArgumentError SyntherisML.gru_generate_bytes(
            parameters,
            prompt,
            hidden,
            -1;
                rng=MersenneTwister(508)
        )

        # Prompt and output cannot share storage.

        shared = fill(UInt8(65), 16)

        @test_throws ArgumentError SyntherisML.gru_generate_bytes!(
            shared,
            workspace,
            parameters,
            shared,
            hidden;
                rng=MersenneTwister(508)
        )

        @test all(==(UInt8(42)), destination)

    end

end