@testset "Analytical training step parity" begin
    embeddings = Float32.([
        1 2
        3 4
        5 6
    ])

    weights = Float32.([
        1 0
        0 1
        1 1
    ])

    bias = Float32[0.5, -1.0, 2.0]

    original_e = copy(embeddings)
    original_w = copy(weights)
    original_b = copy(bias)

    token_id = 0
    target_id = 2
    learning_rate = 0.01f0

    # Original Zygote implementation
    automatic = SyntherisML.train_step(
        embeddings, weights, bias,
        token_id, target_id, learning_rate
    )

    # New analytical implementation
    analytical = SyntherisML.analytical_train_step(
        embeddings, weights, bias,
        token_id, target_id, learning_rate
    )

    # Compare updated embeddings, weights, biases, and loss.
    @test length(analytical) == 4

    for i in 1:4
        @test isapprox(
            analytical[i],
            automatic[i];
                atol=1e-5
        )
    end

    # Original arrays remain unchanged.
    @test embeddings == original_e
    @test weights == original_w
    @test bias == original_b

    # Verify actual learning.
    initial_loss = analytical[4]

    updated_logits = SyntherisML.forward_logits(
        analytical[1],
        analytical[2],
        analytical[3],
        token_id
    )

    updated_loss = SyntherisML.cross_entropy_loss(
        updated_logits, target_id
    )

    @test updated_loss < initial_loss
end

@testset "Analytical multi-epoch training parity" begin
    embeddings = Float32.([
        1 0
        0 1
        1 1
    ])

    weights = Float32.([
        0.1  0.0
        0.0  0.1
        0.1 -0.1
    ])

    bias = zeros(Float32, 3)

    original_e = copy(embeddings)
    original_w = copy(weights)
    original_b = copy(bias)

    inputs = [0, 1, 2, 0]
    targets = [1, 2, 0, 2]

    automatic = SyntherisML.train_epochs(
        embeddings, weights, bias,
        inputs, targets, 2, 0.01f0
    )

    analytical = SyntherisML.analytical_train_epochs(
        embeddings, weights, bias,
        inputs, targets, 2, 0.01f0
    )

    # Compare final embeddings, weights, biases,
    # and per-epoch loss histories.
    for i in 1:4
        @test isapprox(
            analytical[i], automatic[i];
                atol=1e-5, rtol=1e-5
        )
    end

    @test length(analytical[4]) == 2
    @test all(isfinite, analytical[4])

    # Original parameters remain unchanged.
    @test embeddings == original_e
    @test weights == original_w
    @test bias == original_b

    # Invalid inputs are rejected.
    @test_throws ArgumentError SyntherisML.analytical_train_epochs(
        embeddings, weights, bias,
        inputs, targets, 0, 0.01f0
    )

    @test_throws ArgumentError SyntherisML.analytical_train_epochs(
        embeddings, weights, bias,
        [0], [1, 2], 2, 0.01f0
    )
end

