@testset "SGD bias update" begin
    bias = zeros(Float32, 3)

    gradients = Float32.([
        1/3,
        -2/3,
        1/3
    ])

    updated = SyntherisML.sgd_bias_step(
        bias,
        gradients,
        0.1f0
    )

    @test isapprox(
        updated,
        Float32.([
            -0.03333333,
            0.06666667,
            -0.03333333
        ]);
            atol=1e-6
    )

    @test bias == zeros(Float32, 3)
    @test eltype(updated) == Float32
end

@testset "First neural learning step" begin
    embeddings = zeros(Float32, 3, 2)
    weights = zeros(Float32, 3, 2)
    bias = zeros(Float32, 3)

    token_id = 0
    target_id = 1

    initial_logits = SyntherisML.forward_logits(
        embeddings, weights, bias, token_id
    )

    initial_loss = SyntherisML.cross_entropy_loss(
        initial_logits, target_id
    )

    gradients = SyntherisML.bias_gradients(
        embeddings, weights, bias, token_id, target_id
    )

    updated_bias = SyntherisML.sgd_bias_step(
        bias, gradients, 0.1f0
    )

    updated_logits = SyntherisML.forward_logits(
        embeddings, weights, updated_bias, token_id
    )

    updated_loss = SyntherisML.cross_entropy_loss(
        updated_logits, target_id
    )

    @test updated_loss < initial_loss
    @test updated_bias != bias
end

@testset "Full-network SGD" begin
    embeddings = Float32.([
        1 2
        3 4
    ])

    weights = Float32.([
        5 6
        7 8
    ])

    bias = Float32[0, 1]

    embedding_grads = fill(0.5f0, 2, 2)
    weight_grads = ones(Float32, 2, 2)
    bias_grads = Float32[-1, 2]

    new_e, new_w, new_b = SyntherisML.sgd_model_step(
        embeddings,
        weights,
        bias,
        embedding_grads,
        weight_grads,
        bias_grads,
        0.1f0
    )

    @test isapprox(new_e, Float32.([
        0.95 1.95
        2.95 3.95
    ]))

    @test isapprox(new_w, Float32.([
        4.9 5.9
        6.9 7.9
    ]))

    @test isapprox(new_b, Float32[0.1, 0.8])

    # Verify that original parameters were not modified.
    @test embeddings == Float32.([
        1 2
        3 4
    ])

    @test weights == Float32.([
        5 6
        7 8
    ])

    @test bias == Float32[0, 1]
end

@testset "Complete neural training step" begin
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

    bias = zeros(Float32, 3)

    original_embeddings = copy(embeddings)
    original_weights = copy(weights)
    original_bias = copy(bias)

    token_id = 1
    target_id = 1
    learning_rate = 0.01f0

    initial_logits = SyntherisML.forward_logits(
        embeddings, weights, bias, token_id
    )

    initial_loss = SyntherisML.cross_entropy_loss(
        initial_logits, target_id
    )

    new_e, new_w, new_b, loss = SyntherisML.train_step(
        embeddings,
        weights,
        bias,
        token_id,
        target_id,
        learning_rate
    )

    # Verify returned loss.
    @test isapprox(loss, initial_loss; atol=1e-6)

    # All three parameter collections should change.
    @test new_e != embeddings
    @test new_w != weights
    @test new_b != bias

    # Original parameters must remain unchanged.
    @test embeddings == original_embeddings
    @test weights == original_weights
    @test bias == original_bias

    # Updated parameters preserve their shapes.
    @test size(new_e) == size(embeddings)
    @test size(new_w) == size(weights)
    @test size(new_b) == size(bias)

    # Evaluate the updated neural network.
    new_logits = SyntherisML.forward_logits(
        new_e, new_w, new_b, token_id
    )

    new_loss = SyntherisML.cross_entropy_loss(
        new_logits, target_id
    )

    # The model should have learned from this example.
    @test new_loss < initial_loss
end

@testset "Multi-epoch neural training" begin
    embeddings = Float32.([
        1 0
        0 1
    ])

    weights = Float32.([
        0.1 0
        -0.1 0
    ])

    bias = zeros(Float32, 2)

    original_e = copy(embeddings)
    original_w = copy(weights)
    original_b = copy(bias)

    input_tokens = [0, 0, 0]
    target_tokens = [1, 1, 1]

    new_e, new_w, new_b, history =
    SyntherisML.train_epochs(
        embeddings,
        weights,
        bias,
        input_tokens,
        target_tokens,
        3,
        0.05f0
    )

    # One average loss per epoch.
    @test length(history) == 3
    @test all(isfinite, history)

    # Consistent training examples should improve loss.
    @test history[end] < history[1]

    # All parameter collections should learn.
    @test new_e != embeddings
    @test new_w != weights
    @test new_b != bias

    # Original arrays should remain unchanged.
    @test embeddings == original_e
    @test weights == original_w
    @test bias == original_b

    # Invalid dataset checks.
    @test_throws ArgumentError SyntherisML.train_epochs(
        embeddings, weights, bias,
        Int[], Int[], 3, 0.05f0
    )

    @test_throws ArgumentError SyntherisML.train_epochs(
        embeddings, weights, bias,
        [0], [1, 1], 3, 0.05f0
    )

    @test_throws ArgumentError SyntherisML.train_epochs(
        embeddings, weights, bias,
        input_tokens, target_tokens, 0, 0.05f0
    )
end

