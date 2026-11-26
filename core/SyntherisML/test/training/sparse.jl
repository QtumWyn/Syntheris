@testset "Sparse analytical training parity" begin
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

    dense = SyntherisML.analytical_train_step(
        embeddings, weights, bias,
        token_id, target_id, learning_rate
    )

    sparse = SyntherisML.sparse_analytical_train_step(
        embeddings, weights, bias,
        token_id, target_id, learning_rate
    )

    # Compare all updated parameters and pre-update loss.
    for i in 1:4
        @test isapprox(sparse[i], dense[i]; atol=1e-6)
    end

    # Original parameters remain unchanged.
    @test embeddings == original_e
    @test weights == original_w
    @test bias == original_b

    # Input token 0 only updates embedding row 1.
    @test sparse[1][2:3, :] == embeddings[2:3, :]

    # Verify the learning step reduces this example's loss.
    updated_logits = SyntherisML.forward_logits(
        sparse[1], sparse[2], sparse[3], token_id
    )

    updated_loss = SyntherisML.cross_entropy_loss(
        updated_logits, target_id
    )

    @test updated_loss < sparse[4]
end


@testset "In-place analytical training parity" begin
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
    rate = 0.01f0

    # Preserve original parameters for comparison.
    original_e = copy(embeddings)
    original_w = copy(weights)
    original_b = copy(bias)

    expected = SyntherisML.sparse_analytical_train_step(
        embeddings, weights, bias, 0, 2, rate
    )

    loss = SyntherisML.sparse_analytical_train_step!(
        embeddings, weights, bias, 0, 2, rate
    )

    @test isapprox(loss, expected[4]; atol=1e-6)
    @test isapprox(embeddings, expected[1]; atol=1e-6)
    @test isapprox(weights, expected[2]; atol=1e-6)
    @test isapprox(bias, expected[3]; atol=1e-6)

    # Only the input token's embedding row changes.
    @test embeddings[2:3, :] == original_e[2:3, :]
    @test embeddings[1, :] != original_e[1, :]

    # Verify parameters really were mutated.
    @test weights != original_w
    @test bias != original_b
end

@testset "In-place multi-epoch training parity" begin
    embeddings = Float32.([1 0; 0 1; 1 1])
    weights = Float32.([0.1 0; 0 0.1; 0.1 -0.1])
    bias = zeros(Float32, 3)

    inputs = [0, 1, 2, 0]
    targets = [1, 2, 0, 2]

    expected = SyntherisML.analytical_train_epochs(
        embeddings, weights, bias,
        inputs, targets, 2, 0.01f0
    )

    e = copy(embeddings)
    w = copy(weights)
    b = copy(bias)

    history = SyntherisML.sparse_analytical_train_epochs!(
        e, w, b,
        inputs, targets, 2, 0.01f0
    )

    @test isapprox(e, expected[1]; atol=1e-5)
    @test isapprox(w, expected[2]; atol=1e-5)
    @test isapprox(b, expected[3]; atol=1e-5)
    @test isapprox(history, expected[4]; atol=1e-5)

    @test length(history) == 2
    @test all(isfinite, history)
end