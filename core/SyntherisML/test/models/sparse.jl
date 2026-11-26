@testset "Sparse analytical gradients" begin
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

    token_id = 0
    target_id = 2

    sparse = SyntherisML.sparse_analytical_gradients(
        embeddings, weights, bias, token_id, target_id
    )

    dense = SyntherisML.analytical_model_gradients(
        embeddings, weights, bias, token_id, target_id
    )

    @test sparse.row_index == 1

    @test isapprox(
        sparse.embedding_grad,
        vec(dense[1][sparse.row_index, :]);
            atol=1e-6
    )

    @test isapprox(
        sparse.weight_grads, dense[2];
            atol=1e-6
    )

    @test isapprox(
        sparse.bias_grads, dense[3];
            atol=1e-6
    )

    @test length(sparse.embedding_grad) == 2
end

@testset "Sparse SGD updates" begin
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

    token_id = 0
    target_id = 2
    rate = 0.01f0

    sparse_grads = SyntherisML.sparse_analytical_gradients(
        embeddings, weights, bias, token_id, target_id
    )

    dense_grads = SyntherisML.analytical_model_gradients(
        embeddings, weights, bias, token_id, target_id
    )

    sparse_updated = SyntherisML.sparse_sgd_model_step(
        embeddings, weights, bias, sparse_grads, rate
    )

    dense_updated = SyntherisML.sgd_model_step(
        embeddings, weights, bias, dense_grads..., rate
    )

    # Both optimizers must produce equivalent parameters.
    for i in 1:3
        @test isapprox(
            sparse_updated[i],
            dense_updated[i];
                atol=1e-6
        )
    end

    # Original parameters remain unchanged.
    @test embeddings == Float32.([1 2; 3 4; 5 6])
    @test weights == Float32.([1 0; 0 1; 1 1])
    @test bias == zeros(Float32, 3)

    # Only the selected embedding row should change.
    @test sparse_updated[1][2:3, :] == embeddings[2:3, :]
    @test sparse_updated[1][1, :] != embeddings[1, :]
end


@testset "In-place sparse SGD parity" begin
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

    gradients = SyntherisML.sparse_analytical_gradients(
        embeddings, weights, bias, 0, 2
    )

    rate = 0.01f0

    # Expected results from our verified optimizer.
    expected_e, expected_w, expected_b =
    SyntherisML.sparse_sgd_model_step(
        embeddings, weights, bias, gradients, rate
    )

    # Update the original arrays directly.
    result = SyntherisML.sparse_sgd_model_step!(
        embeddings, weights, bias, gradients, rate
    )

    @test result === nothing

    # Both optimizers must produce equivalent values.
    @test isapprox(embeddings, expected_e; atol=1e-6)
    @test isapprox(weights, expected_w; atol=1e-6)
    @test isapprox(bias, expected_b; atol=1e-6)

    # Only the selected embedding row changes.
    @test embeddings[2:3, :] == original_embeddings[2:3, :]
    @test embeddings[1, :] != original_embeddings[1, :]
end

