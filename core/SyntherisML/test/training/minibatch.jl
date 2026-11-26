
@testset "Minibatch analytical gradients" begin
    embeddings = Float32.([
        0.1 0.2
        0.3 0.4
        0.5 0.6
    ])

    weights = Float32.([
        0.7 -0.2
        0.1  0.4
        -0.3  0.9
    ])

    bias = Float32[0.1, -0.2, 0.3]

    inputs = [0, 2, 0]
    targets = [1, 0, 2]

    original_e = copy(embeddings)
    original_w = copy(weights)
    original_b = copy(bias)

    batch = SyntherisML.batch_analytical_gradients(
        embeddings, weights, bias,
        inputs, targets
    )

    # Independent reference using verified dense gradients.
    expected_e = zeros(Float32, size(embeddings))
    expected_w = zeros(Float32, size(weights))
    expected_b = zeros(Float32, size(bias))

    for (input_id, target_id) in zip(inputs, targets)
        ge, gw, gb = SyntherisML.analytical_model_gradients(
            embeddings, weights, bias,
            input_id, target_id
        )

        expected_e .+= ge
        expected_w .+= gw
        expected_b .+= gb
    end

    expected_e ./= length(inputs)
    expected_w ./= length(inputs)
    expected_b ./= length(inputs)

    # Repeated input token 0 accumulates into row 1.
    @test Set(keys(batch.embedding_grads)) == Set([1, 3])

    @test isapprox(
        batch.embedding_grads[1],
        vec(expected_e[1, :]);
            atol=1e-6
    )

    @test isapprox(
        batch.embedding_grads[3],
        vec(expected_e[3, :]);
            atol=1e-6
    )

    # Input token 1 is absent from this batch.
    @test !haskey(batch.embedding_grads, 2)

    # Output layer gradients are averaged over the batch.
    @test isapprox(
        batch.weight_grads, expected_w;
            atol=1e-6
    )

    @test isapprox(
        batch.bias_grads, expected_b;
            atol=1e-6
    )

    # Computing gradients must not mutate parameters.
    @test embeddings == original_e
    @test weights == original_w
    @test bias == original_b

    # Empty batches must be rejected.
    @test_throws ArgumentError SyntherisML.batch_analytical_gradients(
        embeddings, weights, bias,
        Int[], Int[]
    )

    # Input and target lengths must match.
    @test_throws ArgumentError SyntherisML.batch_analytical_gradients(
        embeddings, weights, bias,
        [0, 1], [1]
    )
end


@testset "Single-example minibatch parity" begin
    embeddings = Float32.([1 2; 3 4; 5 6])
    weights = Float32.([1 0; 0 1; 1 1])
    bias = zeros(Float32, 3)

    single = SyntherisML.sparse_analytical_gradients(
        embeddings, weights, bias, 0, 2
    )

    batch = SyntherisML.batch_analytical_gradients(
        embeddings, weights, bias, [0], [2]
    )

    @test isapprox(
        batch.embedding_grads[single.row_index],
        single.embedding_grad;
            atol=1e-6
    )

    @test isapprox(
        batch.weight_grads,
        single.weight_grads;
            atol=1e-6
    )

    @test isapprox(
        batch.bias_grads,
        single.bias_grads;
            atol=1e-6
    )
end


@testset "In-place minibatch SGD" begin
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

    inputs = [0, 2, 0]
    targets = [1, 0, 2]
    rate = 0.01f0

    original_e = copy(embeddings)
    original_w = copy(weights)
    original_b = copy(bias)

    gradients = SyntherisML.batch_analytical_gradients(
        embeddings, weights, bias,
        inputs, targets
    )

    # Independent dense-gradient reference.
    dense_e = zeros(Float32, size(embeddings))
    dense_w = zeros(Float32, size(weights))
    dense_b = zeros(Float32, size(bias))

    for (input_id, target_id) in zip(inputs, targets)
        ge, gw, gb = SyntherisML.analytical_model_gradients(
            original_e, original_w, original_b,
            input_id, target_id
        )

        dense_e .+= ge
        dense_w .+= gw
        dense_b .+= gb
    end

    dense_e ./= length(inputs)
    dense_w ./= length(inputs)
    dense_b ./= length(inputs)

    expected_e = original_e .- rate .* dense_e
    expected_w = original_w .- rate .* dense_w
    expected_b = original_b .- rate .* dense_b

    result = SyntherisML.batch_sgd_model_step!(
        embeddings, weights, bias,
        gradients, rate
    )

    @test result === nothing

    @test isapprox(embeddings, expected_e; atol=1e-6)
    @test isapprox(weights, expected_w; atol=1e-6)
    @test isapprox(bias, expected_b; atol=1e-6)

    # Only embedding rows 1 and 3 should change.
    @test embeddings[2, :] == original_e[2, :]
    @test embeddings[1, :] != original_e[1, :]
    @test embeddings[3, :] != original_e[3, :]
end


@testset "Minibatch epoch training" begin
    embeddings = Float32.([1 0; 0 1; 1 1])
    weights = Float32.([0.1 0; 0 0.1; 0.1 -0.1])
    bias = zeros(Float32, 3)

    inputs = [0, 1, 2, 0, 1, 2, 0]
    targets = [1, 2, 0, 2, 0, 1, 1]

    # Batch size 1 must match the original
    # single-example in-place SGD trainer.
    e1, w1, b1 = copy(embeddings), copy(weights), copy(bias)
    e2, w2, b2 = copy(embeddings), copy(weights), copy(bias)

    reference = SyntherisML.sparse_analytical_train_epochs!(
        e1, w1, b1, inputs, targets, 3, 0.01f0
    )

    history = SyntherisML.batch_analytical_train_epochs!(
        e2, w2, b2,
        inputs, targets, 3, 1, 0.01f0
    )

    @test isapprox(e1, e2; atol=1e-6)
    @test isapprox(w1, w2; atol=1e-6)
    @test isapprox(b1, b2; atol=1e-6)
    @test isapprox(reference, history; atol=1e-6)

    # Batch size 3: the final batch contains one example.
    e3, w3, b3 = copy(embeddings), copy(weights), copy(bias)

    batched_history = SyntherisML.batch_analytical_train_epochs!(
        e3, w3, b3,
        inputs, targets, 3, 3, 0.01f0
    )

    @test length(batched_history) == 3
    @test all(isfinite, batched_history)

    # Invalid batch sizes.
    @test_throws ArgumentError SyntherisML.batch_analytical_train_epochs!(
        e3, w3, b3, inputs, targets, 3, 0, 0.01f0
    )
end