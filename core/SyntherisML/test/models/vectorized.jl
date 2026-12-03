@testset "Vectorized forward logits" begin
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
    inputs = [0, 2, 0, 1]

    batch = SyntherisML.batch_forward_logits(
        embeddings, weights, bias, inputs
    )

    # Vocabulary × batch size.
    @test size(batch) == (3, 4)
    @test eltype(batch) == Float32

    # Compare with existing single-example forward pass.
    expected = hcat([
        SyntherisML.forward_logits(
            embeddings, weights, bias, id
        )
        for id in inputs
    ]...)

    @test isapprox(batch, expected; atol=1e-6)

    # The repeated input token must produce
    # identical output columns.
    @test batch[:, 1] == batch[:, 3]

    @test_throws ArgumentError SyntherisML.batch_forward_logits(
        embeddings, weights, bias, Int[]
    )
end

@testset "Vectorized logit gradients" begin
    logits = Float32.([
        2 1000 -1
        1 1001  0
        0 1002  1
    ])

    targets = [0, 2, 1]
    original = copy(logits)

    gradients = SyntherisML.batch_logit_gradients(
        logits, targets
    )

    # Compare against our verified single-example
    # analytical gradients.
    expected = hcat([
        SyntherisML.analytical_logit_gradients(
            logits[:, i], targets[i]
        )
        for i in eachindex(targets)
    ]...)

    @test size(gradients) == size(logits)
    @test eltype(gradients) == Float32

    @test isapprox(
        gradients, expected; atol=1e-6
    )

    # Each column's gradients sum to approximately zero.
    @test maximum(abs.(sum(gradients; dims=1))) < 1e-5

    # The target class gradient should be negative.
    @test all(
        gradients[targets[i] + 1, i] < 0
        for i in eachindex(targets)
    )

    # No modification to the original logits.
    @test logits == original

    # Mismatched batch dimensions.
    @test_throws ArgumentError SyntherisML.batch_logit_gradients(
        logits, [0, 1]
    )

    # Empty batches.
    @test_throws ArgumentError SyntherisML.batch_logit_gradients(
        zeros(Float32, 3, 0), Int[]
    )
end

@testset "Vectorized output gradients" begin
    embeddings = Float32.([
        1 2
        3 4
        5 6
    ])

    weights = Float32.([
        0.2 -0.1
        0.4  0.3
        -0.2  0.5
    ])

    bias = Float32[0.1, -0.2, 0.3]

    inputs = [0, 2, 0, 1]
    targets = [1, 0, 2, 1]

    original_e = copy(embeddings)
    original_w = copy(weights)
    original_b = copy(bias)

    expected = SyntherisML.batch_analytical_gradients(
        embeddings, weights, bias,
        inputs, targets
    )

    actual = SyntherisML.vectorized_output_gradients(
        embeddings, weights, bias,
        inputs, targets
    )

    @test size(actual.weight_grads) == size(weights)
    @test size(actual.bias_grads) == size(bias)

    @test eltype(actual.weight_grads) == Float32
    @test eltype(actual.bias_grads) == Float32

    @test isapprox(
        actual.weight_grads,
        expected.weight_grads;
            atol=1e-6
    )

    @test isapprox(
        actual.bias_grads,
        expected.bias_grads;
            atol=1e-6
    )

    # Original model must remain unchanged.
    @test embeddings == original_e
    @test weights == original_w
    @test bias == original_b

    # A single-example batch should also work.
    single = SyntherisML.vectorized_output_gradients(
        embeddings, weights, bias, [0], [2]
    )

    reference = SyntherisML.sparse_analytical_gradients(
        embeddings, weights, bias, 0, 2
    )

    @test isapprox(
        single.weight_grads,
        reference.weight_grads;
            atol=1e-6
    )

    @test isapprox(
        single.bias_grads,
        reference.bias_grads;
            atol=1e-6
    )
end

@testset "Vectorized embedding gradients" begin
    embeddings = Float32.([1 2; 3 4; 5 6])
    weights = Float32.([0.2 -0.1; 0.4 0.3; -0.2 0.5])
    bias = Float32[0.1, -0.2, 0.3]

    inputs = [0, 2, 0, 1]
    targets = [1, 0, 2, 1]

    original_e = copy(embeddings)
    original_w = copy(weights)
    original_b = copy(bias)

    expected = SyntherisML.batch_analytical_gradients(
        embeddings, weights, bias, inputs, targets
    ).embedding_grads

    actual = SyntherisML.vectorized_embedding_gradients(
        embeddings, weights, bias, inputs, targets
    )

    @test Set(keys(actual)) == Set(keys(expected))

    for row_index in keys(expected)
        @test isapprox(
            actual[row_index],
            expected[row_index];
                atol=1e-6
        )
    end

    @test embeddings == original_e
    @test weights == original_w
    @test bias == original_b

    @test_throws ArgumentError SyntherisML.vectorized_embedding_gradients(
        embeddings, weights, bias, Int[], Int[]
    )

    @test_throws ArgumentError SyntherisML.vectorized_embedding_gradients(
        embeddings, weights, bias, [0, 1], [1]
    )
end

@testset "Unified vectorized gradients" begin
    embeddings = Float32.([1 2; 3 4; 5 6])
    weights = Float32.([0.2 -0.1; 0.4 0.3; -0.2 0.5])
    bias = Float32[0.1, -0.2, 0.3]

    inputs = [0, 2, 0, 1]
    targets = [1, 0, 2, 1]

    original_e = copy(embeddings)
    original_w = copy(weights)
    original_b = copy(bias)

    expected = SyntherisML.batch_analytical_gradients(
        embeddings, weights, bias, inputs, targets
    )

    actual = SyntherisML.vectorized_batch_gradients(
        embeddings, weights, bias, inputs, targets
    )

    # All gradient fields must be present.
    @test propertynames(actual) == (
    :embedding_grads,
    :weight_grads,
    :bias_grads
    )

    # Compare sparse embedding gradients.
    @test Set(keys(actual.embedding_grads)) ==
    Set(keys(expected.embedding_grads))

    for row in keys(expected.embedding_grads)
        @test isapprox(
            actual.embedding_grads[row],
            expected.embedding_grads[row];
                atol=1e-6
        )
    end

    # Compare output gradients.
    @test isapprox(
        actual.weight_grads,
        expected.weight_grads;
            atol=1e-6
    )

    @test isapprox(
        actual.bias_grads,
        expected.bias_grads;
            atol=1e-6
    )

    # Parameters must remain unchanged.
    @test embeddings == original_e
    @test weights == original_w
    @test bias == original_b
end

@testset "Vectorized training step parity" begin
    embeddings = Float32.([1 2; 3 4; 5 6])
    weights = Float32.([
        0.2 -0.1
        0.4  0.3
        -0.2  0.5
    ])
    bias = Float32[0.1, -0.2, 0.3]

    inputs = [0, 2, 0, 1]
    targets = [1, 0, 2, 1]
    rate = 0.01f0

    # Sequential minibatch reference.
    e1 = copy(embeddings)
    w1 = copy(weights)
    b1 = copy(bias)

    reference_loss = SyntherisML.batch_analytical_train_step!(
        e1, w1, b1, inputs, targets, rate
    )

    # New vectorized implementation.
    e2 = copy(embeddings)
    w2 = copy(weights)
    b2 = copy(bias)

    vectorized_loss = SyntherisML.vectorized_batch_train_step!(
        e2, w2, b2, inputs, targets, rate
    )

    @test isapprox(vectorized_loss, reference_loss; atol=1e-6)
    @test isapprox(e2, e1; atol=1e-5)
    @test isapprox(w2, w1; atol=1e-5)
    @test isapprox(b2, b1; atol=1e-5)

    # Verify that the model actually updated.
    @test e2 != embeddings
    @test w2 != weights
    @test b2 != bias
end

@testset "Vectorized multi-epoch training parity" begin
    embeddings = Float32.([1 0; 0 1; 1 1])
    weights = Float32.([
        0.1  0.0
        0.0  0.1
        0.1 -0.1
    ])
    bias = zeros(Float32, 3)

    inputs = [0, 1, 2, 0, 1, 2, 0]
    targets = [1, 2, 0, 2, 0, 1, 1]

    for batch_size in (1, 3, 8)
        e1, w1, b1 =
        copy(embeddings), copy(weights), copy(bias)

        e2, w2, b2 =
        copy(embeddings), copy(weights), copy(bias)

        reference = SyntherisML.batch_analytical_train_epochs!(
            e1, w1, b1,
            inputs, targets, 3, batch_size, 0.01f0
        )

        actual = SyntherisML.vectorized_batch_train_epochs!(
            e2, w2, b2,
            inputs, targets, 3, batch_size, 0.01f0
        )

        @test isapprox(e2, e1; atol=1e-5, rtol=1e-5)
        @test isapprox(w2, w1; atol=1e-5, rtol=1e-5)
        @test isapprox(b2, b1; atol=1e-5, rtol=1e-5)
        @test isapprox(actual, reference; atol=1e-5, rtol=1e-5)

        @test length(actual) == 3
        @test all(isfinite, actual)
    end
end

@testset "Vectorized cross-entropy loss" begin
    logits = Float32.([
        2 1000 0
        1 1001 0
        0 1002 0
    ])

    targets = [0, 2, 1]
    original = copy(logits)

    expected = sum(
        SyntherisML.cross_entropy_loss(
            logits[:, i], targets[i]
        )
        for i in eachindex(targets)
    ) / length(targets)

    actual = SyntherisML.batch_cross_entropy_loss(
        logits, targets
    )

    @test isapprox(actual, expected; atol=1e-5)
    @test isfinite(actual)
    @test logits == original

    # Uniform logits have loss log(V).
    uniform_loss = SyntherisML.batch_cross_entropy_loss(
        zeros(Float32, 3, 4),
        [0, 1, 2, 0]
    )

    @test isapprox(uniform_loss, log(3); atol=1e-6)

    @test_throws ArgumentError SyntherisML.batch_cross_entropy_loss(
        logits, [0, 1]
    )

    @test_throws ArgumentError SyntherisML.batch_cross_entropy_loss(
        zeros(Float32, 3, 0), Int[]
    )
end

@testset "Shared forward-pass loss and gradients" begin
    embeddings = Float32.([1 2; 3 4; 5 6])

    weights = Float32.([
        0.2 -0.1
        0.4  0.3
        -0.2  0.5
    ])

    bias = Float32[0.1, -0.2, 0.3]

    inputs = [0, 2, 0, 1]
    targets = [1, 0, 2, 1]

    original_e = copy(embeddings)
    original_w = copy(weights)
    original_b = copy(bias)

    result = SyntherisML.vectorized_batch_loss_and_gradients(
        embeddings, weights, bias,
        inputs, targets
    )

    reference = SyntherisML.batch_analytical_gradients(
        embeddings, weights, bias,
        inputs, targets
    )

    logits = SyntherisML.batch_forward_logits(
        embeddings, weights, bias, inputs
    )

    expected_loss = SyntherisML.batch_cross_entropy_loss(
        logits, targets
    )

    @test isapprox(result.loss, expected_loss; atol=1e-6)

    @test isapprox(
        result.weight_grads,
        reference.weight_grads;
            atol=1e-5
    )

    @test isapprox(
        result.bias_grads,
        reference.bias_grads;
            atol=1e-5
    )

    @test Set(keys(result.embedding_grads)) ==
    Set(keys(reference.embedding_grads))

    for row in keys(reference.embedding_grads)
        @test isapprox(
            result.embedding_grads[row],
            reference.embedding_grads[row];
                atol=1e-5
        )
    end

    @test embeddings == original_e
    @test weights == original_w
    @test bias == original_b
end

@testset "Fused softmax loss and gradients" begin
    logits = Float32.([
        2 1000 -1
        1 1001  0
        0 1002  1
    ])

    targets = [0, 2, 1]
    original = copy(logits)

    result = SyntherisML.batch_softmax_loss_and_gradients(
        logits, targets
    )

    expected_loss = SyntherisML.batch_cross_entropy_loss(
        logits, targets
    )

    expected_grads = SyntherisML.batch_logit_gradients(
        logits, targets
    )

    @test isapprox(result.loss, expected_loss; atol=1e-5)
    @test isapprox(result.logit_grads, expected_grads; atol=1e-6)
    @test isfinite(result.loss)
    @test logits == original

    @test maximum(abs.(sum(result.logit_grads; dims=1))) < 1e-5

    @test_throws ArgumentError SyntherisML.batch_softmax_loss_and_gradients(
        zeros(Float32, 3, 0), Int[]
    )

    @test_throws ArgumentError SyntherisML.batch_softmax_loss_and_gradients(
        logits, [0, 1]
    )
end

@testset "Preallocated forward pass" begin
    embeddings = Float32.([1 2; 3 4; 5 6])
    weights = Float32.([1 0; 0 1; 1 1])
    bias = Float32[0.5, -1.0, 2.0]
    inputs = [0, 2, 0, 1]

    expected = SyntherisML.batch_forward_logits(
        embeddings, weights, bias, inputs
    )

    output = zeros(Float32, 3, 4)

    result = SyntherisML.batch_forward_logits!(
        output, embeddings, weights, bias, inputs
    )

    @test result === nothing
    @test isapprox(output, expected; atol=1e-6)

    # Verify that the buffer can be reused.
    fill!(output, 99f0)

    SyntherisML.batch_forward_logits!(
        output, embeddings, weights, bias, inputs
    )

    @test isapprox(output, expected; atol=1e-6)

    # Verify incorrect destination dimensions are rejected.
    @test_throws DimensionMismatch SyntherisML.batch_forward_logits!(
        zeros(Float32, 2, 4),
        embeddings,
        weights,
        bias,
        inputs
    )
end

@testset "Preallocated embedding gathering" begin
    embeddings = Float32.([
        1 2
        3 4
        5 6
    ])

    inputs = [0, 2, 0, 1]

    buffer = zeros(Float32, 2, 4)

    expected = Float32.([
        1 5 1 3
        2 6 2 4
    ])

    result = SyntherisML.gather_embeddings!(
        buffer, embeddings, inputs
    )

    @test result === nothing
    @test buffer == expected

    # Reuse the same buffer with different contents.
    fill!(buffer, 99f0)

    SyntherisML.gather_embeddings!(
        buffer, embeddings, inputs
    )

    @test buffer == expected

    # Original embeddings remain unchanged.
    @test embeddings == Float32.([
        1 2
        3 4
        5 6
    ])

    # Incorrect buffer dimensions.
    @test_throws DimensionMismatch SyntherisML.gather_embeddings!(
        zeros(Float32, 3, 4),
        embeddings,
        inputs
    )

    # Empty batches.
    @test_throws ArgumentError SyntherisML.gather_embeddings!(
        zeros(Float32, 2, 0),
        embeddings,
        Int[]
    )
end

@testset "Reusable-buffer forward pass" begin
    embeddings = Float32.([1 2; 3 4; 5 6])
    weights = Float32.([1 0; 0 1; 1 1])
    bias = Float32[0.5, -1.0, 2.0]

    inputs = [0, 2, 0, 1]

    logits = zeros(Float32, 3, 4)
    batch_embeddings = zeros(Float32, 2, 4)

    expected = SyntherisML.batch_forward_logits(
        embeddings, weights, bias, inputs
    )

    result = SyntherisML.batch_forward_logits!(
        logits, batch_embeddings,
        embeddings, weights, bias, inputs
    )

    @test result === nothing
    @test isapprox(logits, expected; atol=1e-6)

    # Reuse the same buffers with old data.
    fill!(logits, 99f0)
    fill!(batch_embeddings, -99f0)

    SyntherisML.batch_forward_logits!(
        logits, batch_embeddings,
        embeddings, weights, bias, inputs
    )

    @test isapprox(logits, expected; atol=1e-6)

    @test batch_embeddings == Float32[
        1 5 1 3
        2 6 2 4
    ]

    # Reject incorrect logits dimensions.
    @test_throws DimensionMismatch SyntherisML.batch_forward_logits!(
        zeros(Float32, 2, 4),
        batch_embeddings,
        embeddings, weights, bias, inputs
    )
end

@testset "Preallocated gradients with rectangular batch" begin
    logits = Float32.([
        2 0 1 3
        1 2 0 4
        0 1 2 5
    ])

    targets = [0, 1, 2, 0]
    original = copy(logits)

    expected = SyntherisML.batch_logit_gradients(
        logits, targets
    )

    buffer = zeros(Float32, 3, 4)

    SyntherisML.batch_logit_gradients!(
        buffer, logits, targets
    )

    @test isapprox(buffer, expected; atol=1e-6)
    @test logits == original

    # Wrong destination shape must be rejected.
    @test_throws DimensionMismatch SyntherisML.batch_logit_gradients!(
        zeros(Float32, 3, 3),
            logits,
            targets
    )
end

@testset "Preallocated output gradients" begin
    embeddings = Float32.([1 2; 3 4; 5 6])

    weights = Float32.([
        0.2 -0.1
        0.4  0.3
        -0.2  0.5
    ])

    bias = Float32[0.1, -0.2, 0.3]
    inputs = [0, 2, 0, 1]
    targets = [1, 0, 2, 1]

    batch_embeddings = zeros(Float32, 2, 4)

    SyntherisML.gather_embeddings!(
        batch_embeddings, embeddings, inputs
    )

    logits = SyntherisML.batch_forward_logits(
        embeddings, weights, bias, inputs
    )

    logit_grads = SyntherisML.batch_logit_gradients(
        logits, targets
    )

    original_grads = copy(logit_grads)

    reference = SyntherisML.vectorized_output_gradients(
        embeddings, weights, bias, inputs, targets
    )

    weight_buffer = zeros(Float32, size(weights))
    bias_buffer = zeros(Float32, size(bias))

    result = SyntherisML.batch_output_gradients!(
        weight_buffer, bias_buffer,
        logit_grads, batch_embeddings
    )

    @test result === nothing
    @test isapprox(
        weight_buffer, reference.weight_grads;
            atol=1e-6
    )
    @test isapprox(
        bias_buffer, reference.bias_grads;
            atol=1e-6
    )

    # Reuse both buffers.
    fill!(weight_buffer, 99f0)
    fill!(bias_buffer, 99f0)

    SyntherisML.batch_output_gradients!(
        weight_buffer, bias_buffer,
        logit_grads, batch_embeddings
    )

    @test isapprox(
        weight_buffer, reference.weight_grads;
            atol=1e-6
    )
    @test isapprox(
        bias_buffer, reference.bias_grads;
            atol=1e-6
    )

    # Source gradients must remain unchanged.
    @test logit_grads == original_grads

    # Incorrect destination dimensions.
    @test_throws DimensionMismatch SyntherisML.batch_output_gradients!(
        zeros(Float32, 2, 2),
        bias_buffer,
        logit_grads,
        batch_embeddings
    )

    @test_throws DimensionMismatch SyntherisML.batch_output_gradients!(
        weight_buffer,
        zeros(Float32, 2),
        logit_grads,
        batch_embeddings
    )
end

@testset "Preallocated embedding gradient scatter" begin
    inputs = [0, 2, 0, 1]

    # D × B: 2 embedding dimensions, 4 examples
    columns = Float32.([
        0.2 -0.3  0.4  0.1
        0.5  0.6 -0.1 -0.2
    ])

    # V × D: 3 vocabulary tokens, 2 dimensions
    buffer = fill(99f0, 3, 2)

    original_columns = copy(columns)

    expected = Float32.([
        0.6  0.4
        0.1 -0.2
        -0.3  0.6
    ])

    result = SyntherisML.scatter_embedding_gradients!(
    buffer, columns, inputs
    )

    @test result === nothing
    @test isapprox(buffer, expected; atol=1e-6)
    @test columns == original_columns

    # Check that buffer reuse doesn't accumulate stale data.
    SyntherisML.scatter_embedding_gradients!(
    buffer, columns, inputs
    )

    @test isapprox(buffer, expected; atol=1e-6)

    # Invalid embedding dimensions.
    @test_throws DimensionMismatch SyntherisML.scatter_embedding_gradients!(
    zeros(Float32, 3, 3), columns, inputs
    )

    # Invalid batch length.
    @test_throws DimensionMismatch SyntherisML.scatter_embedding_gradients!(
    buffer, columns, [0, 1]
    )
end

@testset "Preallocated fused softmax" begin
    logits = Float32.([
        2 1000 -1
        1 1001  0
        0 1002  1
    ])

    targets = [0, 2, 1]
    original = copy(logits)

    reference =
    SyntherisML.batch_softmax_loss_and_gradients(
        logits, targets
    )

    buffer = zeros(Float32, size(logits))

    loss = SyntherisML.batch_softmax_loss_and_gradients!(
        buffer, logits, targets
    )

    @test isapprox(loss, reference.loss; atol=1e-6)

    @test isapprox(
        buffer, reference.logit_grads;
            atol=1e-6
    )

    @test logits == original

    # Reusing the buffer must give identical results.
    fill!(buffer, 99f0)

    second_loss =
    SyntherisML.batch_softmax_loss_and_gradients!(
        buffer, logits, targets
    )

    @test isapprox(second_loss, reference.loss; atol=1e-6)
    @test isapprox(buffer, reference.logit_grads; atol=1e-6)

    # Incorrect destination dimensions.
    @test_throws DimensionMismatch SyntherisML.batch_softmax_loss_and_gradients!(
        zeros(Float32, 2, 3),
        logits,
        targets
    )
end
