@testset "Training workspace initialization" begin
    embeddings = zeros(Float32, 3, 2)
    weights = zeros(Float32, 3, 2)
    bias = zeros(Float32, 3)

    workspace = SyntherisML.TrainingWorkspace(
        embeddings, weights, bias, 4
    )
    @test size(workspace.batch_embeddings) == (2, 4)
    @test size(workspace.logits) == (3, 4)
    @test size(workspace.logit_grads) == (3, 4)
    @test size(workspace.weight_grads) == (3, 2)
    @test length(workspace.bias_grads) == 3
    @test size(workspace.embedding_columns) == (2, 4)
    @test size(workspace.embedding_grads) == (3, 2)
    @test eltype(workspace.logits) == Float32
    @test_throws ArgumentError SyntherisML.TrainingWorkspace(
        embeddings, weights, bias, 0
    )
    @test_throws DimensionMismatch SyntherisML.TrainingWorkspace(
        embeddings, zeros(Float32, 4, 2), bias, 4
    )
    @test workspace isa SyntherisML.TrainingWorkspace{Float32}
end

@testset "Workspace training step parity" begin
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

    inputs = [0, 2, 0]
    targets = [1, 0, 2]
    rate = 0.01f0

    # Reference model
    e1 = copy(embeddings)
    w1 = copy(weights)
    b1 = copy(bias)

    expected_loss = SyntherisML.vectorized_batch_train_step!(
        e1, w1, b1, inputs, targets, rate
    )

    # Workspace model, capacity greater than batch size
    e2 = copy(embeddings)
    w2 = copy(weights)
    b2 = copy(bias)

    workspace = SyntherisML.TrainingWorkspace(
        e2, w2, b2, 8
    )

    actual_loss = SyntherisML.workspace_batch_train_step!(
        workspace,
        e2, w2, b2,
        inputs, targets, rate
    )

    @test isapprox(actual_loss, expected_loss; atol=1e-6)
    @test isapprox(e2, e1; atol=1e-5)
    @test isapprox(w2, w1; atol=1e-5)
    @test isapprox(b2, b1; atol=1e-5)

    # Reject a batch larger than workspace capacity.
    @test_throws ArgumentError SyntherisML.workspace_batch_train_step!(
        workspace, e2, w2, b2,
        fill(0, 9), fill(1, 9), rate
    )
end


@testset "Workspace consecutive-batch parity" begin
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
    rate = 0.01f0

    # Independent reference parameters.
    e_ref = copy(embeddings)
    w_ref = copy(weights)
    b_ref = copy(bias)

    # Workspace parameters.
    e = copy(embeddings)
    w = copy(weights)
    b = copy(bias)

    workspace = SyntherisML.TrainingWorkspace(
        e, w, b, 4
    )

    batches = [
        ([0, 2, 0, 1], [1, 0, 2, 1]),
        ([1], [2])
    ]

    for (inputs, targets) in batches
        expected_loss =
        SyntherisML.vectorized_batch_train_step!(
            e_ref, w_ref, b_ref,
            inputs, targets, rate
        )

        actual_loss =
        SyntherisML.workspace_batch_train_step!(
            workspace, e, w, b,
            inputs, targets, rate
        )

        @test isapprox(
            actual_loss, expected_loss;
                atol=1e-6
        )

        @test isapprox(e, e_ref; atol=1e-5)
        @test isapprox(w, w_ref; atol=1e-5)
        @test isapprox(b, b_ref; atol=1e-5)
    end
end


@testset "Workspace multi-epoch training parity" begin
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

    inputs = [0, 1, 2, 0, 1, 2, 0]
    targets = [1, 2, 0, 2, 0, 1, 1]

    for batch_size in (1, 3, 8)

        e_ref = copy(embeddings)
        w_ref = copy(weights)
        b_ref = copy(bias)

        e = copy(embeddings)
        w = copy(weights)
        b = copy(bias)

        # One workspace, enough for eight examples.
        workspace = SyntherisML.TrainingWorkspace(
            e, w, b, 8
        )

        reference = SyntherisML.vectorized_batch_train_epochs!(
            e_ref, w_ref, b_ref,
            inputs, targets,
            3, batch_size, 0.01f0
        )

        actual = SyntherisML.workspace_train_epochs!(
            workspace,
            e, w, b,
            inputs, targets,
            3, batch_size, 0.01f0
        )

        @test isapprox(e, e_ref; atol=1e-5)
        @test isapprox(w, w_ref; atol=1e-5)
        @test isapprox(b, b_ref; atol=1e-5)
        @test isapprox(actual, reference; atol=1e-5)

        @test length(actual) == 3
        @test all(isfinite, actual)
    end
end
