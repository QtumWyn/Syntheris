using Test
using SyntherisML
using Random

@testset "SyntherisML Package" begin
    @test nameof(SyntherisML) == :SyntherisML
end

@testset "Character vocabulary" begin
    vocabulary = SyntherisML.build_vocabulary("banana")

    @test vocabulary == Dict(
        'a' => 0,
        'b' => 1,
        'n' => 2
    )

    @test SyntherisML.build_vocabulary("") == Dict{Char, Int}()

    unicode_vocab = SyntherisML.build_vocabulary("a🦇a")

    @test unicode_vocab['a'] == 0
    @test unicode_vocab['🦇'] == 1
end

@testset "Character encoding" begin
    vocabulary = SyntherisML.build_vocabulary("banana")

    @test SyntherisML.encode("banana", vocabulary) ==
          [1, 0, 2, 0, 2, 0]

    @test SyntherisML.encode("", vocabulary) == Int[]

    unicode_vocab = SyntherisML.build_vocabulary("a🦇")

    @test SyntherisML.encode("🦇a", unicode_vocab) ==
          [1, 0]
end

@testset "Character decoding" begin
    vocabulary = SyntherisML.build_vocabulary("banana")

    @test SyntherisML.decode(
        [1, 0, 2, 0, 2, 0],
        vocabulary
    ) == "banana"

    @test SyntherisML.decode(
        Int[],
        vocabulary
    ) == ""

    text = "Syntheris 🦇💜"
    unicode_vocab = SyntherisML.build_vocabulary(text)

    tokens = SyntherisML.encode(text, unicode_vocab)

    @test SyntherisML.decode(tokens, unicode_vocab) == text
end

@testset "Bigram counting" begin
    @test SyntherisML.build_bigram_counts("banana") == Dict(
        'b' => Dict('a' => 1),
        'a' => Dict('n' => 2),
        'n' => Dict('a' => 2)
    )

    @test SyntherisML.build_bigram_counts("aaaa") == Dict(
        'a' => Dict('a' => 3)
    )

    @test isempty(SyntherisML.build_bigram_counts("a"))

    @test isempty(SyntherisML.build_bigram_counts(""))

    @test SyntherisML.build_bigram_counts("a🦇a") == Dict(
        'a' => Dict('🦇' => 1),
        '🦇' => Dict('a' => 1)
    )
end

@testset "Bigram probabilities" begin
    counts = Dict(
        'a' => Dict('b' => 3, 'c' => 1),
        'b' => Dict('a' => 2)
    )

    result = SyntherisML.calculate_probabilities(counts)

    @test result == Dict(
        'a' => Dict('b' => 0.75, 'c' => 0.25),
        'b' => Dict('a' => 1.0)
    )

    @test isapprox(sum(values(result['a'])), 1.0)

    @test SyntherisML.calculate_probabilities(
        Dict{Char, Dict{Char, Int}}()
    ) == Dict{Char, Dict{Char, Float64}}()

    @test SyntherisML.calculate_probabilities(
        Dict('a' => Dict{Char, Int}())
    ) == Dict('a' => Dict{Char, Float64}())

    @test counts == Dict(
        'a' => Dict('b' => 3, 'c' => 1),
        'b' => Dict('a' => 2)
    )
end

@testset "Weighted character sampling" begin
    transitions = Dict('🦇' => 1.0)

    @test SyntherisML.sample_next_char(transitions) == '🦇'
end

@testset "Single character generation" begin
    probabilities = Dict(
        'a' => Dict('b' => 1.0),
        'b' => Dict('a' => 1.0)
    )

    @test SyntherisML.generate_text(
        probabilities, 'a', 1
    ) == "ab"
end

@testset "Text generation" begin
    probabilities = Dict(
        'a' => Dict('b' => 1.0),
        'b' => Dict('a' => 1.0)
    )

    @test SyntherisML.generate_text(
        probabilities, 'a', 0
    ) == "a"

    @test SyntherisML.generate_text(
        probabilities, 'a', 1
    ) == "ab"

    @test SyntherisML.generate_text(
        probabilities, 'a', 5
    ) == "ababab"

    missing_transition = Dict(
        'a' => Dict('b' => 1.0)
    )

    @test SyntherisML.generate_text(
        missing_transition, 'a', 5
    ) == "ab"

    empty_transition = Dict(
        'a' => Dict{Char, Float64}()
    )

    @test SyntherisML.generate_text(
        empty_transition, 'a', 5
    ) == "a"
end

@testset "Negative log probability" begin
    @test SyntherisML.negative_log_probability(1.0) == 0.0

    @test isapprox(
        SyntherisML.negative_log_probability(0.5),
        0.6931471805599453
    )

    @test isapprox(
        SyntherisML.negative_log_probability(0.1),
        2.302585092994046
    )

    @test isapprox(
        SyntherisML.negative_log_probability(0.9),
        0.10536051565782628
    )
    @test isinf(SyntherisML.negative_log_probability(0.0))
end

@testset "Average negative log-likelihood" begin
    @test isapprox(
        SyntherisML.average_negative_log_likelihood(
            [0.9, 0.5, 0.3]
        ),
        0.6674935001812359
    )

    @test SyntherisML.average_negative_log_likelihood(
        [1.0, 1.0, 1.0]
    ) == 0.0

    @test isinf(
        SyntherisML.average_negative_log_likelihood(
            [0.5, 0.0, 0.9]
        )
    )
end

@testset "Transition probability collection" begin
    probabilities = Dict(
        'a' => Dict('b' => 0.75),
        'b' => Dict('a' => 1.0)
    )

    @test SyntherisML.collect_transition_probabilities(
        "aba", probabilities
    ) == [0.75, 1.0]

    @test SyntherisML.collect_transition_probabilities(
        "ac", probabilities
    ) == [0.0]

    @test SyntherisML.collect_transition_probabilities(
        "xy", probabilities
    ) == [0.0]
end

@testset "Text evaluation" begin
    probabilities = Dict(
        'a' => Dict('b' => 0.75),
        'b' => Dict('a' => 1.0)
    )

    @test isapprox(
        SyntherisML.evaluate_text("aba", probabilities),
        0.14384103622589045
    )

    @test isinf(
        SyntherisML.evaluate_text("ac", probabilities)
    )
end

@testset "Training and validation splitting" begin
    @test SyntherisML.split_text(
        "abcdefghij", 0.8
    ) == ("abcdefgh", "ij")

    @test SyntherisML.split_text(
        "abcdefgh", 0.5
    ) == ("abcd", "efgh")

    @test SyntherisML.split_text(
        "a🦇bcd", 0.6
    ) == ("a🦇b", "cd")

    @test SyntherisML.split_text(
        "", 0.8
    ) == ("", "")

    original = "Syntheris is learning! 🦇"
    training, validation = SyntherisML.split_text(original, 0.7)

    @test training * validation == original
end

@testset "Training and validation experiments" begin
    # Perfectly predictable transitions
    train_loss, val_loss = SyntherisML.compare_train_validation(
        "ababababab", 0.8
    )

    @test isapprox(train_loss, 0.0)
    @test isapprox(val_loss, 0.0)

    # Validation contains unseen transitions
    train_loss, val_loss = SyntherisML.compare_train_validation(
        "abababcd", 0.75
    )

    @test isapprox(train_loss, 0.0)
    @test val_loss == Inf

    # Both datasets contain familiar transitions
    train_loss, val_loss = SyntherisML.compare_train_validation(
        "abacabac", 0.5
    )

    @test isapprox(train_loss, 2 * log(2) / 3)
    @test isapprox(val_loss, 2 * log(2) / 3)
end

@testset "Laplace smoothing" begin
    counts = Dict('a' => Dict('b' => 3, 'c' => 1))
    vocabulary = Dict('a' => 0, 'b' => 1, 'c' => 2)

    result = SyntherisML.calculate_smoothed_probabilities(
        counts, vocabulary
    )

    @test isapprox(result['a']['a'], 1/7)
    @test isapprox(result['a']['b'], 4/7)
    @test isapprox(result['a']['c'], 2/7)

    @test isapprox(sum(values(result['a'])), 1.0)
end

@testset "Unseen source smoothing" begin
    counts = Dict(
        'a' => Dict('b' => 3, 'c' => 1)
    )

    vocabulary = Dict(
        'a' => 0,
        'b' => 1,
        'c' => 2
    )

    result = SyntherisML.calculate_smoothed_probabilities(
        counts, vocabulary
    )

    @test length(result) == 3

    @test all(
        isapprox(result['b'][char], 1/3)
        for char in keys(vocabulary)
    )

    @test isapprox(sum(values(result['c'])), 1.0)
end

@testset "Neural training pairs" begin
    vocabulary = SyntherisML.build_vocabulary("banana")

    inputs, targets = SyntherisML.build_training_pairs(
        "banana", vocabulary
    )

    @test inputs == [1, 0, 2, 0, 2]
    @test targets == [0, 2, 0, 2, 0]

    unicode_vocab = SyntherisML.build_vocabulary("a🦇a")

    @test SyntherisML.build_training_pairs(
        "a🦇a", unicode_vocab
    ) == ([0, 1], [1, 0])
end

@testset "Neural embedding initialization" begin
    embeddings = SyntherisML.initialize_embeddings(60, 16)

    @test size(embeddings) == (60, 16)
    @test eltype(embeddings) == Float32
    @test length(embeddings) == 960
    @test all(isfinite, embeddings)
end

@testset "Neural embedding lookup" begin
    embeddings = Float32.([
        1 2 3
        4 5 6
        7 8 9
    ])
    @test SyntherisML.get_embedding(
        embeddings, 0
    ) == Float32[1, 2, 3]

    @test SyntherisML.get_embedding(
        embeddings, 1
    ) == Float32[4, 5, 6]

    @test SyntherisML.get_embedding(
        embeddings, 2
    ) == Float32[7, 8, 9]

    @test length(
        SyntherisML.get_embedding(embeddings, 0)
    ) == 3
end

@testset "Neural output initialization" begin
    weights, bias = SyntherisML.initialize_output_layer(16, 60)

    @test size(weights) == (60, 16)
    @test length(bias) == 60

    @test eltype(weights) == Float32
    @test eltype(bias) == Float32

    @test all(iszero, bias)
    @test all(isfinite, weights)
end

@testset "Neural forward pass" begin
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

    bias = Float32.([0.5, -1.0, 2.0])

    logits = SyntherisML.forward_logits(
        embeddings, weights, bias, 1
    )

    @test logits == Float32.([3.5, 3.0, 9.0])
    @test length(logits) == 3
    @test eltype(logits) == Float32
end

@testset "Neural softmax" begin
    probabilities = SyntherisML.softmax(
        Float32[1, 2, 3]
    )

    @test isapprox(sum(probabilities), 1.0)
    @test all(p -> 0.0 <= p <= 1.0, probabilities)
    @test probabilities[3] > probabilities[2] > probabilities[1]

    large_logits = SyntherisML.softmax(
        Float32[1000, 1001, 1002]
    )

    @test all(isfinite, large_logits)
    @test isapprox(sum(large_logits), 1.0)

    @test isapprox(
        large_logits,
        probabilities
    )
end

@testset "Neural next-token probabilities" begin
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

    probabilities = SyntherisML.predict_next_probabilities(
        embeddings, weights, bias, 1
    )

    @test length(probabilities) == 3
    @test isapprox(sum(probabilities), 1.0)
    @test all(isfinite, probabilities)
    @test argmax(probabilities) == 3
end

@testset "Neural token loss" begin
    embeddings = zeros(Float32, 3, 2)
    weights = zeros(Float32, 3, 2)
    bias = zeros(Float32, 3)

    @test isapprox(
        SyntherisML.neural_token_loss(
            embeddings, weights, bias, 0, 1
        ),
        log(3)
    )

    @test isapprox(
        SyntherisML.neural_token_loss(
            embeddings, weights, bias, 1, 2
        ),
        log(3)
    )

    @test isapprox(
        SyntherisML.neural_token_loss(
            embeddings, weights, bias, 2, 0
        ),
        log(3)
    )
end

@testset "LogSumExp" begin
    @test isapprox(
        SyntherisML.logsumexp(Float32[0, 0, 0]),
        log(3)
    )

    @test isapprox(
        SyntherisML.logsumexp(Float32[1000, 1001, 1002]),
        1002.407606;
            atol=1e-4
    )

    @test isapprox(
        SyntherisML.logsumexp(Float32[0, -1000]),
        0.0
    )
end

@testset "Stable cross-entropy" begin
    @test isapprox(
        SyntherisML.cross_entropy_loss(
            Float32[0, 0, 0], 1
        ),
        log(3)
    )

    @test isapprox(
        SyntherisML.cross_entropy_loss(
            Float32[2, 1, 0], 0
        ),
        0.4076059644
    )

    @test isapprox(
        SyntherisML.cross_entropy_loss(
            Float32[0, -1000], 1
        ),
        1000.0
    )
end

@testset "Neural logit gradients" begin
    logits = Float32[2, 1, 0]

    gradients = SyntherisML.logit_gradients(logits, 0)

    @test length(gradients) == 3
    @test all(isfinite, gradients)
    @test gradients[1] < 0
    @test gradients[2] > 0
    @test gradients[3] > 0
    @test isapprox(sum(gradients), 0.0; atol=1e-6)
end

@testset "Neural bias gradients" begin
    embeddings = zeros(Float32, 3, 2)
    weights = zeros(Float32, 3, 2)
    bias = zeros(Float32, 3)

    gradients = SyntherisML.bias_gradients(
        embeddings, weights, bias, 0, 1
    )

    @test length(gradients) == 3
    @test all(isfinite, gradients)

    @test isapprox(
        gradients,
        Float32[1/3, -2/3, 1/3];
            atol=1e-6
    )
end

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

@testset "Neural weight gradients" begin
    embeddings = Float32.([
        1 2
        3 4
        5 6
    ])

    weights = zeros(Float32, 3, 2)
    bias = zeros(Float32, 3)

    gradients = SyntherisML.weight_gradients(
        embeddings, weights, bias, 1, 1
    )

    @test size(gradients) == (3, 2)
    @test all(isfinite, gradients)

    expected = Float32.([
        1   4/3
        -2  -8/3
        1   4/3
    ])

    @test isapprox(gradients, expected; atol=1e-6)
    @test weights == zeros(Float32, 3, 2)
end

@testset "Neural embedding gradients" begin
    embeddings = zeros(Float32, 3, 2)

    weights = Float32.([
        1 0
        0 1
        1 1
    ])

    bias = zeros(Float32, 3)

    gradients = SyntherisML.embedding_gradients(
        embeddings, weights, bias, 1, 1
    )

    expected = zeros(Float32, 3, 2)
    expected[2, :] .= Float32[2/3, -1/3]

    @test size(gradients) == (3, 2)
    @test all(isfinite, gradients)
    @test isapprox(gradients, expected; atol=1e-6)
    @test embeddings == zeros(Float32, 3, 2)
end

@testset "Full neural model gradients" begin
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

    token_id = 1
    target_id = 1

    embedding_grads, weight_grads, bias_grads =
    SyntherisML.model_gradients(
        embeddings, weights, bias, token_id, target_id
    )

    @test size(embedding_grads) == size(embeddings)
    @test size(weight_grads) == size(weights)
    @test size(bias_grads) == size(bias)

    @test all(isfinite, embedding_grads)
    @test all(isfinite, weight_grads)
    @test all(isfinite, bias_grads)

    @test isapprox(
        embedding_grads,
        SyntherisML.embedding_gradients(
            embeddings, weights, bias, token_id, target_id
        )
    )

    @test isapprox(
        weight_grads,
        SyntherisML.weight_gradients(
            embeddings, weights, bias, token_id, target_id
        )
    )

    @test isapprox(
        bias_grads,
        SyntherisML.bias_gradients(
            embeddings, weights, bias, token_id, target_id
        )
    )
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

@testset "Neural token sampling" begin
    rng = MersenneTwister(42)

    @test SyntherisML.sample_next_token(
        Float32[1, 0, 0], rng
    ) == 0

    @test SyntherisML.sample_next_token(
        Float32[0, 1, 0], rng
    ) == 1

    @test SyntherisML.sample_next_token(
        Float32[0, 0, 1], rng
    ) == 2
end

@testset "Neural autoregressive generation" begin
    embeddings = zeros(Float32, 1, 2)
    weights = zeros(Float32, 1, 2)
    bias = zeros(Float32, 1)

    tokens = SyntherisML.generate_neural_tokens(
        embeddings, weights, bias,
        0, 5, MersenneTwister(42)
    )

    @test tokens == [0, 0, 0, 0, 0, 0]
    @test length(tokens) == 6

    @test SyntherisML.generate_neural_tokens(
        embeddings, weights, bias,
        0, 0, MersenneTwister(42)
    ) == [0]

    @test_throws ArgumentError SyntherisML.generate_neural_tokens(
        embeddings, weights, bias,
        0, -1, MersenneTwister(42)
    )
end