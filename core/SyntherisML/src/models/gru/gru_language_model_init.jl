function _gru_glorot_uniform(
    rng::AbstractRNG,
    ::Type{T},
    output_dim::Int,
    input_dim::Int
)::Matrix{T} where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported GRU precision"))
    output_dim > 0 || throw(ArgumentError("Invalid output dimension"))
    input_dim > 0 || throw(ArgumentError("Invalid input dimension"))

    # =========================================
    # Calculate the Glorot bound.
    # a = sqrt(6 / (input_dim + output_dim))
    # Preserve precision T.
    # =========================================
    glorot_bound = sqrt(T(6) / T(input_dim + output_dim))

    # =========================================
    # Generate a random matrix.
    # Dimensions: output_dim × input_dim
    # Distribution: Uniform [0, 1)
    # =========================================
    matrix = rand(rng, T, output_dim, input_dim)

    # =========================================
    # Transform the existing matrix
    # into the interval [-a, a].
    # Use a fused in-place broadcast.
    # =========================================
    @. matrix = T(2) * glorot_bound * matrix - glorot_bound

    # Return the initialized matrix.
    return matrix
end

function initialize_gru_language_model(
    ::Type{T},
    vocabulary_size::Int,
    embedding_dim::Int,
    hidden_dim::Int;
    rng::AbstractRNG=Random.default_rng()
)::NamedTuple where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported GRU precision"))
    vocabulary_size > 0 || throw(ArgumentError("Invalid vocabulary size"))
    embedding_dim > 0 || throw(ArgumentError("Invalid embedding dimension"))
    hidden_dim > 0 || throw(ArgumentError("Invalid hidden dimension"))

    V = vocabulary_size
    D = embedding_dim
    H = hidden_dim

    # =========================================
    # STAGE 1: Embedding matrix.
    # Dimensions: D × V
    # Initialization: Normal, scaled by 1/sqrt(D)
    # =========================================
    embeddings = randn(rng, T, D, V)
    embeddings .*= one(T) / sqrt(T(D))

    # =========================================
    # STAGE 2: Reset gate parameters.
    # Input weights:      H × D (Glorot)
    # Recurrent weights:  H × H (Orthogonal)
    # Bias:               H     (Zero)
    # =========================================
    reset_input_weights = _gru_glorot_uniform(rng, T, H, D)
    reset_recurrent_weights = rnn_orthogonal_weights(rng, T, H)
    reset_bias = zeros(T, H)

    # =========================================
    # STAGE 3: Update gate parameters.
    # Same dimensions and initialization
    # strategies as the reset gate.
    # =========================================
    update_input_weights = _gru_glorot_uniform(rng, T, H, D)
    update_recurrent_weights = rnn_orthogonal_weights(rng, T, H)
    update_bias = zeros(T, H)

    # =========================================
    # STAGE 4: Candidate parameters.
    # Same dimensions and initialization
    # strategies as the reset gate.
    # =========================================
    candidate_input_weights = _gru_glorot_uniform(rng, T, H, D)
    candidate_recurrent_weights = rnn_orthogonal_weights(rng, T, H)
    candidate_bias = zeros(T, H)

    # =========================================
    # STAGE 5: Output projection.
    # Output weights: V × H (Glorot)
    # Output bias:    V     (Zero)
    # =========================================
    output_weights = _gru_glorot_uniform(rng, T, V, H)
    output_bias = zeros(T, V)

    # =========================================
    # STAGE 6: Assemble the GRU parameters.
    # =========================================
    gru = (;
        reset_input_weights,
        reset_recurrent_weights,
        reset_bias,

        update_input_weights,
        update_recurrent_weights,
        update_bias,

        candidate_input_weights,
        candidate_recurrent_weights,
        candidate_bias
    )

    return (;
        embeddings,
        gru,
        output_weights,
        output_bias
    )
end

@inline function gru_language_model_parameter_count(
    vocabulary_size::Int,
    embedding_dim::Int,
    hidden_dim::Int
)::Int
    vocabulary_size > 0 || throw(ArgumentError("Invalid vocabulary size"))
    embedding_dim > 0 || throw(ArgumentError("Invalid embedding dimension"))
    hidden_dim > 0 || throw(ArgumentError("Invalid hidden dimension"))

    V = vocabulary_size
    D = embedding_dim
    H = hidden_dim

    # Calculate the complete number of trainable numerical elements using V, D and H.
    return (V + 3 * H) * (D + H + 1)
end

@inline function gru_language_model_parameter_bytes(
    ::Type{T},
    vocabulary_size::Int,
    embedding_dim::Int,
    hidden_dim::Int
)::Int where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported GRU precision"))

    # Reuse gru_language_model_parameter_count() and convert its result to numerical bytes.
    return gru_language_model_parameter_count(vocabulary_size, embedding_dim, hidden_dim) * sizeof(T)
end