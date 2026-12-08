function rnn_orthogonal_weights(
rng::AbstractRNG,
::Type{T},
hidden_dim::Int;
gain::Real = 1
)::Matrix{T} where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported recurrent weight precision"))
    hidden_dim > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    gain_t = T(gain)
    isfinite(gain_t) && gain_t > zero(T) || throw(ArgumentError("Gain must be positive and finite"))

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # A ∈ ℝᴴˣᴴ
    # A = QR
    #
    # sⱼ = -1 if Rⱼⱼ < 0, otherwise 1
    #
    # Wᵢⱼ = γQᵢⱼsⱼ
    # =============================================

    # Generate a standard Gaussian random matrix A.
    A = randn(rng, T, hidden_dim, hidden_dim)

    # Compute its QR decomposition.
    factorization = qr(A)

    # Materialize the orthogonal matrix Q and obtain the triangular matrix R.
    orthogonal = Matrix(factorization.Q)
    triangular = factorization.R

    # Apply the sign correction and gain
    # to every column of Q.
    @inbounds for col in 1:hidden_dim
        # Determine the sign using triangular[col, col].
        sign = triangular[col, col] < zero(T) ? -one(T) : one(T)

        # Calculate the multiplier using the sign and gain_t.
        multiplier = gain_t * sign

        for row in 1:hidden_dim
            # Multiply orthogonal[row, col] by the multiplier.
            orthogonal[row, col] *= multiplier
        end
    end
    return orthogonal
end

function rnn_initialize_parameters(
    rng::AbstractRNG,
    ::Type{T},
    vocab_size::Int,
    embedding_dim::Int,
    hidden_dim::Int;
    recurrent_gain::Real = 1
)::NamedTuple where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported model precision"))
    vocab_size > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    embedding_dim > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    hidden_dim > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    gain_t = T(recurrent_gain)
    isfinite(gain_t) && gain_t > zero(T) || throw(ArgumentError("Recurrent gain must be positive and finite"))

    V = vocab_size
    D = embedding_dim
    H = hidden_dim

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # E    ∈ ℝᴰˣⱽ
    # Wₓₕ  ∈ ℝᴴˣᴰ
    # Wₕₕ  ∈ ℝᴴˣᴴ
    # bₕ   ∈ ℝᴴ
    # Wₕᵧ  ∈ ℝⱽˣᴴ
    # bᵧ   ∈ ℝⱽ
    # =============================================

    # Calculate the embedding and input scales. Both use 1 / √D.
    embedding_scale = one(T) / sqrt(T(D))
    input_scale = one(T) / sqrt(T(D))

    # Initialize embeddings.
    embeddings = randn(rng, T, D, V)
    embeddings .*= embedding_scale

    # Initialize input_weights.
    input_weights = randn(rng, T, H, D)
    input_weights .*= input_scale

    # Initialize recurrent_weights using our orthogonal initialization function.
    recurrent_weights = rnn_orthogonal_weights(rng, T, H; gain=gain_t)

    # Initialize hidden_bias to zeros.
    hidden_bias = zeros(T, H)

    # Calculate the output weight scale. Use 1 / √H.
    output_weight_scale = one(T) / sqrt(T(H))

    # Initialize output_weights.
    output_weights =  randn(rng, T, V, H)
    output_weights .*= output_weight_scale

    # Initialize output_bias to zeros.
    output_bias = zeros(T, V)
    return (;
        embeddings,
        input_weights,
        recurrent_weights,
        hidden_bias,
        output_weights,
        output_bias
    )
end