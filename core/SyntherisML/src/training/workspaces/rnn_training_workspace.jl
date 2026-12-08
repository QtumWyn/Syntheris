struct RNNTrainingWorkspace{T<:AbstractFloat}
    vocab_size::Int
    embedding_dim::Int
    hidden_dim::Int
    sequence_length::Int

    # Forward buffers.
    inputs::Matrix{T}
    hidden_state_history::Matrix{T}
    logits::Matrix{T}

    # Loss buffer.
    logit_grads::Matrix{T}

    # Backward buffers.
    embedding_grads::Matrix{T}
    output_weight_grads::Matrix{T}
    output_bias_grads::Vector{T}
    hidden_gradients::Matrix{T}

    # Recurrent backward workspace.
    backward_workspace::RNNBackwardWorkspace{T}
end

function RNNTrainingWorkspace(
    ::Type{T},
    V::Int,
    D::Int,
    H::Int,
    L::Int
)::RNNTrainingWorkspace{T} where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported training precision"))
    V > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    L > 0 || throw(ArgumentError("Training sequence must be nonempty"))

    # =============================================
    # FORWARD STORAGE
    # =============================================
    #
    # X ∈ ℝᴰˣᴸ
    # S ∈ ℝᴴˣ⁽ᴸ⁺¹⁾
    # Z ∈ ℝⱽˣᴸ
    # =============================================

    # Allocate inputs.
    inputs = Matrix{T}(undef, D, L)

    # Allocate hidden_state_history.
    hidden_state_history = Matrix{T}(undef, H, (L + 1))

    # Allocate logits.
    logits = Matrix{T}(undef, V, L)

    # =============================================
    # LOSS STORAGE
    # =============================================
    #
    # G ∈ ℝⱽˣᴸ
    # =============================================

    # Allocate logit_grads.
    logit_grads = Matrix{T}(undef, V, L)

    # =============================================
    # BACKWARD STORAGE
    # =============================================
    #
    # ∇E    ∈ ℝᴰˣⱽ
    # ∇Wₕᵧ  ∈ ℝⱽˣᴴ
    # ∇bᵧ   ∈ ℝⱽ
    # ∇H    ∈ ℝᴴˣ⁽ᴸ⁺¹⁾
    # =============================================

    # Allocate embedding_grads.
    embedding_grads = Matrix{T}(undef, D, V)

    # Allocate output_weight_grads.
    output_weight_grads = Matrix{T}(undef, V, H)

    # Allocate output_bias_grads.
    output_bias_grads = Vector{T}(undef, V)

    # Allocate hidden_gradients.
    hidden_gradients = Matrix{T}(undef, H, (L + 1))

    # Instantiate our existing RNNBackwardWorkspace.
    backward_workspace = RNNBackwardWorkspace(T, D, H, L)
    return RNNTrainingWorkspace{T}(
        V,
        D,
        H,
        L,
        inputs,
        hidden_state_history,
        logits,
        logit_grads,
        embedding_grads,
        output_weight_grads,
        output_bias_grads,
        hidden_gradients,
        backward_workspace
    )
end

@inline function rnn_parameter_gradients(
    workspace::RNNTrainingWorkspace{T}
)::NamedTuple where {T<:AbstractFloat}
    backward = workspace.backward_workspace
    return (;
        embeddings = workspace.embedding_grads,
        input_weights = backward.input_weight_grads,
        recurrent_weights = backward.recurrent_weight_grads,
        hidden_bias = backward.hidden_bias_grads,
        output_weights = workspace.output_weight_grads,
        output_bias = workspace.output_bias_grads
    )
end