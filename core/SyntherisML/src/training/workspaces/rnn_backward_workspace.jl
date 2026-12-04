struct RNNBackwardWorkspace{T<:AbstractFloat}
    input_dim::Int
    hidden_dim::Int
    sequence_length::Int

    delta_history::Matrix{T}
    input_grads::Matrix{T}
    initial_hidden_grads::Vector{T}
    input_weight_grads::Matrix{T}
    recurrent_weight_grads::Matrix{T}
    hidden_bias_grads::Vector{T}
end

function RNNBackwardWorkspace(
    ::Type{T},
    D::Int,
    H::Int,
    L::Int
)::RNNBackwardWorkspace{T} where {T<:AbstractFloat}
    D > 0 || throw(ArgumentError("Input dimension must be positive"))
    H > 0 || throw(ArgumentError("Hidden dimension must be positive"))
    L >= 0 || throw(ArgumentError("Sequence length cannot be negative"))

    # Δ       ∈ ℝᴴˣᴸ
    # ∇X      ∈ ℝᴰˣᴸ
    # ∇h₀     ∈ ℝᴴ
    # ∇Wₓₕ    ∈ ℝᴴˣᴰ
    # ∇Wₕₕ    ∈ ℝᴴˣᴴ
    # ∇bₕ     ∈ ℝᴴ

    delta_history = Matrix{T}(undef, H, L)
    input_grads = Matrix{T}(undef, D, L)
    initial_hidden_grads = Vector{T}(undef, H)
    input_weight_grads = Matrix{T}(undef, H, D)
    recurrent_weight_grads = Matrix{T}(undef, H, H)
    hidden_bias_grads = Vector{T}(undef, H)

    return RNNBackwardWorkspace{T}(
        D,
        H,
        L,
        delta_history,
        input_grads,
        initial_hidden_grads,
        input_weight_grads,
        recurrent_weight_grads,
        hidden_bias_grads
    )
end