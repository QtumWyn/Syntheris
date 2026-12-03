struct ContextWorkspace{T<:AbstractFloat, DimensionFirst}
    vocabulary_size::Int
    context_length::Int
    embedding_dim::Int
    hidden_units::Int
    batch_capacity::Int

    # Forward propagation buffers
    context_features::Matrix{T}
    hidden_representations::Matrix{T}
    logits::Matrix{T}

    # Backpropagation buffers
    logit_grads::Matrix{T}
    hidden_grads::Matrix{T}
    context_grads::Matrix{T}

    # Parameter-gradient buffers
    embedding_grads::Matrix{T}
    hidden_weight_grads::Matrix{T}
    hidden_bias_grads::Vector{T}
    output_weight_grads::Matrix{T}
    output_bias_grads::Vector{T}

end

function ContextWorkspace(
    ::Type{T},
    vocabulary_size::Integer,
    context_length::Integer,
    embedding_dim::Integer,
    hidden_units::Integer,
    batch_capacity::Integer;
    dimension_first::Bool=false
)::ContextWorkspace{T} where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported workspace precision"))
    vocabulary_size > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    context_length > 0 || throw(ArgumentError("Context length must be positive"))
    embedding_dim > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    hidden_units > 0 || throw(ArgumentError("Hidden units must be positive"))
    batch_capacity > 0 || throw(ArgumentError("Batch capacity must be positive"))

    V = Int(vocabulary_size)
    C = Int(context_length)
    D = Int(embedding_dim)
    F = Int(hidden_units)
    B = Int(batch_capacity)
    U = Base.Checked.checked_mul(C, D)

    for (rows, columns) in (
        (U, B),
        (F, B),
        (V, B),
        (V, D),
        (F, U),
        (V, F)
    )
        elements = Base.Checked.checked_mul(rows, columns)
        Base.Checked.checked_mul(elements, sizeof(T))
    end

    Base.Checked.checked_mul(F, sizeof(T))
    Base.Checked.checked_mul(V, sizeof(T))
    embedding_shape = dimension_first ? (D, V) : (V, D)

    # Allocate all eleven computational buffers.
    context_features = zeros(T, U, B)
    hidden_representations = zeros(T, F, B)
    logits = zeros(T, V, B)
    logit_grads = zeros(T, V, B)
    hidden_grads = zeros(T, F, B)
    context_grads = zeros(T, U, B)
    embedding_grads = zeros(T, embedding_shape...)
    hidden_weight_grads = zeros(T, F, U)
    hidden_bias_grads = zeros(T, F)
    output_weight_grads = zeros(T, V, F)
    output_bias_grads = zeros(T,V)
    return ContextWorkspace{T, dimension_first}(
        V,
        C,
        D,
        F,
        B,
        context_features,
        hidden_representations,
        logits,
        logit_grads,
        hidden_grads,
        context_grads,
        embedding_grads,
        hidden_weight_grads,
        hidden_bias_grads,
        output_weight_grads,
        output_bias_grads,
    )
end

function workspace_buffer_bytes(
    workspace::ContextWorkspace{T}
)::Int where {T<:AbstractFloat}
    buffers = (
        workspace.context_features,
        workspace.hidden_representations,
        workspace.logits,
        workspace.logit_grads,
        workspace.hidden_grads,
        workspace.context_grads,
        workspace.embedding_grads,
        workspace.hidden_weight_grads,
        workspace.hidden_bias_grads,
        workspace.output_weight_grads,
        workspace.output_bias_grads
    )
    return sum(length, buffers) * sizeof(T)
end