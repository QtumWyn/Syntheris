function context_hidden_activations(
    batch_embeddings::AbstractMatrix{T},
    hidden_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T}
)::Matrix{T} where {T<:AbstractFloat}
    input_features, batch_size = size(batch_embeddings)
    hidden_units, weight_features = size(hidden_weights)
    input_features > 0 || throw(ArgumentError("Input feature count must be positive"))
    batch_size > 0 || throw(ArgumentError("Batch size must be positive"))
    hidden_units > 0 || throw(ArgumentError("Hidden neuron count must be positive"))
    weight_features == input_features || throw(DimensionMismatch(
        "Expected $input_features weight columns, received $weight_features"
    ))
    length(hidden_bias) == hidden_units || throw(DimensionMismatch("Expected $hidden_units hidden biases"))

    A = (hidden_weights * batch_embeddings) .+ reshape(hidden_bias, :, 1)
    Q = tanh.(A)
    return Q
end

function context_hidden_activations!(
    destination::AbstractMatrix{T},
    context_features::AbstractMatrix{T},
    hidden_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T}
)::Nothing where {T<:AbstractFloat}
    U, B = size(context_features)
    F, weight_features = size(hidden_weights)
    U > 0 || throw(ArgumentError("Input features must be positive"))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    F > 0 || throw(ArgumentError("Hidden units must be positive"))
    weight_features == U || throw(DimensionMismatch("Hidden weight input features must match context features"))
    length(hidden_bias) == F || throw(DimensionMismatch("Hidden bias length must match hidden units"))
    size(destination) == (F, B) || throw(DimensionMismatch("Invalid hidden activation destination dimensions"))
    Base.require_one_based_indexing(destination, context_features, hidden_weights, hidden_bias)

    kernel_require_no_alias(
        destination,
        (context_features, hidden_weights, hidden_bias)
    )

    mul!(destination, hidden_weights, context_features)

    for b in 1:B
        for f in 1:F
            destination[f, b] = tanh(destination[f, b] + hidden_bias[f])
        end
    end

    return nothing
end