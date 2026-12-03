function context_hidden_gradients(
    hidden_activations::AbstractMatrix{T},
    output_weights::AbstractMatrix{T},
    logit_grads::AbstractMatrix{T}
)::Matrix{T} where {T<:AbstractFloat}
    F, B = size(hidden_activations)
    V, weight_features = size(output_weights)
    gradient_vocab, gradient_batch = size(logit_grads)
    F > 0 || throw(ArgumentError("Hidden neuron count must be positive"))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    V > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    weight_features == F || throw(DimensionMismatch("Expected $F output weight columns, received $weight_features"))
    gradient_vocab == V || throw(DimensionMismatch("Expected $V logit-gradient rows, received $gradient_vocab"))
    gradient_batch == B || throw(DimensionMismatch("Expected $B gradient columns, received $gradient_batch"))

    # Backpropagate G through W₂, accounting for mean batch loss.
    return ((output_weights' * logit_grads) ./ gradient_batch) .* (one(T) .- hidden_activations .* hidden_activations)
end

function context_hidden_gradients!(
    destination::AbstractMatrix{T},
    hidden_representations::AbstractMatrix{T},
    output_weights::AbstractMatrix{T},
    logit_grads::AbstractMatrix{T}
)::Nothing where {T<:AbstractFloat}
    F, B = size(hidden_representations)
    V, weight_features = size(output_weights)
    F > 0 || throw(ArgumentError("Hidden units must be positive"))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    V > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    weight_features == F || throw(DimensionMismatch("Output weight features must match hidden units"))
    size(logit_grads) == (V, B) || throw(DimensionMismatch("Invalid logit gradient dimensions"))
    size(destination) == (F, B) || throw(DimensionMismatch("Invalid hidden gradient destination dimensions"))
    Base.require_one_based_indexing(destination, hidden_representations, output_weights, logit_grads)

    kernel_require_no_alias(
        destination,
        (hidden_representations, output_weights, logit_grads)
    )

    mul!(destination, output_weights', logit_grads)
    inverse_batch = inv(T(B))

    for b in 1:B
        for f in 1:F
            activation = hidden_representations[f, b]
            derivative = one(T) - activation^2
            destination[f, b] *= derivative * inverse_batch
        end
    end

    return nothing
end