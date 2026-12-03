function context_output_logits(
    hidden_activations::AbstractMatrix{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T}
)::Matrix{T} where {T<:AbstractFloat}
    F, B = size(hidden_activations)
    V, weight_features = size(output_weights)
    F > 0 || throw(ArgumentError("Hidden neuron count must be positive"))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    V > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    weight_features == F || throw(DimensionMismatch(
        "Expected $F output weight columns, received $weight_features"
    ))
    length(output_bias) == V || throw(DimensionMismatch(
        "Expected $V output biases, received $(length(output_bias))"
    ))

    # Calculate vocabulary logits Z = W₂Q + b₂.
    Z = (output_weights * hidden_activations) .+ reshape(output_bias, :, 1)
    return Z
end

function context_output_logits!(
    destination::AbstractMatrix{T},
    hidden_representations::AbstractMatrix{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T}
)::Nothing where {T<:AbstractFloat}
    F, B = size(hidden_representations)
    V, weight_features = size(output_weights)
    F > 0 || throw(ArgumentError("Hidden units must be positive"))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    V > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    weight_features == F || throw(DimensionMismatch("Output weight features must match hidden units"))
    length(output_bias) == V || throw(DimensionMismatch("Output bias length must match vocabulary size"))
    size(destination) == (V, B) || throw(DimensionMismatch("Invalid logits destination dimensions"))
    Base.require_one_based_indexing(destination, hidden_representations, output_weights, output_bias)

    kernel_require_no_alias(
        destination,
        (hidden_representations, output_weights, output_bias)
    )

    mul!(destination, output_weights, hidden_representations)

    for b in 1:B
        for v in 1:V
            destination[v, b] = destination[v, b] + output_bias[v]
        end
    end

    return nothing
end