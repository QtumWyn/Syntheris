function context_hidden_parameter_gradients(
    batch_embeddings::AbstractMatrix{T},
    hidden_weights::AbstractMatrix{T},
    hidden_deltas::AbstractMatrix{T}
)::NamedTuple where {T<:AbstractFloat}
    U, B = size(batch_embeddings)
    F, weight_features = size(hidden_weights)
    delta_units, delta_batch = size(hidden_deltas)
    U > 0 || throw(ArgumentError("Input feature count must be positive"))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    F > 0 || throw(ArgumentError("Hidden neuron count must be positive"))
    weight_features == U || throw(DimensionMismatch("Expected $U hidden weight columns, received $weight_features"))
    delta_units == F || throw(DimensionMismatch("Expected $F hidden gradient rows, received $delta_units"))
    delta_batch == B || throw(DimensionMismatch("Expected $B hidden gradient columns, received $delta_batch"))

    # Calculate weight_grads (F × U).
    # ∇W₁ = ΔA * Hᵀ
    weight_grads = hidden_deltas * batch_embeddings'

    # Calculate bias_grads (F). Sum ΔA across the batch.
    bias_grads = vec(sum(hidden_deltas; dims=2))

    # Calculate context_grads (U × B).
    # ∇H = W₁ᵀ * ΔA
    context_grads = hidden_weights' * hidden_deltas
    return (; weight_grads, bias_grads, context_grads)
end

function context_hidden_parameter_gradients!(
    weight_destination::AbstractMatrix{T},
    bias_destination::AbstractVector{T},
    context_destination::AbstractMatrix{T},
    context_features::AbstractMatrix{T},
    hidden_weights::AbstractMatrix{T},
    hidden_grads::AbstractMatrix{T}
)::Nothing where {T<:AbstractFloat}
    U, B = size(context_features)
    F, weight_features = size(hidden_weights)
    U > 0 || throw(ArgumentError("Input features must be positive"))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    F > 0 || throw(ArgumentError("Hidden units must be positive"))
    weight_features == U || throw(DimensionMismatch("Hidden weight input features must match context features"))
    size(hidden_grads) == (F, B) || throw(DimensionMismatch("Invalid hidden gradient dimensions"))
    size(weight_destination) == (F, U) || throw(DimensionMismatch("Invalid hidden weight gradient destination"))
    length(bias_destination) == F || throw(DimensionMismatch("Invalid hidden bias gradient destination"))
    size(context_destination) == (U, B) || throw(DimensionMismatch("Invalid context gradient destination"))
    Base.require_one_based_indexing(
        weight_destination,
        bias_destination,
        context_destination,
        context_features,
        hidden_weights,
        hidden_grads
    )

    destinations = (weight_destination, bias_destination, context_destination)
    sources = (context_features, hidden_weights, hidden_grads)
    kernel_require_no_alias_between(destinations, sources)
    kernel_require_pairwise_no_alias(destinations)

    # Calculate hidden weight gradients using mul!.
    mul!(weight_destination, hidden_grads, context_features')

    fill!(bias_destination, zero(T))

    for b in 1:B
        for f in 1:F
            bias_destination[f] += hidden_grads[f, b]
        end
    end

    mul!(context_destination, hidden_weights', hidden_grads)

    return nothing
end