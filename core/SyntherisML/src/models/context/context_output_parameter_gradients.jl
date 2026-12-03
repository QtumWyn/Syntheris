function context_output_parameter_gradients!(
    weight_destination::AbstractMatrix{T},
    bias_destination::AbstractVector{T},
    hidden_representations::AbstractMatrix{T},
    logit_grads::AbstractMatrix{T}
)::Nothing where {T<:AbstractFloat}
    F, B = size(hidden_representations)
    V, gradient_batch = size(logit_grads)
    F > 0 || throw(ArgumentError("Hidden units must be positive"))
    B > 0 || throw(ArgumentError("Batch size must be positive"))
    V > 0 || throw(ArgumentError("Vocabulary size must be positive"))
    gradient_batch == B ||
    throw(DimensionMismatch("Logit gradient batch size must match hidden representations"))
    size(weight_destination) == (V, F) || throw(DimensionMismatch("Invalid output weight gradient destination"))
    length(bias_destination) == V || throw(DimensionMismatch("Invalid output bias gradient destination"))
    Base.require_one_based_indexing(weight_destination, bias_destination, hidden_representations, logit_grads)

    destinations = (weight_destination, bias_destination)
    sources = (hidden_representations, logit_grads)
    kernel_require_no_alias_between(destinations, sources)
    kernel_require_pairwise_no_alias(destinations)

    inverse_batch = inv(T(B))

    # Calculate output weight gradients directly into weight_destination.
    mul!(weight_destination, logit_grads, hidden_representations', inverse_batch, zero(T))

    # Reset bias_destination.
    fill!(bias_destination, zero(T))

    # Accumulate logit gradients across batch columns.
    for b in 1:B
        for v in 1:V
            bias_destination[v] += logit_grads[v, b]
        end
    end

    # Normalize the bias gradients by batch size.
    for v in 1:V
        bias_destination[v] *= inverse_batch
    end

    return nothing
end