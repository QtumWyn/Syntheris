function context_update!(
    embeddings::AbstractMatrix{T},
    hidden_weights::AbstractMatrix{T},
    hidden_bias::AbstractVector{T},
    output_weights::AbstractMatrix{T},
    output_bias::AbstractVector{T},
    grads::NamedTuple,
    learning_rate::Real
)::Nothing where {T<:AbstractFloat}
    η = T(learning_rate)
    isfinite(η) && η > zero(T) || throw(ArgumentError("Learning rate must be positive and finite"))
    parameter_groups = (
        (:embedding_grads, embeddings),
        (:hidden_weight_grads, hidden_weights),
        (:hidden_bias_grads, hidden_bias),
        (:output_weight_grads, output_weights),
        (:output_bias_grads, output_bias)
    )

    kernel_foreach(parameter_groups) do entry
        name, parameter = entry
        hasproperty(grads, name) || throw(ArgumentError("Missing gradient field: $name"))
        gradient = getproperty(grads, name)
        gradient isa AbstractArray{T} || throw(ArgumentError("Gradient $name must have element type $T"))
        size(parameter) == size(gradient) || throw(DimensionMismatch("Gradient $name has incorrect dimensions"))
        all(isfinite, gradient) || throw(ArgumentError("Gradient $name contains nonfinite values"))
    end

    embeddings .-= η .* grads.embedding_grads
    hidden_weights .-= η .* grads.hidden_weight_grads
    hidden_bias .-= η .* grads.hidden_bias_grads
    output_weights .-= η .* grads.output_weight_grads
    output_bias .-= η .*  grads.output_bias_grads
    return nothing
end
