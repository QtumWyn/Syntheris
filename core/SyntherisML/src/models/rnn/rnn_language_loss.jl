function _validate_rnn_language_loss(
    logits::AbstractMatrix{T},
    targets::AbstractVector{I}
)::NTuple{2, Int} where {
    T<:AbstractFloat,
    I<:Integer
}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported model precision"))
    Base.require_one_based_indexing(logits, targets)
    V, L = size(logits)
    V > 0 || throw(ArgumentError("Vocabulary must be nonempty"))
    L > 0 || throw(ArgumentError("Sequence must be nonempty"))
    length(targets) == L || throw(DimensionMismatch("Invalid target sequence length"))
    kernel_all_finite(logits) || throw(ArgumentError("Logits must be finite"))

    for target in targets
        0 <= target < V || throw(ArgumentError("Target token outside vocabulary"))
    end
    return V, L
end

function rnn_language_loss(
    logits::AbstractMatrix{T},
    targets::AbstractVector{I}
)::Float64 where {
    T<:AbstractFloat,
    I<:Integer
}
    V, L = _validate_rnn_language_loss(logits, targets)
    total_loss = 0.0
    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # mₜ = maxᵥ(zᵥₜ)
    #
    # Sₜ = Σᵥ exp(zᵥₜ - mₜ)
    #
    # ℓₜ = ln(Sₜ) + (mₜ - zᵧₜ)
    #
    # ℒ = (1/L) Σₜ ℓₜ
    # =============================================

    for timestep in 1:L
        column = @view logits[:, timestep]
        max_logit = Float64(maximum(column))
        sum_exp = 0.0
        for v in 1:V
            # Calculate exp(zᵥₜ - mₜ) and accumulate into sum_exp.
            sum_exp += exp(Float64(logits[v, timestep]) - max_logit)
        end

        target_row = Int(targets[timestep]) + 1
        target_logit = Float64(logits[target_row, timestep])

        # Calculate the timestep loss using sum_exp, max_logit and target_logit.
        timestep_loss = log(sum_exp) + (max_logit - target_logit)

        # Accumulate the timestep loss into total_loss.
        total_loss += timestep_loss
    end
    # Return the mean sequence loss.
    return total_loss / L
end

function rnn_language_loss!(
    logit_grads::StridedMatrix{T},
    logits::AbstractMatrix{T},
    targets::AbstractVector{I}
)::Float64 where {
    T<:AbstractFloat,
    I<:Integer
}
    V, L = _validate_rnn_language_loss(logits, targets)
    Base.require_one_based_indexing(logit_grads)
    size(logit_grads) == (V, L) || throw(DimensionMismatch("Invalid logit gradient dimensions"))
    kernel_require_no_alias(logit_grads, logits)
    kernel_require_no_alias(logit_grads, targets)

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # G ← Softmax(Z) - Y
    #
    # G ← G / L
    # =============================================

    # Call fused_softmax_cross_entropy!(). Store the returned mean loss.
    loss = fused_softmax_cross_entropy!(logit_grads, logits, targets)

    # Calculate the reciprocal of the sequence length using Float64.
    reciprocal = 1.0 / L

    @inbounds @simd for i in eachindex(logit_grads)
        # Normalize each gradient element using the reciprocal.
        logit_grads[i] *= reciprocal
    end
    return loss
end