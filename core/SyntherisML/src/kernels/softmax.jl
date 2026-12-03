function kernel_all_finite(
    values::AbstractArray{T}
)::Bool where {T<:AbstractFloat}
    valid = true
    @inbounds @simd for i in eachindex(values)
        valid &= isfinite(values[i])
    end
    return valid
end

function fused_softmax_cross_entropy!(
    gradient_buffer::AbstractMatrix{T},
    logits::AbstractMatrix{T},
    targets::AbstractVector{I}
)::Float64 where {
    T<:AbstractFloat,
    I<:Integer
}
    V, B = size(logits)
    V > 0 || throw(ArgumentError("Vocabulary must be nonempty"))
    B > 0 || throw(ArgumentError("Batch must be nonempty"))
    size(gradient_buffer) == (V, B) || throw(DimensionMismatch("Gradient buffer must match logits"))
    length(targets) == B || throw(DimensionMismatch("Target count must match batch size"))
    all(t -> 0 <= t < V, targets) || throw(ArgumentError("Invalid target token ID"))
    Base.mightalias(gradient_buffer, logits) && throw(ArgumentError("Gradient buffer must not alias logits"))
    Base.require_one_based_indexing(gradient_buffer, logits, targets)
    kernel_all_finite(logits) || throw(ArgumentError("Logits must be finite"))

    total_loss = 0.0

    @inbounds for b in 1:B
        column_max = logits[1, b]
        column_offset = (b - 1) * V

        for v in 2:V
            column_max = max(logits[v, b], column_max)
        end

        column_sum = 0.0
        target_row = targets[b] + 1

        @simd for v in 1:V
            linear_index = column_offset + v
            shifted_exp = @inline exp(logits[linear_index] - column_max)
            gradient_buffer[linear_index] = shifted_exp
        end
        @simd for v in 1:V
            linear_index = column_offset + v
            column_sum += gradient_buffer[linear_index]
        end

        log_sum = @inline log(column_sum)
        loss = log_sum - (logits[target_row, b] - column_max)
        total_loss += loss

        inverse_sum = T(inv(column_sum))

        @simd for v in 1:V
            gradient_buffer[v, b] *= inverse_sum
        end
        gradient_buffer[target_row, b] -= one(T)
  end
  return total_loss / B
end
