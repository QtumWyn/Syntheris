function scatter_context_embedding_gradients_layout!(
    destination::StridedMatrix{T},
    context_grads::StridedMatrix{T},
    contexts::AbstractMatrix{I},
    ::Val{DimensionFirst},
    ::Val{UseSIMD}
)::Nothing where {
    T<:AbstractFloat,
    I<:Integer,
    DimensionFirst,
    UseSIMD
}
    DimensionFirst isa Bool || throw(ArgumentError("DimensionFirst must be Boolean"))
    UseSIMD isa Bool || throw(ArgumentError("UseSIMD must be Boolean"))
    if DimensionFirst
        D, V = size(destination)
    else
        V, D = size(destination)
    end
    C, B = size(contexts)
    V > 0 || throw(ArgumentError("Vocabulary must be nonempty"))
    D > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    C > 0 || throw(ArgumentError("Context length must be positive"))
    B > 0 || throw(ArgumentError("Batch must be nonempty"))
    U = Base.Checked.checked_mul(C, D)
    size(context_grads) == (U, B) || throw(DimensionMismatch("Context gradients must have dimensions ($U, $B)"))
    Base.require_one_based_indexing(destination, context_grads, contexts)

    for token in contexts
        0 <= token < V || throw(ArgumentError("Invalid context token ID"))
    end
    kernel_require_no_alias(destination, (context_grads, contexts))

    # Reset all accumulated gradients.
    # This is part of the measured operation.
    fill!(destination, zero(T))

    if DimensionFirst
        if UseSIMD
            # Dimension-first, optimized
            @inbounds for b in 1:B
                for c in 1:C
                    token_row = Int(contexts[c, b]) + 1
                    offset = (c - 1) * D

                    @simd for d in 1:D
                         destination[d, token_row] += context_grads[offset + d, b]
                    end
                end
            end
        else
            # Dimension-first, ordinary loops
            for b in 1:B
                for c in 1:C
                    token_row = Int(contexts[c, b]) + 1
                    offset = (c - 1) * D

                    for d in 1:D
                        destination[d, token_row] += context_grads[offset + d, b]
                    end
                end
            end
        end
    else
        if UseSIMD
            # Token-first, optimized
            @inbounds for b in 1:B
                for c in 1:C
                    token_row = Int(contexts[c, b]) + 1
                    offset = (c - 1) * D

                    @simd for d in 1:D
                        destination[token_row, d] += context_grads[offset + d, b]
                    end
                end
            end
        else
            # Token-first, ordinary loops
            for b in 1:B
                for c in 1:C
                    token_row = Int(contexts[c, b]) + 1
                    offset = (c - 1) * D

                    for d in 1:D
                        destination[token_row, d] += context_grads[offset + d, b]
                    end
                end
            end
        end
    end
    return nothing
end
