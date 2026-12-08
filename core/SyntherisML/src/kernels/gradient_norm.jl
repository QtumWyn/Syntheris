function _gradient_lassq(
    values::AbstractArray{T},
    scale::Float64,
    sumsq::Float64
)::Tuple{Float64, Float64} where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("Unsupported gradient precision"))
    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # x = |gᵢ|
    #
    # If x == 0:
    #     Skip
    #
    # If x > scale:
    #     sumsq = 1 + sumsq * (scale / x)²
    #     scale = x
    #
    # Otherwise:
    #     sumsq = sumsq + (x / scale)²
    # =============================================

    for value in values
        # Convert value to Float64 and obtain its absolute magnitude.
        abs_magnitude = abs(Float64(value))

        # Reject nonfinite values using ArgumentError.
        !isfinite(abs_magnitude) && throw(ArgumentError("Gradient value must be finite"))
        iszero(abs_magnitude) && continue

        # Update scale and sumsq according to the equations above.
        if abs_magnitude > scale
            sumsq = 1 + sumsq * (scale / abs_magnitude)^2
            scale = abs_magnitude
        else
            sumsq += (abs_magnitude / scale)^2
        end
    end
    return scale, sumsq
end

@inline function _gradient_lassq(
    ::Tuple{},
    scale::Float64,
    sumsq::Float64
)::Tuple{Float64, Float64}
    return scale, sumsq
end

@inline function _gradient_lassq(
    gradients::Tuple,
    scale::Float64,
    sumsq::Float64
)::Tuple{Float64, Float64}
    scale, sumsq = _gradient_lassq(
        first(gradients),
        scale,
        sumsq
    )

    return _gradient_lassq(
        Base.tail(gradients),
        scale,
        sumsq
    )
end

function global_gradient_norm(gradients::Tuple)::Float64
    scale, sumsq = _gradient_norm_state(gradients)
    return scale * sqrt(sumsq)
end

function _gradient_squared_sum(
    values::AbstractArray{Float32}
)::Float64
    sum_squared = 0.0
    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # S = Σ Float64(gᵢ)²
    # =============================================
    @inbounds @simd for i in eachindex(values)
        sum_squared += Float64(values[i])^2
    end
    return sum_squared
end

@inline function _gradient_squared_sum(
    ::Tuple{}
)::Float64
    return 0.0
end

@inline function _gradient_squared_sum(
    gradients::Tuple
)::Float64
    current = _gradient_squared_sum(first(gradients))
    remaining = _gradient_squared_sum(Base.tail(gradients))
    return current + remaining
end

@inline function _gradient_norm_state(
    gradients::Tuple
)::Tuple{Float64, Float64}

    return _gradient_lassq(
        gradients,
        0.0,
        1.0
    )
end

@inline function _gradient_norm_state(
    gradients::Tuple{Vararg{AbstractArray{Float32}}}
)::Tuple{Float64, Float64}
    sum_squared = _gradient_squared_sum(gradients)
    isfinite(sum_squared) || throw(ArgumentError("Gradient values must be finite"))

    # Calculate the norm from sum_squared.
    gradient_norm =  sqrt(sum_squared)

    # Return a compatible norm representation.
    return gradient_norm, 1.0
end