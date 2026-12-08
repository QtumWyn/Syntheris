function _clip_tiny_factor!(
    gradients::Tuple,
    threshold::Float64,
    scale::Float64,
    root::Float64
)::Nothing
    threshold_fraction, threshold_exp = frexp(threshold)
    scale_fraction, scale_exp = frexp(scale)
    ratio = (threshold_fraction / scale_fraction) / root
    fraction, ratio_exp = frexp(ratio)
    exponent = threshold_exp - scale_exp + ratio_exp

    kernel_foreach(gradients) do gradient
        for i in eachindex(gradient)
            value = Float64(gradient[i]) * fraction
            gradient[i] = ldexp(value, exponent)
        end
    end
    return nothing
end

function clip_global_gradients!(
    gradients::Tuple,
    max_norm::Real
)::Float64
    threshold = Float64(max_norm)
    isfinite(threshold) && threshold > 0.0 || throw(
        ArgumentError("Maximum gradient norm must be positive and finite")
    )
    scale, sumsq = _gradient_norm_state(gradients)
    kernel_require_pairwise_no_alias(gradients)
    root = sqrt(sumsq)
    original_norm = scale * root

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # N = scale × √sumsq
    #
    # If N ≤ τ:
    #     Return N without modifying gradients.
    #
    # Otherwise:
    #     s = (τ / scale) / √sumsq
    #
    #     gₖᵢ ← s × gₖᵢ
    # =============================================

    # Return original_norm immediately if clipping is unnecessary.
    if original_norm <= threshold
        return original_norm
    end

    # Calculate the clipping multiplier using threshold, scale and root.
    multiplier = min((threshold / scale) / root, 1.0)

    # Exceptional path for extremely small or underflowed multipliers.
    if multiplier < floatmin(Float64)
        _clip_tiny_factor!(
            gradients,
            threshold,
            scale,
            root
        )
        return original_norm
    end

    # Scale every gradient element in place.
    kernel_foreach(gradients) do gradient
        for i in eachindex(gradient)
            # Apply multiplier here.
            gradient[i] *= multiplier
        end
    end
    return original_norm
end