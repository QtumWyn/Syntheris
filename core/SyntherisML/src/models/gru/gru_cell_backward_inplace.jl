@inline function _gru_validate_gradient_buffers(::Type{T}, ::Tuple{}, ::Tuple{})::Nothing where {T<:AbstractFloat}
    return nothing
end

@inline function _gru_validate_gradient_buffers(
    ::Type{T},
    gradients::Tuple,
    parameters::Tuple
)::Nothing where {T<:AbstractFloat}
    gradient = first(gradients)
    parameter = first(parameters)
    gradient isa Array{T} || throw(ArgumentError("Invalid GRU parameter gradient type"))
    size(gradient) == size(parameter) || throw(DimensionMismatch("Invalid GRU parameter gradient shape"))
    _gru_validate_gradient_buffers(T, Base.tail(gradients), Base.tail(parameters))
    return nothing
end


@inline function _gru_backward_buffers(workspace::GRUCellBackwardWorkspace)
    return (
        workspace.reset_delta,
        workspace.update_delta,
        workspace.candidate_delta,
        workspace.reset_hidden,
        workspace.reset_hidden_grads,
        workspace.input_grads,
        workspace.previous_hidden_grads,
        values(workspace.parameter_grads)...
    )
end

function _validate_gru_cell_backward_workspace(
    workspace::GRUCellBackwardWorkspace{T},
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    reset_gate::AbstractVector{T},
    update_gate::AbstractVector{T},
    candidate_hidden::AbstractVector{T},
    hidden_gradient::AbstractVector{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    D, H = _validate_gru_cell_backward(
        input,
        previous_hidden,
        reset_gate,
        update_gate,
        candidate_hidden,
        hidden_gradient,
        parameters
    )

    workspace.input_dim == D || throw(DimensionMismatch("Invalid backward input dimension"))
    workspace.hidden_dim == H || throw(DimensionMismatch("Invalid backward hidden dimension"))
    length(workspace.input_grads) == D || throw(DimensionMismatch("Invalid input gradient buffer"))
    for buffer in (
        workspace.reset_delta,
        workspace.update_delta,
        workspace.candidate_delta,
        workspace.reset_hidden,
        workspace.reset_hidden_grads,
        workspace.previous_hidden_grads
    )
        length(buffer) == H || throw(DimensionMismatch("Invalid GRU backward buffer"))
    end
    keys(workspace.parameter_grads) == keys(parameters) || throw(ArgumentError("Invalid parameter gradient keys"))
    _gru_validate_gradient_buffers(T, values(workspace.parameter_grads), values(parameters))
    buffers = _gru_backward_buffers(workspace)
    kernel_require_pairwise_no_alias(buffers)
    kernel_require_no_alias_between(
        buffers,
        (
            input,
            previous_hidden,
            reset_gate,
            update_gate,
            candidate_hidden,
            hidden_gradient,
            values(parameters)...
        )
    )
    return nothing
end

@inline function _gru_backward_require_finite(::Tuple{})::Nothing
    return nothing
end

@inline function _gru_backward_require_finite(buffers::Tuple)::Nothing
    kernel_all_finite(first(buffers)) || throw(ArgumentError("Nonfinite GRU gradient"))
    _gru_backward_require_finite(Base.tail(buffers))
    return nothing
end


@inline function _gru_outer_product_prevalidated!(
    destination::Matrix{T},
    a::AbstractVector{T},
    b::AbstractVector{T}
)::Nothing where {T<:AbstractFloat}
    # Preconditions:
    # size(destination) == (length(a), length(b))
    # One-based indexing and no destination aliasing.
    for j in axes(destination, 2)
        for i in axes(destination, 1)
            destination[i, j] = a[i] * b[j]
        end
    end
    return nothing
end

function gru_cell_backward!(
    workspace::GRUCellBackwardWorkspace{T},
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    reset_gate::AbstractVector{T},
    update_gate::AbstractVector{T},
    candidate_hidden::AbstractVector{T},
    hidden_gradient::AbstractVector{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    _validate_gru_cell_backward_workspace(
        workspace,
        input,
        previous_hidden,
        reset_gate,
        update_gate,
        candidate_hidden,
        hidden_gradient,
        parameters
    )
    _gru_cell_backward_prevalidated!(
        workspace,
        input,
        previous_hidden,
        reset_gate,
        update_gate,
        candidate_hidden,
        hidden_gradient,
        parameters
    )
    return nothing
end


function _gru_cell_backward_prevalidated!(
    workspace::GRUCellBackwardWorkspace{T},
    input::AbstractVector{T},
    previous_hidden::AbstractVector{T},
    reset_gate::AbstractVector{T},
    update_gate::AbstractVector{T},
    candidate_hidden::AbstractVector{T},
    hidden_gradient::AbstractVector{T},
    parameters::NamedTuple
)::Nothing where {T<:AbstractFloat}
    # Caller must satisfy all validation preconditions.
    reset_delta = workspace.reset_delta
    update_delta = workspace.update_delta
    candidate_delta = workspace.candidate_delta
    reset_hidden = workspace.reset_hidden
    reset_hidden_grads = workspace.reset_hidden_grads
    input_grads = workspace.input_grads
    previous_hidden_grads = workspace.previous_hidden_grads
    grads = workspace.parameter_grads

    # =============================================
    # STAGE 1: CANDIDATE DELTA
    # =============================================
    # δc = g ⊙ (1 - z) ⊙ (1 - c²)
    candidate_delta .= hidden_gradient .* (one(T) .- update_gate) .* (one(T) .- candidate_hidden.^2)

    # =============================================
    # STAGE 2: UPDATE DELTA
    # =============================================
    # δz = g ⊙ (h_prev - c) ⊙ z ⊙ (1 - z)
    update_delta .= hidden_gradient .* (previous_hidden .- candidate_hidden) .* update_gate .* (one(T) .- update_gate)

    # =============================================
    # STAGE 3: RESET STATE AND DELTA
    # =============================================
    # q  = r ⊙ h_prev
    # gq = U_cᵀ δc
    # δr = gq ⊙ h_prev ⊙ r ⊙ (1 - r)
    reset_hidden .= reset_gate .* previous_hidden
    mul!(reset_hidden_grads, parameters.candidate_recurrent_weights', candidate_delta)
    reset_delta .= reset_hidden_grads .* previous_hidden .* reset_gate .* (one(T) .- reset_gate)

    # =============================================
    # STAGE 4: INPUT GRADIENT
    # =============================================
    # gx = W_rᵀ δr + W_zᵀ δz + W_cᵀ δc
    # Initialize with the reset input contribution.
    # Accumulate the update contribution.
    # Accumulate the candidate contribution.
    mul!(input_grads, parameters.reset_input_weights', reset_delta)
    mul!(input_grads, parameters.update_input_weights', update_delta, one(T), one(T))
    mul!(input_grads, parameters.candidate_input_weights', candidate_delta, one(T), one(T))

    # =============================================
    # STAGE 5: PREVIOUS HIDDEN GRADIENT
    # =============================================
    # gprev = g ⊙ z + gq ⊙ r
    #       + U_rᵀ δr + U_zᵀ δz
    # Initialize the two elementwise contributions.
    # Accumulate both recurrent matrix contributions.
    previous_hidden_grads .= hidden_gradient .* update_gate .+ reset_hidden_grads .* reset_gate
    mul!(previous_hidden_grads, parameters.reset_recurrent_weights', reset_delta, one(T), one(T))
    mul!(previous_hidden_grads, parameters.update_recurrent_weights', update_delta, one(T), one(T))

    # =============================================
    # STAGE 6: PARAMETER GRADIENTS
    # =============================================
    # Use _gru_outer_product_prevalidated!()
    # to initialize all six matrix gradients.
    #
    # Copy each preactivation delta into its
    # corresponding bias gradient buffer.
    _gru_outer_product_prevalidated!(
        grads.reset_input_weights,
        reset_delta,
        input
    )
    _gru_outer_product_prevalidated!(
        grads.reset_recurrent_weights,
        reset_delta,
        previous_hidden
    )
    copyto!(grads.reset_bias, reset_delta),

    _gru_outer_product_prevalidated!(
        grads.update_input_weights,
        update_delta,
        input
    )
    _gru_outer_product_prevalidated!(
        grads.update_recurrent_weights,
        update_delta,
        previous_hidden
    )
    copyto!(grads.update_bias, update_delta),

    _gru_outer_product_prevalidated!(
        grads.candidate_input_weights,
        candidate_delta,
        input
    )
    _gru_outer_product_prevalidated!(
        grads.candidate_recurrent_weights,
        candidate_delta,
        reset_hidden
    )
    copyto!(grads.candidate_bias, candidate_delta)

    # =============================================
    # OUTPUT VALIDATION
    # =============================================
    _gru_backward_require_finite((input_grads, previous_hidden_grads, values(grads)...))
    return nothing
end
