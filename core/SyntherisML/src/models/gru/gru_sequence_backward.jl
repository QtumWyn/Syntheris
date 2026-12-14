function _gru_check_backward_history(
    ::Type{T},
    history,
    rows::Int,
    columns::Int
)::Nothing where {T<:AbstractFloat}
    history isa AbstractMatrix{T} || throw(ArgumentError("Invalid GRU history type"))
    Base.require_one_based_indexing(history)
    size(history) == (rows, columns) || throw(DimensionMismatch("Invalid GRU history dimensions"))
    kernel_all_finite(history) || throw(ArgumentError("Nonfinite GRU history"))
    return nothing
end


function _validate_gru_sequence_backward(
    inputs::AbstractMatrix{T},
    forward::NamedTuple,
    hidden_gradients::AbstractMatrix{T},
    parameters::NamedTuple
)::Tuple{Int,Int,Int} where {T<:AbstractFloat}
    keys(forward) == (
        :reset_gate_history,
        :update_gate_history,
        :candidate_hidden_history,
        :hidden_state_history
    ) || throw(ArgumentError("Invalid GRU forward history keys"))
    states = forward.hidden_state_history
    states isa AbstractMatrix{T} || throw(ArgumentError("Invalid hidden-state history type"))
    Base.require_one_based_indexing(states)
    size(states, 2) == size(inputs, 2) + 1 || throw(DimensionMismatch("Invalid hidden-state history length"))
    initial_hidden = @view states[:, 1]
    D, H, L = _validate_gru_sequence(inputs, initial_hidden, parameters)
    _gru_check_backward_history(T, states, H, L + 1)
    _gru_check_backward_history(T, forward.reset_gate_history, H, L)
    _gru_check_backward_history(T, forward.update_gate_history, H, L)
    _gru_check_backward_history(T, forward.candidate_hidden_history, H, L)
    _gru_check_backward_history(T, hidden_gradients, H, L)
    all(x -> zero(T) <= x <= one(T), forward.reset_gate_history) || throw(ArgumentError("Invalid reset gate history"))
    all(x -> zero(T) <= x <= one(T), forward.update_gate_history) ||
    throw(ArgumentError("Invalid update gate history"))
    all(x -> -one(T) <= x <= one(T), forward.candidate_hidden_history) ||
    throw(ArgumentError("Invalid candidate history"))
    return D, H, L
end


function gru_sequence_backward(
    inputs::AbstractMatrix{T},
    forward::NamedTuple,
    hidden_gradients::AbstractMatrix{T},
    parameters::NamedTuple
)::NamedTuple where {T<:AbstractFloat}
    D, H, L = _validate_gru_sequence_backward(inputs, forward, hidden_gradients, parameters)
    input_grads = Matrix{T}(undef, D, L)

    # Start with no gradient from future timesteps.
    carry = zeros(T, H)

    # Allocate zero-initialized accumulated gradients.
    # map() preserves the NamedTuple's parameter keys.
    parameter_grads = map(p -> zeros(T, size(p)), parameters)

    for t in L:-1:1
        # =========================================
        # STAGE 1: Retrieve the forward activations.
        # =========================================
        input = @view inputs[:, t]

        # Borrow previous_hidden, reset_gate, update_gate and candidate_hidden
        # from the appropriate history columns.
        previous_hidden = @view forward.hidden_state_history[:, t]
        reset_gate = @view forward.reset_gate_history[:, t]
        update_gate = @view forward.update_gate_history[:, t]
        candidate_hidden = @view forward.candidate_hidden_history[:, t]

        # =========================================
        # STAGE 2: Combine direct and recurrent
        #          hidden-state gradients.
        # =========================================
        # hidden_gradient = direct gradient + carry
        direct_gradient = @view hidden_gradients[:, t]
        hidden_gradient = direct_gradient + carry

        # =========================================
        # STAGE 3: Differentiate the GRU cell.
        # =========================================
        # Call our existing gru_cell_backward().
        cell_grads = gru_cell_backward(
            input,
            previous_hidden,
            reset_gate,
            update_gate,
            candidate_hidden,
            hidden_gradient,
            parameters
        )

        # =========================================
        # STAGE 4: Preserve the input gradient.
        # =========================================
        # Store the cell's input gradient
        # in input_grads[:, t].
        input_grads[:, t] .= cell_grads.input_grads

        # =========================================
        # STAGE 5: Accumulate parameter gradients.
        # =========================================
        # Add the cell's nine parameter gradient
        # arrays into our accumulated arrays.
        for (destination, source) in zip(values(parameter_grads), values(cell_grads.parameter_grads))
            destination .+= source
        end

        # =========================================
        # STAGE 6: Propagate the recurrent gradient.
        # =========================================
        # Replace carry with the cell's previous_hidden_grads.
        carry = cell_grads.previous_hidden_grads
    end
    initial_hidden_grads = carry
    _gru_backward_require_finite((input_grads, initial_hidden_grads, values(parameter_grads)...))
    return (; input_grads, initial_hidden_grads, parameter_grads)
end
