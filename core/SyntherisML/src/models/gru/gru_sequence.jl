function _validate_gru_sequence(
    inputs::AbstractMatrix{T},
    initial_hidden::AbstractVector{T},
    parameters::NamedTuple
)::NTuple{3,Int} where {T<:AbstractFloat}
    Base.require_one_based_indexing(inputs, initial_hidden)
    L = size(inputs, 2)
    L > 0 || throw(ArgumentError("Sequence length must be positive"))
    first_input = @view inputs[:, 1]
    D, H = _validate_gru_cell(first_input, initial_hidden, parameters)
    kernel_all_finite(inputs) || throw(ArgumentError("Nonfinite GRU sequence input"))

    return D, H, L
end


function gru_sequence_forward(
    inputs::AbstractMatrix{T},
    initial_hidden::AbstractVector{T},
    parameters::NamedTuple
)::NamedTuple where {T<:AbstractFloat}
    D, H, L = _validate_gru_sequence(inputs, initial_hidden, parameters)
    reset_gate_history = Matrix{T}(undef, H, L)
    update_gate_history = Matrix{T}(undef, H, L)
    candidate_hidden_history = Matrix{T}(undef, H, L)
    hidden_state_history = Matrix{T}(undef, H, L + 1)
    # =============================================
    # INITIAL HIDDEN STATE
    # =============================================
    # Copy initial_hidden into column 1 of hidden_state_history.
    hidden_state_history[:, 1] .= initial_hidden

    # =============================================
    # RECURRENT SEQUENCE PROPAGATION
    # =============================================
    for t in 1:L
        # Create a view of input column t.
        input = @view inputs[:, t]

        # Create a view of hidden state column t. This represents h_(t-1).
        previous_hidden = @view hidden_state_history[:, t]

        # Call gru_cell_forward() using the current input and previous hidden state.
        (; reset_gate, update_gate, candidate_hidden, hidden) = gru_cell_forward(input, previous_hidden, parameters)

        # Copy the three returned activation vectors
        # into column t of their respective histories.
        reset_gate_history[:, t] .= reset_gate
        update_gate_history[:, t] .= update_gate
        candidate_hidden_history[:, t] .= candidate_hidden

        # Copy the returned hidden state into column t + 1 of hidden_state_history.
        hidden_state_history[:, t + 1] .= hidden
    end

    return (;
        reset_gate_history,
        update_gate_history,
        candidate_hidden_history,
        hidden_state_history
    )
end
