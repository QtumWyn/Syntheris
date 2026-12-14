struct GRUGenerationWorkspace{T<:AbstractFloat}
    cell_workspace::GRUCellWorkspace{T}
    previous_hidden::Vector{T}
    logits::Vector{T}
    probabilities::Vector{Float64}
    selected_rows::Vector{Int}
end


function GRUGenerationWorkspace(
::Type{T},
V::Int,
D::Int,
H::Int
)::GRUGenerationWorkspace{T} where {T<:AbstractFloat}

    T in (Float32, Float64) ||
    throw(ArgumentError("Unsupported inference precision"))

    V > 0 && D > 0 && H > 0 ||
    throw(ArgumentError("Invalid inference dimensions"))

    cell_workspace = GRUCellWorkspace(T, D, H)

    previous_hidden = Vector{T}(undef, H)

    logits = Vector{T}(undef, V)

    probabilities = Vector{Float64}(undef, V)

    selected_rows = Vector{Int}(undef, V)

    return GRUGenerationWorkspace{T}(
        cell_workspace,
        previous_hidden,
        logits,
        probabilities,
        selected_rows
    )
end


@inline function workspace_buffer_bytes(
workspace::GRUGenerationWorkspace
)::Int

    return (
    workspace_buffer_bytes(workspace.cell_workspace) +
    sizeof(workspace.previous_hidden) +
    sizeof(workspace.logits) +
    sizeof(workspace.probabilities) +
    sizeof(workspace.selected_rows)
    )
end


# =============================================
# DETERMINISTIC TOP-K SELECTION
# =============================================

function _gru_select_top_rows!(
rows::Vector{Int},
logits::AbstractVector{T},
k::Int
)::Nothing where {T<:AbstractFloat}

    V = length(logits)

    length(rows) == V ||
    throw(DimensionMismatch("Invalid sampling row buffer"))

    1 <= k <= V ||
    throw(ArgumentError("Invalid top-k value"))

    Base.require_one_based_indexing(logits)

    # =============================================
    # STAGE 1: INITIALIZE VOCABULARY INDICES
    # =============================================

    @inbounds for i in eachindex(rows)
        rows[i] = i
    end

    # =============================================
    # STAGE 2: PARTIAL SELECTION
    #
    # Descending logit order.
    # Equal logits favor the smaller row index.
    # =============================================

    @inbounds for i in 1:k

        best = i

        for j in (i + 1):V

            candidate_row = rows[j]
            best_row = rows[best]

            candidate_logit = logits[candidate_row]
            best_logit = logits[best_row]

            if candidate_logit > best_logit ||
            (
            candidate_logit == best_logit &&
            candidate_row < best_row
            )

                best = j

            end

        end

        rows[i], rows[best] = rows[best], rows[i]

    end

    return nothing
end


# =============================================
# TEMPERATURE AND TOP-K SAMPLING
# =============================================

function _gru_sample_row!(
rng::AbstractRNG,
workspace::GRUGenerationWorkspace,
temperature::Float64,
top_k::Int
)::Int

    logits = workspace.logits
    probabilities = workspace.probabilities
    rows = workspace.selected_rows

    # Unrestricted vocabulary sampling and greedy
    # decoding reuse the existing RNN implementation.

    if temperature == 0.0 ||
    top_k == length(logits)

        return _rnn_sample_row!(
            rng,
            logits,
            probabilities,
            temperature
        )

    end

    _gru_select_top_rows!(
        rows,
        logits,
        top_k
    )

    top_k == 1 && return rows[1]

    largest = Float64(logits[rows[1]])

    total = 0.0

    # =============================================
    # STAGE 1: STABLE EXPONENTIAL WEIGHTS
    # =============================================

    @inbounds for i in 1:top_k

        row = rows[i]

        weight = exp(
            (Float64(logits[row]) - largest) /
            temperature
        )

        probabilities[i] = weight

        total += weight

    end

    # =============================================
    # STAGE 2: WEIGHTED RANDOM SAMPLING
    # =============================================

    draw = rand(rng, Float64) * total

    cumulative = 0.0

    last_positive = rows[1]

    @inbounds for i in 1:top_k

        weight = probabilities[i]

        if weight > 0.0

            last_positive = rows[i]

            cumulative += weight

            if draw < cumulative
                return rows[i]
            end

        end

    end

    # Defensive floating-point rounding fallback.

    return last_positive
end


# =============================================
# SINGLE-BYTE RECURRENT ADVANCEMENT
# =============================================

@inline function _gru_advance_byte!(
workspace::GRUGenerationWorkspace{T},
parameters::NamedTuple,
token::UInt8
)::Nothing where {T<:AbstractFloat}

    # Zero-based byte ID to one-based embedding column.

    row = Int(token) + 1

    embedding = @view parameters.embeddings[:, row]

    # Advance the recurrent state.

    _gru_cell_forward_prevalidated!(
        workspace.cell_workspace,
        embedding,
        workspace.previous_hidden,
        parameters.gru
    )

    # Preserve the newly computed hidden state.

    copyto!(
        workspace.previous_hidden,
        workspace.cell_workspace.hidden
    )

    return nothing
end


# =============================================
# GENERATION VALIDATION
# =============================================

function _validate_gru_generation(
destination::AbstractVector{UInt8},
workspace::GRUGenerationWorkspace{T},
parameters::NamedTuple,
prompt::AbstractVector{UInt8},
initial_hidden::AbstractVector{T}
)::Int where {T<:AbstractFloat}

    Base.require_one_based_indexing(destination)

    isempty(prompt) &&
    throw(ArgumentError("A nonempty prompt is required"))

    V, D, H, _ = _validate_gru_language_forward(
        parameters,
        prompt,
        initial_hidden
    )

    V == 256 ||
    throw(ArgumentError(
        "Byte generation requires vocabulary 256"
    ))

    cell = workspace.cell_workspace

    (
    cell.input_dim == D &&
    cell.hidden_dim == H
    ) || throw(DimensionMismatch(
        "Invalid cell workspace"
    ))

    cell_buffers = (
    cell.reset_gate,
    cell.update_gate,
    cell.reset_hidden,
    cell.candidate_hidden,
    cell.hidden
    )

    for buffer in cell_buffers

        length(buffer) == H ||
        throw(DimensionMismatch(
            "Invalid cell buffer"
        ))

    end

    length(workspace.previous_hidden) == H ||
    throw(DimensionMismatch("Invalid hidden buffer"))

    length(workspace.logits) == V ||
    throw(DimensionMismatch("Invalid vocabulary logits"))

    length(workspace.probabilities) == V ||
    throw(DimensionMismatch("Invalid probability buffer"))

    length(workspace.selected_rows) == V ||
    throw(DimensionMismatch("Invalid sampling index buffer"))

    # All mutable generation buffers must be independent.

    buffers = (
    destination,
    cell_buffers...,
    workspace.previous_hidden,
    workspace.logits,
    workspace.probabilities,
    workspace.selected_rows
    )

    parameter_buffers =
    _gru_language_parameter_arrays(parameters)

    kernel_require_pairwise_no_alias(buffers)

    # Keep the validation groups separate to reduce
    # compiler specialization and allocation pressure.

    kernel_require_no_alias_between(
        buffers,
        parameter_buffers
    )

    kernel_require_no_alias_between(
        buffers,
        (prompt, initial_hidden)
    )

    return V
end


# =============================================
# AUTOREGRESSIVE GENERATION
# =============================================

"""
Generate exactly length(destination) continuation bytes.

The complete prompt is consumed once. Subsequent bytes
are generated using the carried recurrent state.

Temperature zero performs deterministic greedy decoding.

The model parameters, prompt, and supplied initial hidden
state remain read-only.

Generated bytes are not guaranteed to constitute valid
UTF-8 text.
"""
function gru_generate_bytes!(
destination::AbstractVector{UInt8},
workspace::GRUGenerationWorkspace{T},
parameters::NamedTuple,
prompt::AbstractVector{UInt8},
initial_hidden::AbstractVector{T};
rng::AbstractRNG,
temperature::Real = 1.0,
top_k::Int = 256
)::Nothing where {T<:AbstractFloat}

    temp = Float64(temperature)

    isfinite(temp) && temp >= 0.0 ||
    throw(ArgumentError("Invalid temperature"))

    V = _validate_gru_generation(
        destination,
        workspace,
        parameters,
        prompt,
        initial_hidden
    )

    1 <= top_k <= V ||
    throw(ArgumentError("Invalid top-k value"))

    isempty(destination) && return nothing

    # =============================================
    # PHASE 1: INITIALIZE RECURRENT STATE
    # =============================================

    copyto!(
        workspace.previous_hidden,
        initial_hidden
    )

    # =============================================
    # PHASE 2: CONSUME PROMPT
    # =============================================

    for token in prompt

        _gru_advance_byte!(
            workspace,
            parameters,
            token
        )

    end

    # =============================================
    # PHASE 3: AUTOREGRESSIVE GENERATION
    # =============================================

    for i in eachindex(destination)

        # Project recurrent state into vocabulary space.

        mul!(
            workspace.logits,
            parameters.output_weights,
            workspace.previous_hidden
        )

        workspace.logits .+= parameters.output_bias

        kernel_all_finite(workspace.logits) ||
        throw(ArgumentError(
            "Nonfinite generation logits"
        ))

        # Sample the next vocabulary row.

        row = _gru_sample_row!(
            rng,
            workspace,
            temp,
            top_k
        )

        # Convert vocabulary row to byte token.

        token = UInt8(row - 1)

        destination[i] = token

        # The final generated byte does not require
        # another recurrent computation.

        if i != lastindex(destination)

            _gru_advance_byte!(
                workspace,
                parameters,
                token
            )

        end

    end

    return nothing
end


# =============================================
# ALLOCATING CONVENIENCE INTERFACE
# =============================================

function gru_generate_bytes(
    parameters::NamedTuple,
    prompt::AbstractVector{UInt8},
    initial_hidden::AbstractVector{T},
    new_bytes::Int;
    rng::AbstractRNG,
    temperature::Real = 1.0,
    top_k::Int = 256
)::Vector{UInt8} where {T<:AbstractFloat}

    new_bytes >= 0 ||
    throw(ArgumentError(
        "Continuation length cannot be negative"
    ))

    V, D, H, _ = _validate_gru_language_forward(
        parameters,
        prompt,
        initial_hidden
    )

    workspace = GRUGenerationWorkspace(T, V, D, H)

    destination = Vector{UInt8}(undef, new_bytes)

    gru_generate_bytes!(
        destination,
        workspace,
        parameters,
        prompt,
        initial_hidden;
        rng=rng,
        temperature=temperature,
        top_k=top_k
    )

    return destination
end