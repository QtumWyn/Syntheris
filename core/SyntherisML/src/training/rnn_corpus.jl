function rnn_corpus_sequence_count(
    token_count::Int,
    sequence_length::Int
)::Int
    token_count >= 0 || throw(ArgumentError("Token count cannot be negative"))
    sequence_length > 0 || throw(ArgumentError("Sequence length must be positive"))
    token_count <= 1 && return 0

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # K = ⌊(N - 1) / L⌋
    #
    # =============================================

    # Return the number of complete sequences.
    return (token_count - 1) ÷ sequence_length
end

function rnn_corpus_sequence(
    corpus::AbstractVector{I},
    sequence_length::Int,
    sequence_index::Int
)::NamedTuple where {I<:Integer}
    Base.require_one_based_indexing(corpus)
    count = rnn_corpus_sequence_count(length(corpus), sequence_length)
    1 <= sequence_index <= count || throw(ArgumentError("Sequence index outside corpus"))

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # sₖ = (k - 1)L + 1
    #
    # eₖ = sₖ + L - 1
    #
    # tokens  = C[sₖ:eₖ]
    # targets = C[sₖ+1:eₖ+1]
    #
    # =============================================

    # Calculate the first input index.
    start_index = ((sequence_index - 1) * sequence_length) + 1

    # Calculate the last input index.
    end_index = start_index + sequence_length - 1

    # Create a view of the input tokens.
    tokens = @view corpus[start_index:end_index]

    # Create a view of the shifted targets.
    targets = @view corpus[(start_index + 1):(end_index + 1)]
    return (; tokens, targets)
end