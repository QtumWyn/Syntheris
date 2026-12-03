function build_context_windows(
    tokens::AbstractVector{I},
    context_length::Integer
)::Tuple{Matrix{I},Vector{I}} where {I<:Integer}
    N = length(tokens)
    C = context_length
    M = N - C
    C > 0 || throw(ArgumentError("Context length must be positive"))
    N > C || throw(ArgumentError("Number of tokens must be greater than context length"))

    contexts = Matrix{I}(undef, C, M)
    targets = Vector{I}(undef, M)

    for j in 1:M
        @views contexts[:, j] .= tokens[j:(j + C - 1)]
        targets[j] = tokens[j + C]
    end
    return (contexts, targets)
end