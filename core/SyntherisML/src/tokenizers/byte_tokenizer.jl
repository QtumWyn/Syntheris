const BYTE_VOCAB_SIZE = 256

@inline function byte_vocab_size()::Int
    return BYTE_VOCAB_SIZE
end

function byte_encode(text::AbstractString)::Vector{UInt8}
    utf8 = String(text)
    isvalid(utf8) || throw(ArgumentError("Input text must be valid UTF-8"))

    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # UTF-8 text → sequence of unsigned bytes
    #
    # tᵢ ∈ [0, 255]
    # =============================================

    # Extract the UTF-8 code units and materialize them into a Vector{UInt8}.
    bytes = codeunits(utf8)
    return collect(bytes)
end

function byte_decode(tokens::AbstractVector{UInt8})::String
    # =============================================
    # COMPUTATIONAL CORE
    # =============================================
    #
    # Sequence of unsigned bytes → UTF-8 text
    # =============================================

    # Materialize an independent copy of the token vector.
    independent = collect(tokens)

    # Construct a String from that copy.
    text = String(independent)

    isvalid(text) || throw(ArgumentError("Token sequence is not valid UTF-8"))
    return text
end