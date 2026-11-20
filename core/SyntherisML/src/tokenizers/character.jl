function build_vocabulary(text)
    vocabulary = Dict{Char, Int}()

    distinct = unique(text)
    ordered = sort(distinct)

    for (index, char) in enumerate(ordered)
        vocabulary[char] = index - 1
    end

    return vocabulary
end

function encode(text, vocabulary)
    tokens = Int[]

    for char in text
        value = vocabulary[char]
        push!(tokens, value)
    end
    return tokens
end

function decode(tokens, vocabulary)
    reversed_vocabulary = Dict{Int, Char}()
    characters = Char[]

    for (char, index) in vocabulary
        reversed_vocabulary[index] = char
    end

    for token in tokens
        push!(characters, reversed_vocabulary[token])
    end

    return join(characters)
end