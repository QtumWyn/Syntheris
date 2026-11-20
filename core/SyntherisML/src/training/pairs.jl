function build_training_pairs(text, vocabulary)
    tokens = encode(text, vocabulary)
    input = tokens[1:end-1]
    target = tokens[2:end]
    return (input, target)
end