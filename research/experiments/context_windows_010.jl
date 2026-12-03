
using SyntherisML
using Test

const CONTEXT_LENGTH = 8

dataset_path = normpath(joinpath(
    @__DIR__, "..", "..",
    "datasets", "raw", "physics",
    "galactic_evolution.txt"
))

text = read(dataset_path, String)

vocabulary = SyntherisML.build_vocabulary(text)
tokens = Int32.(SyntherisML.encode(text, vocabulary))

X, y = SyntherisML.build_context_windows(
    tokens, CONTEXT_LENGTH
)

println("=== SYNTHERIS-0.2 DATASET EXPERIMENT 010 ===")
println("Dataset: ", basename(dataset_path))
println("Vocabulary size: ", length(vocabulary))
println("Token count: ", length(tokens))
println("Context length: ", CONTEXT_LENGTH)
println("Training examples: ", length(y))
println("Context matrix size: ", size(X))
println("Targets size: ", size(y))

@testset "Real-corpus context alignment" begin
    @test size(X, 1) == CONTEXT_LENGTH
    @test size(X, 2) == length(tokens) - CONTEXT_LENGTH
    @test length(y) == size(X, 2)
    @test X[:, 1] == tokens[1:CONTEXT_LENGTH]
    @test y[1] == tokens[CONTEXT_LENGTH + 1]
    @test y[end] == tokens[end]
end

reverse_vocabulary = Dict(
    id => ch for (ch, id) in vocabulary
)

first_context = join(
    reverse_vocabulary[id] for id in X[:, 1]
)

first_target = reverse_vocabulary[y[1]]

println("\nFirst training example:")
println("Context: ", repr(first_context))
println("Target:  ", repr(string(first_target)))

println("\nContext-window experiment passed! 🦇💜")
