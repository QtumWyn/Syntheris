using Test
using SyntherisML
using Random
using TOML

# Run all tests:     julia --project=. test/runtests.jl
# Run one group:     julia --project=. test/runtests.jl sparse
# Run two groups:   julia --project=. test/runtests.jl analytical sparse
# Run with Pkg.test: julia --project=. -e 'using Pkg; Pkg.test(; test_args=["sparse"])'
# When no group is specified, Pkg.test() runs the full suite.

const TEST_GROUPS = [
    "smoke" => [
        "smoke.jl",
    ],
    "tokenizers" => [
        "tokenizers/character.jl",
    ],
    "bigram" => [
        "models/bigram.jl",
        "generation/bigram.jl",
    ],
    "evaluation" => [
        "evaluation/statistical.jl",
        "evaluation/neural.jl",
    ],
    "neural" => [
        "models/neural_bigram.jl",
        "models/automatic_gradients.jl",
    ],
    "training" => [
        "training/pairs.jl",
        "training/experiments.jl",
        "training/neural.jl",
    ],
    "minibatch" => [
        "training/minibatch.jl",
    ],
    "generation" => [
        "generation/neural.jl",
    ],
    "data" => [
        "data/discovery.jl",
        "data/manifests.jl",
        "data/paths.jl",
        "data/splits.jl",
    ],
    "analytical" => [
        "models/analytical.jl",
        "training/analytical.jl",
    ],
    "sparse" => [
        "models/sparse.jl",
        "training/sparse.jl",
    ],
    "vectorized" => [
        "models/vectorized.jl",
    ],
    "workspace" => [
        "training/workspace.jl",
        "training/context_workspace.jl",
        "training/context_training_workspace.jl",
    ],
    "cuda" => [
        "evaluation/cuda.jl",
        "evaluation/cuda_embedding_005.jl",
        "evaluation/cuda_sgd_006.jl",
        "evaluation/cuda_training_007.jl",
    ],
    "context" => [
        "training/context_windows.jl",
        "models/context_embeddings.jl",
        "models/context_forward.jl",
        "models/context_hidden.jl",
        "models/context_output.jl",
        "models/context_hidden_gradients.jl",
        "models/context_hidden_parameter_gradients.jl",
        "models/context_output_parameter_gradients.jl",
        "models/context_embedding_gradients.jl",
        "models/context_backward.jl",
        "models/context_update.jl",
        "models/context_train_step.jl",
        "models/context_train.jl",
        "models/context_generate.jl",
    ],
    "kernels" => [
        "kernels/softmax.jl",
        "kernels/validation.jl",
        "kernels/embedding_gather.jl",
        "kernels/embedding_scatter.jl",
    ],
]

available = Set(first.(TEST_GROUPS))
requested = Set(ARGS)
if isempty(requested) || requested == Set(["all"])
    requested = available
end

unknown = setdiff(requested, available)
isempty(unknown) || throw(ArgumentError(
    "Unknown test group(s): $(join(sort!(collect(unknown)), ", ")). " *
    "Available: $(join(first.(TEST_GROUPS), ", "))"
))

println("SyntherisML test groups: ", join([name for (name, _) in TEST_GROUPS if name in requested], ", "))

@testset "SyntherisML" begin
    for (group, files) in TEST_GROUPS
        if group in requested
            @testset "$group" begin
                for file in files
                    include(joinpath(@__DIR__, file))
                end
            end
        end
    end
end
