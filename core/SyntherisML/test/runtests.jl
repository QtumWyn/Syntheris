using Test
using SyntherisML
using Random
using TOML
using CUDA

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
        "tokenizers/byte_tokenizer.jl",
    ],
    "bigram" => [
        "models/bigram/bigram.jl",
        "generation/bigram.jl",
    ],
    "evaluation" => [
        "evaluation/statistical.jl",
        "evaluation/neural.jl",
        "training/rnn_evaluate.jl",
    ],
    "neural" => [
        "models/bigram/neural_bigram.jl",
        "models/automatic_gradients.jl",
    ],
    "training" => [
        "training/pairs.jl",
        "training/experiments.jl",
        "training/neural.jl",
        "training/rnn_corpus.jl",
        "training/rnn_train_epoch.jl",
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
        "training/workspaces/workspace.jl",
        "training/workspaces/context_workspace.jl",
        "training/workspaces/context_training_workspace.jl",
        "training/workspaces/rnn_backward_workspace.jl",
        "training/workspaces/rnn_training_workspace.jl",
    ],
    "cuda" => [
        "evaluation/cuda.jl",
        "evaluation/cuda_embedding_005.jl",
        "evaluation/cuda_sgd_006.jl",
        "evaluation/cuda_training_007.jl",
    ],
    "context" => [
        "training/context_windows.jl",
        "models/context/context_embeddings.jl",
        "models/context/context_forward.jl",
        "models/context/context_hidden.jl",
        "models/context/context_output.jl",
        "models/context/context_hidden_gradients.jl",
        "models/context/context_hidden_parameter_gradients.jl",
        "models/context/context_output_parameter_gradients.jl",
        "models/context/context_embedding_gradients.jl",
        "models/context/context_backward.jl",
        "models/context/context_update.jl",
        "models/context/context_train_step.jl",
        "models/context/context_train.jl",
        "models/context/context_generate.jl",
    ],
    "kernels" => [
        "kernels/softmax.jl",
        "kernels/validation.jl",
        "kernels/embedding_gather.jl",
        "kernels/embedding_scatter.jl",
        "kernels/gradient_norm.jl",
        "kernels/gradient_clipping.jl",
    ],
    "performance" => [
        "performance/zero_heap.jl",
    ],
    "rnn" => [
        "models/rnn/rnn_cell.jl",
        "models/rnn/rnn_cell_inplace.jl",
        "models/rnn/rnn_sequence.jl",
        "models/rnn/rnn_sequence_inplace.jl",
        "models/rnn/rnn_cell_backward.jl",
        "models/rnn/rnn_sequence_hidden_gradients.jl",
        "models/rnn/rnn_sequence_parameter_gradients.jl",
        "models/rnn/rnn_sequence_backward.jl",
        "models/rnn/rnn_sequence_backward_finite_difference.jl",
        "models/rnn/rnn_sequence_hidden_gradients_inplace.jl",
        "models/rnn/rnn_sequence_parameter_gradients_inplace.jl",
        "models/rnn/rnn_sequence_backward_inplace.jl",
        "models/rnn/rnn_initialization.jl",
        "models/rnn/rnn_language_model_initialization.jl",
        "models/rnn/rnn_embeddings.jl",
        "models/rnn/rnn_output.jl",
        "models/rnn/rnn_language_forward.jl",
        "models/rnn/rnn_language_loss.jl",
        "models/rnn/rnn_output_backward.jl",
        "models/rnn/rnn_embedding_backward.jl",
        "models/rnn/rnn_language_backward.jl",
        "models/rnn/rnn_language_finite_difference.jl",
        "models/rnn/rnn_train_step.jl",
        "models/rnn/rnn_release_03.jl",
    ],
    "gru" => [
        "models/gru/gru_cell.jl",
        "models/gru/gru_cell_inplace.jl",
        "models/gru/gru_cell_packed.jl",
        "models/gru/gru_sequence.jl",
        "models/gru/gru_cell_backward.jl",
        "models/gru/gru_sequence_backward.jl",
        "models/gru/gru_language_model_init.jl",
        "models/gru/gru_language_forward.jl",
        "models/gru/gru_language_backward.jl",
        "models/gru/gru_train_step.jl",
        "training/gru_corpus_training.jl",
        "models/gru/gru_checkpoint.jl",
        "models/gru/gru_generate.jl",
    ],
]

for (group, files) in TEST_GROUPS
    for file in files
        path = joinpath(@__DIR__, file)

        isfile(path) || error(
            "Missing test file [$group]: $file"
        )
    end
end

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

            if group == "cuda" && !CUDA.functional()
                println("Skipping CUDA tests: CUDA unavailable")
                continue
            end

            @testset "$group" begin
                for file in files
                    include(joinpath(@__DIR__, file))
                end
            end

        end
    end
end
