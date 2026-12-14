module SyntherisML

using LinearAlgebra
using Random
using CUDA

# Tokenization
include("tokenizers/character.jl")
include("tokenizers/byte_tokenizer.jl")

# Kernel utilities
include("kernels/validation.jl")
include("kernels/embedding_gather.jl")
include("kernels/embedding_scatter.jl")
include("kernels/softmax.jl")
include("kernels/gradient_norm.jl")
include("kernels/gradient_clipping.jl")

# Language models
# Bigram architectures
include("models/bigram/bigram.jl")
include("models/bigram/neural_bigram.jl")
include("models/bigram/neural_bigram_vectorized.jl")
include("models/bigram/neural_bigram_gpu.jl")

# Training workspace definitions
include("training/workspaces/workspace.jl")
include("training/workspaces/context_workspace.jl")
include("training/workspaces/context_training_workspace.jl")
include("training/workspaces/rnn_backward_workspace.jl")
include("training/workspaces/rnn_training_workspace.jl")
include("training/workspaces/gru_cell_workspace.jl")
include("training/workspaces/gru_packed_cell_workspace.jl")
include("training/workspaces/gru_sequence_workspace.jl")
include("training/workspaces/gru_cell_backward_workspace.jl")
include("training/workspaces/gru_sequence_backward_workspace.jl")
include("training/workspaces/gru_language_forward_workspace.jl")
include("training/workspaces/gru_language_backward_workspace.jl")
include("training/workspaces/gru_training_workspace.jl")

# Context-aware architectures
include("models/context/context_embeddings.jl")
include("models/context/context_forward.jl")
include("models/context/context_hidden.jl")
include("models/context/context_output.jl")

# Recurrent neural network architectures
include("models/rnn/rnn_cell.jl")
include("models/rnn/rnn_sequence.jl")
include("models/rnn/rnn_cell_backward.jl")
include("models/rnn/rnn_sequence_hidden_gradients.jl")
include("models/rnn/rnn_sequence_parameter_gradients.jl")
include("models/rnn/rnn_sequence_backward.jl")
include("models/rnn/rnn_initialization.jl")
include("models/rnn/rnn_embeddings.jl")
include("models/rnn/rnn_output.jl")
include("models/rnn/rnn_language_forward.jl")
include("models/rnn/rnn_language_loss.jl")
include("models/rnn/rnn_output_backward.jl")
include("models/rnn/rnn_embedding_backward.jl")
include("models/rnn/rnn_language_backward.jl")
include("models/rnn/rnn_train_step.jl")

# Gated recurrent unit architectures
include("models/gru/gru_cell.jl")
include("models/gru/gru_cell_inplace.jl")
include("models/gru/gru_packed_parameters.jl")
include("models/gru/gru_cell_packed.jl")
include("models/gru/gru_sequence.jl")
include("models/gru/gru_sequence_inplace.jl")
include("models/gru/gru_cell_backward.jl")
include("models/gru/gru_cell_backward_inplace.jl")
include("models/gru/gru_sequence_backward.jl")
include("models/gru/gru_sequence_backward_inplace.jl")
include("models/gru/gru_language_model_init.jl")
include("models/gru/gru_language_forward.jl")
include("models/gru/gru_language_backward.jl")
include("models/gru/gru_train_step.jl")

# Backpropagation primitives
include("models/context/context_hidden_gradients.jl")
include("models/context/context_hidden_parameter_gradients.jl")
include("models/context/context_output_parameter_gradients.jl")
include("models/context/context_embedding_gradients.jl")

# Backpropagation orchestration
include("models/context/context_backward.jl")

# Parameter updates and training
include("models/context/context_update.jl")
include("models/context/context_train_step.jl")
include("models/context/context_train.jl")

# Inference
include("models/context/context_generate.jl")

# Generation
include("generation/neural_sampling.jl")
include("generation/neural_generation.jl")

# Evaluation
include("evaluation/loss.jl")

# Dataset utilities
include("data/splitting.jl")
include("data/datasets.jl")
include("data/manifest.jl")
include("data/paths.jl")
include("data/dataset_splits.jl")

# Training
include("training/experiment.jl")
include("training/pairs.jl")
include("training/steps.jl")
include("training/trainer.jl")
include("training/gpu_sgd.jl")
include("training/context_windows.jl")

# Recurrent corpus training and evaluation
include("training/rnn_corpus.jl")
include("training/rnn_train_epoch.jl")
include("training/rnn_evaluate.jl")
include("training/gru_train_epoch.jl")
include("training/gru_evaluate.jl")

# Syntheris-0.3 release components
include("models/rnn/rnn_generate.jl")
include("models/rnn/rnn_checkpoint.jl")

# =============================================
# SYNTHERIS-0.4 RELEASE COMPONENTS
# =============================================

include("models/gru/gru_checkpoint.jl")
include("models/gru/gru_generate.jl")

end # module SyntherisML