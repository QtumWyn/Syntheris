module SyntherisML

# Tokenization
include("tokenizers/character.jl")

# Language models
include("models/bigram.jl")
include("models/neural_bigram.jl")

# Generation
include("generation/neural_sampling.jl")
include("generation/neural_generation.jl")

# Evaluation
include("evaluation/loss.jl")

# Dataset utilities
include("data/splitting.jl")

# Training
include("training/experiment.jl")
include("training/pairs.jl")
include("training/steps.jl")
include("training/trainer.jl")

end # module SyntherisML