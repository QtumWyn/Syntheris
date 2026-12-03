# Run from the repository root. Only deserialize trusted local checkpoints.
using Serialization
include(joinpath(@__DIR__, "export_parameter_snapshot.jl"))
root = normpath(joinpath(@__DIR__, "..", ".."))
checkpoint = deserialize(joinpath(root, "artifacts", "models", "syntheris_0_2_shakespeare.jls"))
checkpoint.model_version == "0.2" || error("Unexpected model version")
checkpoint.dataset_id == "general/tiny_shakespeare.txt" || error("Unexpected dataset")
checkpoint.context_length == 8 || error("Unexpected context length")
checkpoint.embedding_dim == 32 || error("Unexpected embedding width")
checkpoint.hidden_units == 128 || error("Unexpected hidden width")
size(checkpoint.embeddings) == (65, 32) || error("Unexpected embedding shape")
size(checkpoint.hidden_weights) == (128, 256) || error("Unexpected hidden shape")
destination = joinpath(@__DIR__, "output", "syntheris-0.2-shakespeare-weights.json")
println(export_context_snapshot(destination, "syntheris-0.2",
    checkpoint.embeddings, checkpoint.hidden_weights, checkpoint.hidden_bias,
    checkpoint.output_weights, checkpoint.output_bias))
