# Export the actual selected Syntheris-0.3 checkpoint to the neural web.
# Run: julia --project=core/SyntherisML research/visualizations/export_rnn_checkpoint.jl PATH.s03 [OUT.json]
using SyntherisML
using SHA
using TOML
include(joinpath(@__DIR__, "export_parameter_snapshot.jl"))
function main(args)
    1 <= length(args) <= 2 || throw(ArgumentError("Expected checkpoint path and optional output path"))
    record = TOML.parsefile(joinpath(@__DIR__, "..", "performance", "model_history", "20261208-025045-wikitext-037.toml"))
    bytes2hex(open(sha256, args[1])) == record["best_checkpoint_sha256"] || throw(ArgumentError("Not the archived epoch-9 checkpoint"))
    checkpoint = SyntherisML.rnn_load_checkpoint(args[1])
    p, header = checkpoint.parameters, checkpoint.header
    header["epoch"] == record["best_epoch"] || throw(ArgumentError("Unexpected checkpoint epoch"))
    size(p.embeddings) == (32, 256) && size(p.input_weights) == (128, 32) && size(p.recurrent_weights) == (128,128) && size(p.hidden_bias) == (128,) && size(p.output_weights) == (256,128) && size(p.output_bias) == (256,) || throw(DimensionMismatch("Checkpoint does not match the trained catalog"))
    destination = length(args) == 2 ? args[2] : joinpath(@__DIR__, "output", "syntheris-0.3-weights.json")
    println(export_parameter_snapshot(destination, "syntheris-0.3", Pair[
        "Embedding table" => p.embeddings,
        "Input weights" => p.input_weights,
        "Recurrent weights" => p.recurrent_weights,
        "Hidden bias" => p.hidden_bias,
        "Output projection weights" => p.output_weights,
        "Output projection bias" => p.output_bias
    ]))
end
if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main(ARGS)
end
