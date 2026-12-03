# Syntheris Neural Observatory · optional real-weight snapshot exporter.
# No dependencies beyond Julia Base. This never fabricates weights.
#
# Usage after training:
# include(joinpath(@__DIR__, "..", "visualizations", "export_parameter_snapshot.jl"))
# export_neural_bigram_snapshot("research/visualizations/output/whinje_weights.json",
#     "syntheris-0.1-essay", final_embeddings, final_weights, final_bias)
# Then open Syntheris-Observatory.html and select "Load real weights".

function _snapshot_string(s::AbstractString)::String
    return "\"" * replace(s, "\\"=>"\\\\", "\""=>"\\\"", "\n"=>"\\n", "\r"=>"\\r", "\t"=>"\\t") * "\""
end

function _snapshot_array(io::IO, data::AbstractArray{<:AbstractFloat})::Nothing
    print(io, '[')
    for (i, value) in enumerate(data)
        i > 1 && print(io, ',')
        isfinite(value) || throw(ArgumentError("Snapshot contains a non-finite parameter"))
        print(io, Float64(value))
    end
    print(io, ']')
    return nothing
end

"""
    export_parameter_snapshot(path, model_id, tensors)::String

Export an ordered vector of `"Tensor name" => floating_point_array` pairs as JSON.
Every parameter is included in Julia column-major order; no sampling, quantization,
or synthetic parameter values. Matching model_catalog.toml tensor names/shapes are
required when importing into the browser neural web.
"""
function export_parameter_snapshot(
    path::AbstractString,
    model_id::AbstractString,
    tensors::AbstractVector{<:Pair}
)::String
    occursin(r"^[a-zA-Z0-9._-]+$", model_id) || throw(ArgumentError("Invalid model_id"))
    isempty(tensors) && throw(ArgumentError("At least one tensor is required"))
    seen = Set{String}()
    for (name, array) in tensors
        name isa AbstractString || throw(ArgumentError("Tensor name must be a string"))
        array isa AbstractArray{<:AbstractFloat} || throw(ArgumentError("Tensor values must be floating-point arrays"))
        1 <= ndims(array) <= 2 || throw(ArgumentError("Only vectors and matrices are supported"))
        isempty(array) && throw(ArgumentError("Empty parameter tensor: $name"))
        all(isfinite, array) || throw(ArgumentError("Non-finite values in $name"))
        name in seen && throw(ArgumentError("Duplicate tensor name: $name"))
        push!(seen, String(name))
    end
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        print(io, "{\"schema_version\":1,\"model_id\":", _snapshot_string(model_id), ",\"tensors\":[")
        for (i, (name, array)) in enumerate(tensors)
            i > 1 && print(io, ',')
            print(io, "{\"name\":", _snapshot_string(name), ",\"shape\":[", join(size(array), ','), "],\"values\":")
            _snapshot_array(io, vec(array))
            print(io, '}')
        end
        print(io, "]}")
    end
    return abspath(path)
end

"""
    export_neural_bigram_snapshot(path, model_id, embeddings, weights, bias)::String

Convenience wrapper for the `neural_bigram` architecture.
"""
function export_neural_bigram_snapshot(
    path::AbstractString,
    model_id::AbstractString,
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat}
)::String
    size(weights) == size(embeddings) || throw(DimensionMismatch("Expected output weights to match embedding matrix dimensions"))
    length(bias) == size(embeddings, 1) || throw(DimensionMismatch("Bias length must match vocabulary size"))
    return export_parameter_snapshot(path, model_id, Pair[
        "Embedding table" => embeddings,
        "Output projection weights" => weights,
        "Output projection bias" => bias
    ])
end


"""Export a trained context MLP using the Observatory tensor naming convention."""
function export_context_snapshot(
    path::AbstractString, model_id::AbstractString,
    E::AbstractMatrix{T}, W1::AbstractMatrix{T}, b1::AbstractVector{T},
    W2::AbstractMatrix{T}, b2::AbstractVector{T}
)::String where {T<:AbstractFloat}
    V, D = size(E)
    F, U = size(W1)
    V > 0 && D > 0 && F > 0 && U > 0 || throw(ArgumentError("Empty model"))
    U % D == 0 || throw(DimensionMismatch("Context width"))
    length(b1) == F || throw(DimensionMismatch("Hidden bias"))
    size(W2) == (V, F) || throw(DimensionMismatch("Output weights"))
    length(b2) == V || throw(DimensionMismatch("Output bias"))
    return export_parameter_snapshot(path, model_id, Pair[
        "Embedding table" => E,
        "Hidden 1 weights" => W1,
        "Hidden 1 bias" => b1,
        "Output projection weights" => W2,
        "Output projection bias" => b2
    ])
end
