# Portable, non-executable checkpoint format. No Julia Serialization needed.
using SHA
using TOML

const RNN_CHECKPOINT_MAGIC = "SYN03RNN"
const RNN_CHECKPOINT_KEYS = (:embeddings, :input_weights, :recurrent_weights,
    :hidden_bias, :output_weights, :output_bias)
const RNN_CHECKPOINT_MAX_HEADER = 1 << 20
const RNN_CHECKPOINT_MAX_BYTES = 1 << 30

function _rnn_checkpoint_dimensions(parameters::NamedTuple)
    keys(parameters) == RNN_CHECKPOINT_KEYS || throw(ArgumentError("Invalid parameter keys"))
    E = parameters.embeddings
    E isa Matrix || throw(ArgumentError("Expected dense embedding matrix"))
    T = eltype(E)
    T in (Float32, Float64) || throw(ArgumentError("Unsupported checkpoint precision"))
    parameters.recurrent_weights isa Matrix || throw(ArgumentError("Expected recurrent matrix"))
    H = size(parameters.recurrent_weights, 1)
    V, D, H, _ = _validate_rnn_language_forward(parameters, UInt8[], zeros(T, H))
    V == 256 || throw(ArgumentError("Expected byte vocabulary"))
    all(p -> p isa Array{T}, values(parameters)) || throw(ArgumentError("Expected dense parameters"))
    return T, V, D, H
end

function _rnn_checkpoint_write_array(io::IO, array::Array{Float32})
    for value in array
        write(io, htol(reinterpret(UInt32, value)))
    end
end
function _rnn_checkpoint_write_array(io::IO, array::Array{Float64})
    for value in array
        write(io, htol(reinterpret(UInt64, value)))
    end
end
function _rnn_checkpoint_read_array(io::IO, ::Type{T}, dims::Tuple) where {T<:AbstractFloat}
    U = T === Float32 ? UInt32 : UInt64
    array = Array{T}(undef, dims)
    for i in eachindex(array)
        array[i] = reinterpret(T, ltoh(read(io, U)))
    end
    return array
end

"""
Save a fresh `.s03` checkpoint. Contains a versioned TOML header, six little-endian
parameter arrays in column-major order, and SHA-256 of all preceding bytes.
Existing files are never replaced. Use a distinct file for each candidate epoch.
"""
function rnn_save_checkpoint(path::AbstractString, parameters::NamedTuple;
    sequence_length::Int, epoch::Int=0, validation_loss::Real,
    metadata::AbstractDict=Dict{String,Any}())::String
    T, V, D, H = _rnn_checkpoint_dimensions(parameters)
    sequence_length > 0 && epoch >= 0 || throw(ArgumentError("Invalid checkpoint metadata"))
    loss = Float64(validation_loss)
    isfinite(loss) && loss >= 0.0 || throw(ArgumentError("Invalid validation loss"))
    header = Dict{String,Any}(
        "format_version" => 1, "model_version" => "Syntheris-0.3",
        "tokenizer" => "utf8-bytes", "precision" => string(T),
        "vocab_size" => V, "embedding_dim" => D, "hidden_dim" => H,
        "sequence_length" => sequence_length, "epoch" => epoch,
        "validation_loss" => loss, "metadata" => metadata)
    header_io = IOBuffer()
    TOML.print(header_io, header; sorted=true)
    header_bytes = take!(header_io)
    length(header_bytes) <= RNN_CHECKPOINT_MAX_HEADER || throw(ArgumentError("Checkpoint header too large"))
    payload_size = sum(sizeof, values(parameters))
    payload_size + length(header_bytes) + 44 <= RNN_CHECKPOINT_MAX_BYTES ||
        throw(ArgumentError("Checkpoint exceeds size limit"))
    content = IOBuffer()
    write(content, RNN_CHECKPOINT_MAGIC)
    write(content, htol(UInt32(length(header_bytes))))
    write(content, header_bytes)
    for array in values(parameters)
        _rnn_checkpoint_write_array(content, array)
    end
    bytes = take!(content)
    target = abspath(path)
    ispath(target) && throw(ArgumentError("Checkpoint already exists: $target"))
    mkpath(dirname(target))
    temporary, io = mktemp(dirname(target))
    try
        write(io, bytes)
        write(io, sha256(bytes))
        close(io)
        mv(temporary, target; force=false)
    finally
        isopen(io) && close(io)
        ispath(temporary) && rm(temporary)
    end
    return target
end

"""Verify the checksum and schema before reconstructing dense parameter arrays."""
function rnn_load_checkpoint(path::AbstractString)::NamedTuple
    size_on_disk = filesize(path)
    44 < size_on_disk <= RNN_CHECKPOINT_MAX_BYTES || throw(ArgumentError("Invalid checkpoint size"))
    bytes = read(path)
    length(bytes) == size_on_disk || throw(ArgumentError("Checkpoint changed during read"))
    content = @view bytes[1:(end - 32)]
    digest = @view bytes[(end - 31):end]
    sha256(content) == digest || throw(ArgumentError("Checkpoint checksum mismatch"))
    io = IOBuffer(content)
    String(read(io, 8)) == RNN_CHECKPOINT_MAGIC || throw(ArgumentError("Invalid checkpoint magic"))
    n = Int(ltoh(read(io, UInt32)))
    0 < n <= min(RNN_CHECKPOINT_MAX_HEADER, bytesavailable(io)) || throw(ArgumentError("Invalid checkpoint header length"))
    header = TOML.parse(String(read(io, n)))
    required = ("format_version", "model_version", "tokenizer", "precision", "vocab_size",
        "embedding_dim", "hidden_dim", "sequence_length", "epoch", "validation_loss", "metadata")
    all(k -> haskey(header, k), required) || throw(ArgumentError("Missing checkpoint metadata"))
    header["format_version"] == 1 && header["model_version"] == "Syntheris-0.3" &&
        header["tokenizer"] == "utf8-bytes" || throw(ArgumentError("Unsupported checkpoint schema"))
    precision = header["precision"]
    T = precision == "Float32" ? Float32 : precision == "Float64" ? Float64 :
        throw(ArgumentError("Unsupported checkpoint precision"))
    V, D, H = header["vocab_size"], header["embedding_dim"], header["hidden_dim"]
    L, epoch = header["sequence_length"], header["epoch"]
    all(x -> x isa Int, (V, D, H, L, epoch)) || throw(ArgumentError("Invalid dimension metadata"))
    V == 256 && D > 0 && H > 0 && L > 0 && epoch >= 0 || throw(ArgumentError("Invalid checkpoint dimensions"))
    loss = header["validation_loss"]
    loss isa Real && isfinite(loss) && loss >= 0 || throw(ArgumentError("Invalid checkpoint loss"))
    header["metadata"] isa AbstractDict || throw(ArgumentError("Invalid extra metadata"))
    shapes = ((D, V), (H, D), (H, H), (H,), (V, H), (V,))
    # BigInt avoids attacker-controlled integer overflow before allocation.
    required_bytes = sum(s -> prod(big.(s)), shapes) * sizeof(T)
    required_bytes == bytesavailable(io) || throw(ArgumentError("Checkpoint payload size mismatch"))
    arrays = map(s -> _rnn_checkpoint_read_array(io, T, s), shapes)
    parameters = NamedTuple{RNN_CHECKPOINT_KEYS}(arrays)
    _rnn_checkpoint_dimensions(parameters)
    return (; parameters, header)
end
