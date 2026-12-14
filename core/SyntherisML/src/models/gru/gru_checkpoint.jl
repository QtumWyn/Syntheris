using SHA
using TOML

const GRU_CHECKPOINT_MAGIC = "SYN04GRU"

const GRU_CHECKPOINT_MAX_HEADER = 1 << 20
const GRU_CHECKPOINT_MAX_BYTES = 1 << 30

const GRU_CHECKPOINT_KEYS = (
:embeddings,
:gru,
:output_weights,
:output_bias
)

const GRU_CHECKPOINT_GATE_KEYS = (
:reset_input_weights,
:reset_recurrent_weights,
:reset_bias,
:update_input_weights,
:update_recurrent_weights,
:update_bias,
:candidate_input_weights,
:candidate_recurrent_weights,
:candidate_bias
)


function _gru_checkpoint_dimensions(
parameters::NamedTuple
)
    keys(parameters) == GRU_CHECKPOINT_KEYS ||
    throw(ArgumentError("Invalid model parameter keys"))

    E = parameters.embeddings

    E isa Matrix ||
    throw(ArgumentError("Expected dense embedding matrix"))

    T = eltype(E)

    T in (Float32, Float64) ||
    throw(ArgumentError("Unsupported checkpoint precision"))

    parameters.gru isa NamedTuple ||
    throw(ArgumentError("Invalid GRU parameter structure"))

    keys(parameters.gru) == GRU_CHECKPOINT_GATE_KEYS ||
    throw(ArgumentError("Invalid GRU parameter keys"))

    U = parameters.gru.reset_recurrent_weights

    U isa Matrix{T} ||
    throw(ArgumentError("Invalid recurrent weights"))

    H = size(U, 1)

    V, D, H, _ = _validate_gru_language_forward(
        parameters,
        UInt8[0],
        zeros(T, H)
    )

    V == 256 ||
    throw(ArgumentError("Expected byte vocabulary"))

    arrays = _gru_language_parameter_arrays(parameters)

    all(p -> p isa Array{T}, arrays) ||
    throw(ArgumentError("Expected dense parameter arrays"))

    kernel_require_pairwise_no_alias(arrays)

    return T, V, D, H
end


"""
Save a portable Syntheris-0.4 GRU checkpoint.

The file contains an eight-byte magic identifier, a
little-endian UInt32 header length, UTF-8 TOML metadata,
twelve little-endian numerical arrays in column-major
order, and a SHA-256 integrity digest.

Existing checkpoint files are not overwritten.
"""
function gru_save_checkpoint(
path::AbstractString,
parameters::NamedTuple;
sequence_length::Int,
epoch::Int = 0,
validation_loss::Real,
metadata::AbstractDict = Dict{String,Any}()
)::String

    T, V, D, H = _gru_checkpoint_dimensions(parameters)

    sequence_length > 0 && epoch >= 0 ||
    throw(ArgumentError("Invalid checkpoint metadata"))

    loss = Float64(validation_loss)

    isfinite(loss) && loss >= 0.0 ||
    throw(ArgumentError("Invalid validation loss"))

    header = Dict{String,Any}(
        "format_version" => 1,
        "model_version" => "Syntheris-0.4",
        "architecture" => "gru",
        "tokenizer" => "utf8-bytes",
        "precision" => string(T),
        "vocab_size" => V,
        "embedding_dim" => D,
        "hidden_dim" => H,
        "sequence_length" => sequence_length,
        "epoch" => epoch,
        "validation_loss" => loss,
        "metadata" => metadata
    )

    header_io = IOBuffer()

    TOML.print(header_io, header; sorted=true)

    header_bytes = take!(header_io)

    0 < length(header_bytes) <= GRU_CHECKPOINT_MAX_HEADER ||
    throw(ArgumentError("Checkpoint header too large"))

    arrays = _gru_language_parameter_arrays(parameters)

    payload_size = sum(sizeof, arrays)

    payload_size + length(header_bytes) + 44 <=
    GRU_CHECKPOINT_MAX_BYTES ||
    throw(ArgumentError("Checkpoint exceeds size limit"))

    content = IOBuffer()

    # =============================================
    # STAGE 1: MAGIC IDENTIFIER
    # =============================================

    write(content, GRU_CHECKPOINT_MAGIC)

    # =============================================
    # STAGE 2: LITTLE-ENDIAN HEADER LENGTH
    # =============================================

    write(
        content,
        htol(UInt32(length(header_bytes)))
    )

    # =============================================
    # STAGE 3: TOML METADATA
    # =============================================

    write(content, header_bytes)

    # =============================================
    # STAGE 4: NUMERICAL PARAMETER PAYLOAD
    # =============================================

    for array in arrays
        _rnn_checkpoint_write_array(content, array)
    end

    bytes = take!(content)

    target = abspath(path)

    (ispath(target) || islink(target)) &&
    throw(ArgumentError(
        "Checkpoint already exists: $target"
    ))

    mkpath(dirname(target))

    temporary, io = mktemp(dirname(target))

    try

        # =========================================
        # STAGE 5: CONTENT AND INTEGRITY DIGEST
        # =========================================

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


"""
Restore a Syntheris-0.4 GRU checkpoint.

Validates the file size, SHA-256 digest, format version,
metadata, numerical precision, parameter dimensions,
payload length, and restored numerical values.

Returns independent parameter arrays and the parsed
checkpoint metadata.
"""
function gru_load_checkpoint(
path::AbstractString
)::NamedTuple

    size_on_disk = filesize(path)

    44 < size_on_disk <= GRU_CHECKPOINT_MAX_BYTES ||
    throw(ArgumentError("Invalid checkpoint size"))

    bytes = open(path, "r") do io

        # Bound the read even if the file grows after
        # the initial filesize() check.

        read(io, size_on_disk + 1)

    end

    length(bytes) == size_on_disk ||
    throw(ArgumentError("Checkpoint changed during read"))

    content = @view bytes[1:(end - 32)]
    digest = @view bytes[(end - 31):end]

    # =============================================
    # STAGE 1: VERIFY INTEGRITY
    # =============================================

    sha256(content) == digest ||
    throw(ArgumentError("Checkpoint checksum mismatch"))

    io = IOBuffer(content)

    # =============================================
    # STAGE 2: VERIFY MAGIC IDENTIFIER
    # =============================================

    magic = String(read(io, 8))

    magic == GRU_CHECKPOINT_MAGIC ||
    throw(ArgumentError("Invalid checkpoint magic"))

    # =============================================
    # STAGE 3: READ HEADER LENGTH
    # =============================================

    n = Int(ltoh(read(io, UInt32)))

    0 < n <= min(
        GRU_CHECKPOINT_MAX_HEADER,
        bytesavailable(io)
    ) || throw(ArgumentError(
        "Invalid checkpoint header length"
    ))

    # =============================================
    # STAGE 4: PARSE AND VALIDATE METADATA
    # =============================================

    header_text = String(read(io, n))

    isvalid(header_text) ||
    throw(ArgumentError("Invalid checkpoint header UTF-8"))

    header = TOML.parse(header_text)

    required = (
    "format_version",
    "model_version",
    "architecture",
    "tokenizer",
    "precision",
    "vocab_size",
    "embedding_dim",
    "hidden_dim",
    "sequence_length",
    "epoch",
    "validation_loss",
    "metadata"
    )

    all(k -> haskey(header, k), required) ||
    throw(ArgumentError("Missing checkpoint metadata"))

    (
    header["format_version"] === 1 &&
    header["model_version"] == "Syntheris-0.4" &&
    header["architecture"] == "gru" &&
    header["tokenizer"] == "utf8-bytes"
    ) || throw(ArgumentError(
        "Unsupported checkpoint schema"
    ))

    precision = header["precision"]

    T = precision == "Float32" ? Float32 :
    precision == "Float64" ? Float64 :
    throw(ArgumentError(
        "Unsupported checkpoint precision"
    ))

    V = header["vocab_size"]
    D = header["embedding_dim"]
    H = header["hidden_dim"]

    L = header["sequence_length"]
    epoch = header["epoch"]

    all(x -> x isa Int, (V, D, H, L, epoch)) ||
    throw(ArgumentError("Invalid dimension metadata"))

    (
    V == 256 &&
    D > 0 &&
    H > 0 &&
    L > 0 &&
    epoch >= 0
    ) || throw(ArgumentError(
        "Invalid checkpoint dimensions"
    ))

    loss = header["validation_loss"]

    (
    loss isa Real &&
    !(loss isa Bool) &&
    isfinite(loss) &&
    loss >= 0
    ) || throw(ArgumentError(
        "Invalid checkpoint loss"
    ))

    header["metadata"] isa AbstractDict ||
    throw(ArgumentError("Invalid extra metadata"))

    shapes = (
    (D, V),

    (H, D),
    (H, H),
    (H,),

    (H, D),
    (H, H),
    (H,),

    (H, D),
    (H, H),
    (H,),

    (V, H),
    (V,)
    )

    # Prevent integer overflow from malformed or
    # malicious dimension metadata.

    required_bytes = sum(
        shape -> prod(big.(shape)),
        shapes
    ) * sizeof(T)

    required_bytes == bytesavailable(io) ||
    throw(ArgumentError(
        "Checkpoint payload size mismatch"
    ))

    # =============================================
    # STAGE 5: RECONSTRUCT NUMERICAL ARRAYS
    # =============================================

    arrays = map(
        shape -> _rnn_checkpoint_read_array(
            io,
            T,
            shape
        ),
        shapes
    )

    eof(io) ||
    throw(ArgumentError(
        "Unexpected trailing checkpoint data"
    ))

    # =============================================
    # STAGE 6: RECONSTRUCT MODEL PARAMETERS
    # =============================================

    gru = NamedTuple{GRU_CHECKPOINT_GATE_KEYS}(
        arrays[2:10]
    )

    parameters = (
    embeddings = arrays[1],
    gru = gru,
    output_weights = arrays[11],
    output_bias = arrays[12]
    )

    _gru_checkpoint_dimensions(parameters)

    return (; parameters, header)
end