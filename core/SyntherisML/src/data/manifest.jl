using SHA
using TOML

function inspect_dataset(path::AbstractString)::NamedTuple
    isfile(path) || throw(ArgumentError("Input Not a File: $path"))

    path = abspath(path)

    raw_bytes = read(path)
    bytes = length(raw_bytes)
    digest = SHA.sha256(raw_bytes)
    sha256 = bytes2hex(digest)

    text = String(raw_bytes)
    characters = length(text)

    metadata = (; path, bytes, characters, sha256)
    return metadata
end

function create_dataset_manifest(
    path::AbstractString,
    subject::AbstractString,
    source::AbstractString,
    license::AbstractString
)::NamedTuple
    metadata = inspect_dataset(path)
    dataset = (
        ; metadata...,
        subject,
        source,
        license
    )
    return dataset
end

function save_dataset_manifest(manifest::NamedTuple, destination::AbstractString)::String
    ispath(destination) && throw(ArgumentError("Manifest already exists: $destination"))

    mkpath(dirname(destination))
    config = Dict(string(k) => v for (k,v) in pairs(manifest))


    open(destination, "w") do io
        TOML.print(io, config)
    end

    return abspath(destination)
end

function load_dataset_manifest(path::AbstractString)::Dict{String, Any}
    isfile(path) || throw(ArgumentError("File not found: $path"))
    return TOML.parsefile(path)
end

function verify_dataset_manifest(manifest_path::AbstractString)::Bool
    saved = load_dataset_manifest(manifest_path)
    original = inspect_dataset(saved["path"])

    return saved["sha256"] == original.sha256 &&
           saved["bytes"] == original.bytes &&
           saved["characters"] == original.characters
end

function create_portable_dataset_manifest(
    path::AbstractString,
    raw_root::AbstractString,
    subject::AbstractString,
    source::AbstractString,
    license::AbstractString
)::NamedTuple
    metadata = inspect_dataset(path)
    identifier = dataset_identifier(path, raw_root)
    data = (;
        schema_version = 2,
        dataset_id = identifier,
        metadata.bytes,
        metadata.characters,
        metadata.sha256,
        subject,
        source,
        license,
    )
    return data
end

function verify_dataset_manifest(manifest_path::AbstractString, raw_root::AbstractString)::Bool
    saved = load_dataset_manifest(manifest_path)
    version = get(saved, "schema_version", 1)
    if version == 1
        dataset_path = saved["path"]
    elseif version == 2
        dataset_path = resolve_dataset_path(raw_root, saved["dataset_id"])
    else
        throw(ArgumentError("Unsupported manifest version: $version"))
    end

    inspection = inspect_dataset(dataset_path)
    return saved["sha256"] == inspection.sha256 &&
    saved["bytes"] == inspection.bytes &&
    saved["characters"] == inspection.characters
end