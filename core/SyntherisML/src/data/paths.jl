function dataset_identifier(path::AbstractString, raw_root::AbstractString)::String
    isdir(raw_root) || throw(ArgumentError("Raw Root does not exist: $raw_root"))
    isfile(path) || throw(ArgumentError("File does not exist: $path"))

    canonical_path = realpath(path)
    canonical_root = realpath(raw_root)

    identifier = relpath(canonical_path, canonical_root)
    parts = splitpath(identifier)

    if parts[1] == ".."
        throw(ArgumentError("Invalid identifier component in $parts"))
    end

    return identifier
end

function resolve_dataset_path(raw_root::AbstractString, identifier::AbstractString)::String
    isdir(raw_root) || throw(ArgumentError("Raw Root does not exist: $raw_root"))
    if isempty(identifier) || isabspath(identifier) || any(==(".."), splitpath(identifier))
        throw(ArgumentError("Identifier ($identifier) cannot contain .. nor be empty nor an absolute path"))
    end
    file_path = joinpath(raw_root, identifier)
    isfile(file_path) || throw(ArgumentError("Cannot find file: $file_path"))

    dataset_identifier(file_path, raw_root)
    return realpath(file_path)
end