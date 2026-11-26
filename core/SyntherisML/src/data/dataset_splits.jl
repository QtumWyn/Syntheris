using Random

function split_dataset_ids(
    dataset_ids::AbstractVector{<:AbstractString},
    train_fraction::Real,
    validation_fraction::Real,
    rng::AbstractRNG
)::NamedTuple
    isempty(dataset_ids) && throw(ArgumentError("Cannot use empty datasets"))
    0 <= train_fraction <= 1 &&
    0 <= validation_fraction <=1 &&
    train_fraction + validation_fraction <= 1 ||
        throw(ArgumentError(
            "Training and Validation fractions must be between 0 and 1 and should not exceed 1 when combined"
        ))
    length(unique(dataset_ids)) != length(dataset_ids) &&
        throw(ArgumentError("All dataset_ids must be unique."))
    sorted_copy = sort!(String.(dataset_ids))
    shuffled = shuffle(rng, sorted_copy)

    train_count = floor(Int, length(shuffled) * train_fraction)
    validation_count = floor(Int, length(shuffled) * validation_fraction)
    validation_end = train_count + validation_count

    train = shuffled[1:train_count]
    validation = shuffled[train_count + 1:validation_end]
    test = shuffled[validation_end + 1:end]

    return (; train, validation, test)
end

function create_split_manifest(
    splits::NamedTuple,
    seed::Integer,
    train_fraction::Real,
    validation_fraction::Real,
    rng_name::AbstractString
)
    nested_splits = Dict(
        "train" => copy(splits.train),
        "validation" => copy(splits.validation),
        "test" => copy(splits.test)
    )

    manifest = (
        ;
        schema_version = 1,
        split_algorithm = "sorted-shuffle-floor-v1",
        seed,
        rng = rng_name,
        train_fraction,
        validation_fraction,
        splits = nested_splits
    )
    return manifest
end

function fingerprint_split_datasets(splits::NamedTuple, raw_root::AbstractString)::Dict{String, String}
    fingerprints = Dict{String, String}()

    for group in (splits.train, splits.validation, splits.test)
        for dataset_id in group
            absolute_path = resolve_dataset_path(raw_root, dataset_id)
            metadata = inspect_dataset(absolute_path)
            fingerprints[String(dataset_id)] = metadata.sha256
        end
    end
    return fingerprints
end

function create_split_manifest(
    splits::NamedTuple,
    seed::Integer,
    train_fraction::Real,
    validation_fraction::Real,
    rng_name::AbstractString,
    raw_root::AbstractString
)::NamedTuple
    fingerprint_dict = fingerprint_split_datasets(splits, raw_root)
    base = create_split_manifest(
        splits,
        seed,
        train_fraction,
        validation_fraction,
        rng_name
    )
    updated = (
        ;
        base...,
        schema_version = 2,
        dataset_sha256 = fingerprint_dict
    )
    return updated
end

#=function verify_split_manifest(manifest_path::AbstractString, raw_root::AbstractString)::Bool
    saved = load_dataset_manifest(manifest_path)
    version = get(saved, "schema_version", 1)
    version == 2 || throw(ArgumentError("Split manifest must use schema v2"))
    splits = saved["splits"]
    fingerprints = saved["dataset_sha256"]

end=#