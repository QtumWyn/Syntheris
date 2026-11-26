function discover_datasets(directory::AbstractString)::Vector{String}
    isdir(directory) || throw(ArgumentError("Directory Not Found: $directory"))

    found = String[]

    for (root, _, files) in walkdir(directory)
        for file in files
            if endswith(lowercase(file), ".txt")
                full_path = joinpath(root, file)
                absolute_path = abspath(full_path)
                push!(found, absolute_path)
            end
        end
    end
    sort!(found)
    return found
end
