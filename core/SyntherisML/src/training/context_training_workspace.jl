struct ContextTrainingWorkspace{T<:AbstractFloat}
    history::Vector{T}
    order::Vector{Int}
end

function ContextTrainingWorkspace(
::Type{T},
epochs::Integer,
dataset_size::Integer
)::ContextTrainingWorkspace{T} where {T<:AbstractFloat}
    0 < epochs <= typemax(Int) || throw(ArgumentError("Invalid epoch count"))
    0 < dataset_size <= typemax(Int) || throw(ArgumentError("Invalid dataset size"))
    return ContextTrainingWorkspace{T}(
        Vector{T}(undef, Int(epochs)),
        Vector{Int}(undef, Int(dataset_size))
    )
end