@inline function kernel_require_no_alias(destination::AbstractArray, source::AbstractArray)::Nothing
    Base.mightalias(destination, source) && throw(ArgumentError("Destination must not alias source"))
    return nothing
end

@inline function kernel_require_no_alias(destination::AbstractArray, sources::Tuple{})::Nothing
    return nothing
end

@inline function kernel_require_no_alias(destination::AbstractArray, sources::Tuple)::Nothing
    kernel_require_no_alias(destination, first(sources))
    kernel_require_no_alias(destination, Base.tail(sources))
    return nothing
end

@inline function kernel_require_no_alias_between(destinations::Tuple{}, sources::Tuple)::Nothing
    return nothing
end

@inline function kernel_require_no_alias_between(destinations::Tuple, sources::Tuple)::Nothing
    kernel_require_no_alias(first(destinations), sources)
    kernel_require_no_alias_between(Base.tail(destinations), sources)
    return nothing
end

@inline function kernel_require_pairwise_no_alias(arrays::Tuple{})::Nothing
    return nothing
end

@inline function kernel_require_pairwise_no_alias(arrays::Tuple)::Nothing
    kernel_require_no_alias(first(arrays), Base.tail(arrays))
    kernel_require_pairwise_no_alias(Base.tail(arrays))
    return nothing
end

@inline function kernel_foreach(f::F, ::Tuple{})::Nothing where {F}
    return nothing
end

@inline function kernel_foreach(f::F, values::Tuple)::Nothing where {F}
    f(first(values))
    kernel_foreach(f, Base.tail(values))
    return nothing
end