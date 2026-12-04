function performance_rng(N::Int)::MersenneTwister

    rng = MersenneTwister(42)

    scratch = collect(1:N)

    Random.shuffle!(rng, scratch)

    return rng

end

function run_preallocated_training!(
    training,
    workspace,
    parameters::P,
    contexts,
    targets,
    learning_rate::T,
    batch_size::Int,
    shuffle_batches::Bool,
    rng::R
) where {
    P<:Tuple,
    T<:AbstractFloat,
    R<:AbstractRNG
}

    return SyntherisML.context_train!(
        training,
        workspace,
        parameters...,
        contexts,
        targets;
            epochs=length(training.history),
            batch_size=batch_size,
            learning_rate=learning_rate,
            shuffle=shuffle_batches,
            rng=rng
    )

end

function measure_training_allocations!(
    training,
    workspace,
    parameters::P,
    contexts,
    targets,
    learning_rate::T,
    batch_size::Int,
    shuffle_batches::Bool,
    rng::R
)::Int where {
    P<:Tuple,
    T<:AbstractFloat,
    R<:AbstractRNG
}
    return @allocated run_preallocated_training!(
        training,
        workspace,
        parameters,
        contexts,
        targets,
        learning_rate,
        batch_size,
        shuffle_batches,
        rng
    )
end