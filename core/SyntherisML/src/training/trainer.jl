function train_epochs(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer},
    target_tokens::AbstractVector{<:Integer},
    epochs::Integer,
    learning_rate::Real
)::Tuple{
    AbstractMatrix{<:AbstractFloat},
    AbstractMatrix{<:AbstractFloat},
    AbstractVector{<:AbstractFloat},
    Vector{Float64}
}
    epochs > 0 || throw(ArgumentError("Epochs must be positive"))
    length(input_tokens) == length(target_tokens) || throw(ArgumentError("Input and Target must be equal length"))
    isempty(input_tokens) && throw(ArgumentError("Training dataset cannot be empty"))

    loss_history = Float64[]
    for epoch in 1:epochs
        total_loss = 0.0
        for (input_id, target_id) in zip(input_tokens, target_tokens)
            embeddings, weights, bias, loss =
                train_step(embeddings, weights, bias, input_id, target_id, learning_rate)
            total_loss += loss
        end

        average_loss = total_loss / length(input_tokens)
        push!(loss_history, average_loss)
    end
    return (embeddings, weights, bias, loss_history)
end