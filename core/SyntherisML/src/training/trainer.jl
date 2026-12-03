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

function analytical_train_epochs(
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
    for _ in 1:epochs
        total_loss = 0.0
        for (input_id, target_id) in zip(input_tokens, target_tokens)
            embeddings, weights, bias, loss =
            analytical_train_step(embeddings, weights, bias, input_id, target_id, learning_rate)
            total_loss += loss
        end

        average_loss = total_loss / length(input_tokens)
        push!(loss_history, average_loss)
    end
    return (embeddings, weights, bias, loss_history)
end

function sparse_analytical_train_epochs!(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer},
    target_tokens::AbstractVector{<:Integer},
    epochs::Integer,
    learning_rate::Real
)::Vector{Float64}
    epochs > 0 || throw(ArgumentError("Epochs must be positive"))
    length(input_tokens) == length(target_tokens) || throw(ArgumentError("Input and Target must be equal length"))
    isempty(input_tokens) && throw(ArgumentError("Training dataset cannot be empty"))

    loss_history = Float64[]
    for _ in 1:epochs
        total_loss = 0.0
        for (input_id, target_id) in zip(input_tokens, target_tokens)
            loss = sparse_analytical_train_step!(
                embeddings, weights, bias,
                input_id, target_id, learning_rate
            )
            total_loss += loss
        end

        average_loss = total_loss / length(input_tokens)
        push!(loss_history, average_loss)
    end
    return loss_history
end


function batch_analytical_train_epochs!(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer},
    target_tokens::AbstractVector{<:Integer},
    epochs::Integer,
    batch_size::Integer,
    learning_rate::Real
)::Vector{Float64}
    epochs > 0 || throw(ArgumentError("Epochs must be positive"))
    batch_size > 0 || throw(ArgumentError("Batch size must be positive"))
    length(input_tokens) == length(target_tokens) || throw(ArgumentError("Input and Target must be equal length"))
    isempty(input_tokens) && throw(ArgumentError("Training dataset cannot be empty"))

    loss_history = Float64[]

    for _ in 1:epochs
        total_loss = 0.0

        for start_index in 1:batch_size:length(input_tokens)
            end_index = min(
                start_index + batch_size - 1,
                length(input_tokens)
            )

            batch_inputs = @view input_tokens[start_index:end_index]
            batch_targets = @view target_tokens[start_index:end_index]
            batch_loss = batch_analytical_train_step!(
                embeddings,
                weights,
                bias,
                batch_inputs,
                batch_targets,
                learning_rate
            )

            total_loss += batch_loss * length(batch_inputs)
        end

        mean_loss = total_loss / length(input_tokens)
        push!(loss_history, mean_loss)
    end
    return loss_history
end


function vectorized_batch_train_epochs!(
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat},
    input_tokens::AbstractVector{<:Integer},
    target_tokens::AbstractVector{<:Integer},
    epochs::Integer,
    batch_size::Integer,
    learning_rate::Real
)::Vector{Float64}
    epochs > 0 || throw(ArgumentError("Epochs must be positive"))
    batch_size > 0 || throw(ArgumentError("Batch size must be positive"))
    length(input_tokens) == length(target_tokens) || throw(ArgumentError("Input and Target must be equal length"))
    isempty(input_tokens) && throw(ArgumentError("Training dataset cannot be empty"))

    loss_history = Float64[]

    for _ in 1:epochs
        total_loss = 0.0

        for start_index in 1:batch_size:length(input_tokens)
            end_index = min(
                start_index + batch_size - 1,
                length(input_tokens)
            )

            batch_inputs = @view input_tokens[start_index:end_index]
            batch_targets = @view target_tokens[start_index:end_index]
            batch_loss = vectorized_batch_train_step!(
                embeddings,
                weights,
                bias,
                batch_inputs,
                batch_targets,
                learning_rate
            )
            total_loss += batch_loss * length(batch_inputs)
        end

        mean_loss = total_loss / length(input_tokens)
        push!(loss_history, mean_loss)
    end
    return loss_history
end


function workspace_train_epochs!(
    workspace::TrainingWorkspace{T},
    embeddings::AbstractMatrix{T},
    weights::AbstractMatrix{T},
    bias::AbstractVector{T},
    input_tokens::AbstractVector{<:Integer},
    target_tokens::AbstractVector{<:Integer},
    epochs::Integer,
    batch_size::Integer,
    learning_rate::Real
)::Vector{Float64} where {T<:AbstractFloat}
    epochs > 0 || throw(ArgumentError("Epochs must be positive"))
    batch_size > 0 || throw(ArgumentError("Batch size must be positive"))
    length(input_tokens) == length(target_tokens) || throw(ArgumentError("Input and Target must be equal length"))
    isempty(input_tokens) && throw(ArgumentError("Training dataset cannot be empty"))
    capacity = size(workspace.logits, 2)
    batch_size <= capacity || throw(ArgumentError("Batch size must be less than or equal to capacity"))

    loss_history = Float64[]

    for _ in 1:epochs
        total_loss = 0.0

        for start_index in 1:batch_size:length(input_tokens)
            end_index = min(
                start_index + batch_size - 1,
                length(input_tokens)
            )

            # Create views for this batch's
            # input and target tokens.
            batch_inputs = @view input_tokens[start_index:end_index]
            batch_targets = @view target_tokens[start_index:end_index]

            # Call workspace_batch_train_step!()
            # and capture batch_loss.
            batch_loss = workspace_batch_train_step!(
                workspace,
                embeddings,
                weights,
                bias,
                batch_inputs,
                batch_targets,
                learning_rate
            )

            # Accumulate example-weighted batch loss.
            total_loss += batch_loss * length(batch_inputs)
        end

        # Calculate epoch mean loss.
        mean_loss = total_loss / length(input_tokens)

        # Append mean loss to loss_history.
        push!(loss_history, mean_loss)
    end

    return loss_history
end

