# Export a trained Syntheris neural bigram into the Observatory catalog.
# This function derives dimensions and parameter counts from ACTUAL arrays.
# It does not save weights/checkpoints, and it does not inspect source code.
# Include it in a Julia experiment after training, then regenerate the viewer.

using TOML
using Dates

function export_neural_bigram_run!(
    catalog_path::AbstractString,
    embeddings::AbstractMatrix{<:AbstractFloat},
    weights::AbstractMatrix{<:AbstractFloat},
    bias::AbstractVector{<:AbstractFloat};
    version::AbstractString = "0.1",
    corpus::AbstractString = "Galactic evolution literature-review abstract",
    corpus_path::AbstractString = "research/experiments/first_bigram.jl",
    training_examples::Integer,
    epochs::Integer,
    learning_rate::Real,
    initialization_seed::Integer,
    sampling_seed::Integer,
    initial_corpus_loss::Real,
    final_corpus_loss::Real,
    online_epoch_losses::AbstractVector{<:Real},
    generated_text::AbstractString
)::String
    vocab_size, embedding_dim = size(embeddings)
    vocab_size > 0 || throw(ArgumentError("Embedding table cannot be empty"))
    embedding_dim > 0 || throw(ArgumentError("Embedding dimension must be positive"))
    size(weights) == (vocab_size, embedding_dim) ||
        throw(DimensionMismatch("Output weight shape must equal (vocab_size, embedding_dim)"))
    length(bias) == vocab_size ||
        throw(DimensionMismatch("Bias length must equal vocab_size"))
    training_examples > 0 || throw(ArgumentError("Training must include examples"))
    epochs > 0 || throw(ArgumentError("Epochs must be positive"))
    length(online_epoch_losses) == epochs ||
        throw(DimensionMismatch("One epoch loss per epoch is required"))
    all(isfinite, online_epoch_losses) && isfinite(initial_corpus_loss) && isfinite(final_corpus_loss) ||
        throw(ArgumentError("Loss values must be finite"))

    catalog = isfile(catalog_path) ? TOML.parsefile(catalog_path) : Dict{String,Any}()
    models = get!(catalog, "models", Any[])
    stamp = Dates.format(Dates.now(), "yyyymmdd-HHMMSS")
    version_slug = replace(String(version), "." => "-")
    id = "syntheris-$(version_slug)-run-$stamp"
    any(m -> get(m, "id", "") == id, models) &&
        throw(ArgumentError("A run with id $id is already recorded. Generate a new run ID."))
    param_count = length(embeddings) + length(weights) + length(bias)

    push!(models, Dict{String,Any}(
        "id" => id,
        "name" => "Syntheris-$(version) · $stamp",
        "version" => String(version),
        "status" => "trained",
        "architecture" => "neural_bigram",
        "description" => "Recorded neural bigram run; dimensions obtained from trained Julia arrays.",
        "context_size" => 1,
        "vocab_size" => vocab_size,
        "embedding_dim" => embedding_dim,
        "parameter_count" => param_count,
        "corpus" => String(corpus),
        "corpus_path" => String(corpus_path),
        "training_examples" => Int(training_examples),
        "epochs" => Int(epochs),
        "learning_rate" => Float64(learning_rate),
        "optimizer" => "Online SGD",
        "initialization_seed" => Int(initialization_seed),
        "sampling_seed" => Int(sampling_seed),
        "initial_corpus_loss" => Float64(initial_corpus_loss),
        "final_corpus_loss" => Float64(final_corpus_loss),
        "online_epoch_losses" => Float64.(online_epoch_losses),
        "sample_type" => "Recorded neural generation",
        "sample" => String(generated_text),
        "notes" => "Dimensions derived from arrays. Reported corpus losses are on the training data, not held-out validation."
    ))

    mkpath(dirname(catalog_path))
    open(catalog_path, "w") do io
        TOML.print(io, catalog; sorted=true)
    end
    println("Exported actual model dimensions to: ", catalog_path)
    println("Recorded run: ", id, " · ", param_count, " trainable parameters")
    return id
end
