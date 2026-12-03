
using SyntherisML
using Profile
using Random

# ==========================================
# Setup
# ==========================================

dataset_path = normpath(joinpath(
    @__DIR__, "..", "..",
    "datasets", "raw", "physics",
    "galactic_evolution.txt"
))

text = read(dataset_path, String)
vocab = SyntherisML.build_vocabulary(text)

inputs, targets = SyntherisML.build_training_pairs(
    text, vocab
)

Random.seed!(42)

vocab_size = length(vocab)
embedding_dim = 16
batch_size = 256
learning_rate = 0.01f0

embeddings = SyntherisML.initialize_embeddings(
    vocab_size, embedding_dim
)

weights, bias = SyntherisML.initialize_output_layer(
    embedding_dim, vocab_size
)

workspace = SyntherisML.TrainingWorkspace(
    embeddings, weights, bias, batch_size
)

batch_inputs = @view inputs[1:batch_size]
batch_targets = @view targets[1:batch_size]

# ==========================================
# Warmup: exclude compilation
# ==========================================

SyntherisML.workspace_batch_train_step!(
    workspace, embeddings, weights, bias,
    batch_inputs, batch_targets, learning_rate
)

# ==========================================
# Profile one optimizer update
# ==========================================

Profile.Allocs.clear()

Profile.Allocs.@profile sample_rate=1.0 begin
    SyntherisML.workspace_batch_train_step!(
        workspace, embeddings, weights, bias,
        batch_inputs, batch_targets, learning_rate
    )
end

# ==========================================
# Inspect allocations
# ==========================================

allocations = Profile.Allocs.fetch().allocs

sort!(allocations; by=a -> a.size, rev=true)

println("\n=== WORKSPACE ALLOCATION PROFILE ===")

println("Allocations captured: ", length(allocations))
println("Total bytes captured: ",
    sum(a.size for a in allocations))

println("\nLargest allocations:")

for (i, allocation) in enumerate(
    first(allocations, min(15, length(allocations)))
)
    println(
        "\n[$i] ",
        allocation.size, " bytes",
        " | Type: ", allocation.type
    )

    if !isempty(allocation.stacktrace)
        println("  Origin: ", first(allocation.stacktrace))
    end
end
