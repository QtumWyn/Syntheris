using SyntherisML

dataset_path = "datasets/raw/physics/galactic_evolution.txt"
manifest_path = "datasets/manifests/galactic_evolution.toml"

manifest = SyntherisML.create_dataset_manifest(
    dataset_path,
    "physics",
    "User-authored galactic evolution literature review",
    "unknown"
)

saved = SyntherisML.save_dataset_manifest(manifest, manifest_path)

loaded = SyntherisML.load_dataset_manifest(manifest_path)

verified = SyntherisML.verify_dataset_manifest(manifest_path)

println("All Good?: $verified")
println("Subject: $(loaded["subject"])")
println("Characters: $(loaded["characters"])")
println("SHA-256: $(loaded["sha256"])")
println("All Good?: $verified")