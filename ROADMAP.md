# Syntheris: Development Roadmap

> **Mission:** Build a locally operable, useful personal AI while learning and implementing the underlying language-model engineering, from statistical modeling in Julia to a production application.
>
> **Roadmap baseline:** November 19, 2026  
> **Last progress update:** November 23, 2026  
> **Current focus:** Phase 4 (Julia dataset discovery, manifests, evaluation) and preparation for the Syntheris-0.2 MLP; the neural bigram training/generation milestone is complete.  
> **Primary ML language:** Julia  
> **Supporting stack:** Python/PyTorch, Rust, D, Go (Fiber v3), TypeScript/SvelteKit, PostgreSQL

## Status legend

- `[x]` **Completed / demonstrated**, based on reported commands, code reviews, experiment output, and testing history. These are **not** results of a fresh checkout or full-repository audit.
- `[ ]` **Not yet completed or verified**. Partially implemented features remain unchecked where the full stated requirement has not been met.
- A phase is complete only when its **exit criteria** are demonstrated; finishing a prototype does not satisfy a production release gate.
- **Model names** (`Syntheris-0.0`, `-0.1`, `-0.2`, etc.) identify architecture generations. **Release gates** (`Syntheris v0.1`, `v0.5`, `v1.0`) identify system-level deliverables. They are not interchangeable.

## Progress snapshot — November 23, 2026

| Area | Latest supported progress |
| --- | --- |
| **Julia tests** | **162 passing assertions**, as reported after the neural autoregressive-generation tests. The first corpus experiment was also run successfully. |
| **Statistical model (Syntheris-0.0)** | Character vocabulary, bigram counts/probabilities, sampling, generation, and log-likelihood evaluation; first preserved generation begins **“Whinje”**. |
| **Neural model (Syntheris-0.1)** | Trainable character-level neural bigram with embeddings, logits, stable cross-entropy, Zygote gradients, SGD, a multi-epoch trainer, and seeded token sampling/generation. |
| **First neural experiment** | Original **abstract**, **45** vocabulary characters, **1,087** training pairs, **16** embedding dimensions, **1,485** trainable parameters, **5** epochs, `0.01f0` SGD; fixed-parameter corpus loss **9.629697 → 2.726427**. Training-corpus loss only; no held-out evaluation. |
| **Experiment history** | First neural run reported writing `research/experiments/history/syntheris-0.1-first-neural-generation.md`, including generated text and comparison with “Whinje”. |
| **Dataset library** | `datasets/raw/{general,physics,mathematics,linguistics}`, `processed`, `manifests`, and `splits` established; the user added the full `raw/physics/galactic_evolution.txt` review (**7,176 characters**, **65 distinct characters**, **7,175 adjacent pairs**). **Not yet used for a new verified training run.** |
| **Neural Observatory** | Standalone interactive SVG/HTML architecture explorer and subsequent version-aware timeline/comparison prototype, reviewed by the user. The displayed actual neural-bigram configuration is **45 tokens / 1,485 parameters**; future architectures are *previews*. |
| **Accelerators** | PyTorch/CUDA previously verified; CUDA.jl GPU matrix multiplication reported working on the RTX 5070. OpenVINO simple-model execution on the Intel NPU was also demonstrated. Full Julia GPU model training remains outstanding. |

**Current release status:** `Syntheris-0.1` (model architecture) has trained and generated text. **`Syntheris v0.1` (system release) is NOT yet complete**, because saved/reloaded model artifacts and fresh-process inference have not been demonstrated.

---

## Release targets

| Release | Milestone | Definition of done |
| --- | --- | --- |
| **v0.1 — First Intelligence** | Original trained language model | Train a Julia neural language model, generate text from prompts, persist and reload model artifacts, and run inference in a fresh process. |
| **v0.5 — Integrated AI System** | Complete interactive app | Integrate model inference, backend API, PostgreSQL, and SvelteKit frontend; support streamed conversations and persistence. |
| **v1.0 — Operational Personal AI** | Dependable local personal AI | Deliver reliable chat, approved persistent memory, permissioned tools, recovery, security, automated testing, and reproducible local deployment. |

> **Model-capability caveat:** A compact transformer trained from scratch proves the training and inference systems work, but does **not** automatically make a useful conversational assistant. If needed, the operational assistant can use a compatible pretrained open-weight model or fine-tuned model while Syntheris's original scratch-trained models continue developing.

## Phase 0 — Project foundations

**Goal:** Establish a functional multi-language development environment.

### Architecture

- [x] Establish Syntheris as an independent LLM and personal AI project.
- [x] Define component responsibilities for Julia, Python, Rust, D, Go, and TypeScript.
- [x] Establish the initial monorepo architecture.
- [x] Create the Julia `core/SyntherisML` package.
- [x] Preserve the Python/PyTorch implementation as a reference.
- [ ] Write an architecture document describing component boundaries and communication.
- [ ] Establish consistent development, build, and test commands.
- [ ] Create a central project configuration system.

### Development infrastructure

- [x] Verify PyTorch GPU/CUDA matrix operations.
- [x] Verify the Rust workspace builds and tests.
- [x] Verify the initial Rust inference demonstration runs.
- [x] Verify the D data-tools scaffold executes.
- [x] Verify the PostgreSQL database is healthy.
- [x] Confirm Julia CUDA.jl GPU matrix multiplication works with the RTX 5070 (reported after correcting the CUDA library-path environment).
- [x] Demonstrate simple model execution on the Intel NPU through OpenVINO (research proof of concept; not the Julia trainer).
- [x] Initialize the standalone Go API module and pin Fiber v3.
- [ ] Set up automated tests for all active project components.
- [ ] Document development environment installation.

**Exit criteria:** Every required component can be built and tested reproducibly.

---

## Phase 1 — Statistical language modeling in Julia

**Goal:** Complete a fully functioning bigram language model.

### Character processing

- [x] Implement `build_vocabulary`.
- [x] Implement `encode`.
- [x] Implement `decode`.
- [x] Test character-to-integer mappings.
- [x] Test encoding and decoding consistency.

### Bigram modeling

- [x] Implement `build_bigram_counts`.
- [x] Implement `calculate_probabilities`.
- [x] Implement `sample_next_char`.
- [x] Verify the Julia package test suite (**latest reported: 162 passing assertions**, covering statistical and neural components).
- [x] Complete the autoregressive loop in `generate_text`.
- [x] Handle characters without available transitions (including missing/empty transitions).
- [x] Support configurable generation length.
- [ ] Add explicit RNG/seed support to **statistical** bigram generation (the first “Whinje” sample's seed was not recorded; neural generation has seeded RNG support).
- [x] Stop when the requested length is reached or no transition can be sampled (not an EOS-token mechanism).
- [ ] Add repeated stochastic-generation / empirical frequency tests.

### Evaluation and usability

- [x] Split text into training and validation datasets.
- [x] Implement log-likelihood / average negative-log-likelihood evaluation.
- [x] Demonstrate a Julia script-based statistical-generation experiment (`research/experiments/first_bigram.jl`).
- [x] Preserve the original statistical generation as a historical comparison (“Whinje”).
- [ ] Complete statistical-model cross-entropy/perplexity reporting (stable cross-entropy exists for the **neural** model; perplexity reporting is pending).
- [ ] Save and reload vocabulary and bigram probabilities.
- [ ] Document and test the statistical limitations of bigram models systematically.

**Exit criteria:** Syntheris can learn bigram probabilities from a text corpus, generate complete character sequences, and evaluate its results. **Core milestone demonstrated**; the remaining statistical reproducibility and artifact tasks are hardening work.

**Milestone achieved:** First working text generator and historically preserved “Whinje” output.

---

## Phase 2 — First neural language model

**Goal:** Build Syntheris's first trainable neural network.

### Syntheris-0.1 — Neural bigram fundamentals

- [x] Implement learnable token embeddings, output weights, and bias parameters (`initialize_embeddings`, `get_embedding`, `initialize_output_layer`).
- [x] Implement `forward_logits`, stable `softmax`, and next-token probabilities.
- [x] Convert character text into input/target **integer token arrays** (`build_training_pairs`); tensorized minibatches are later work.
- [x] Implement stable `logsumexp` / cross-entropy loss and neural loss tests.
- [x] Implement Zygote logit, bias, weight, and embedding gradients; verify against known analytical values.
- [x] Implement combined `model_gradients` for all parameter collections.
- [x] Implement non-mutating `sgd_bias_step`, `sgd_model_step`, and complete `train_step`.
- [x] Implement multi-epoch online-SGD training with per-epoch loss history (`train_epochs`).
- [x] Verify loss decreases on a controlled repeated-example training run and on the original abstract corpus.
- [x] Implement seeded stochastic next-token sampling and autoregressive neural token generation; test both.
- [x] Run Syntheris-0.1's first recorded training/generation experiment on the original abstract; write an experiment-history Markdown report.
- [ ] Demonstrate deliberate near-zero-loss overfitting of a tiny batch with an explicit criterion.
- [ ] Measure held-out neural-bigram validation loss and perplexity.
- [ ] Serialize and reload all neural-bigram parameters, vocabulary, and run configuration.

### Syntheris-0.2 — Multi-character MLP n-gram (planned)

- [ ] Choose a context-window length and build sliding-window input/target examples.
- [ ] Concatenate learned token embeddings for multiple previous characters.
- [ ] Implement a nonlinear hidden layer (e.g., `tanh`, GELU, or ReLU) and output projection.
- [ ] Train and evaluate against the neural-bigram baseline using comparable splits.
- [ ] Generate, inspect, and archive first MLP text and loss curves.
- [ ] Add actual MLP architecture metadata to the Neural Observatory.

> **Illustrative configuration only:** a 45-token vocabulary, 8-character context, 16-dimensional embeddings, and a 128-unit hidden layer yield **23,037** trainable parameters. No MLP has yet been trained.

### Syntheris-0.3 — GRU / recurrent study (optional, planned)

- [ ] Implement a recurrent hidden state and gated recurrent cell (GRU).
- [ ] Implement sequence training and recurrent text generation.
- [ ] Measure loss and generation differences from the MLP.
- [ ] Add recurrent-state visualizations and archive an experiment.

> **Illustrative configuration only:** one 128-unit GRU layer with 16-dimensional embeddings and a 45-token vocabulary has approximately **62,589** trainable parameters (specific bias convention assumed).

### Syntheris-0.4 — Decoder-only transformer (planned)

- [ ] Design the first compact transformer architecture.
- [ ] Implement token embeddings.
- [ ] Implement positional information.
- [ ] Implement query, key, and value projections.
- [ ] Implement causal self-attention.
- [ ] Implement multi-head attention.
- [ ] Implement feed-forward layers.
- [ ] Implement normalization and residual connections.
- [ ] Build a complete transformer block.
- [ ] Stack multiple transformer blocks.
- [ ] Implement the final language-model prediction head.
- [ ] Verify tensor dimensions throughout the model.
- [ ] Verify causal masking prevents access to future tokens.
- [ ] Test the forward pass and gradients.

> **Illustrative configuration only:** two decoder blocks, model width 128, four attention heads, context length 128, and a 45-token vocabulary give approximately **424,749** trainable parameters under the stated positional-embedding / output-head assumptions.

**Exit criteria:** A decoder-only transformer can predict next-token probabilities, and training updates its parameters successfully. **Not yet met**; the demonstrated milestone is the neural bigram.

**Milestone (future):** Syntheris's first original transformer.

---

## Phase 3 — Model training and checkpointing

**Goal:** Train, save, reload, and run the original model.

### Training engine

- [ ] Build reproducible minibatches and dataset shuffling.
- [x] Implement a baseline configurable **neural-bigram online-SGD** training loop (epochs and learning rate).
- [x] Record per-epoch online loss and fixed-parameter before/after training-corpus loss for the first experiment.
- [ ] Add AdamW or another configurable optimizer (currently online SGD only).
- [ ] Add learning-rate scheduling.
- [ ] Add gradient clipping.
- [ ] Track both **training and held-out validation** loss across epochs.
- [ ] Establish a configuration format for model hyperparameters.
- [ ] Implement Julia GPU training where supported.
- [ ] Profile GPU memory consumption.
- [ ] Add gradient accumulation if required.
- [ ] Add mixed-precision training when stable.
- [ ] Detect NaN and infinite losses.

### Model artifacts

- [ ] Save model parameters.
- [ ] Save vocabulary and tokenizer configuration.
- [ ] Save optimizer and training state.
- [x] Write initial training metadata, hyperparameters, loss history, and generated text to a Markdown **research history report** (not a resumable model checkpoint).
- [ ] Reload a trained model into a fresh process.
- [ ] Resume interrupted training.
- [ ] Introduce versioned checkpoints.

### Inference

- [x] Generate from a supplied **starting token** with the trained neural bigram (not general text-prompt conditioning).
- [x] Sample a neural-bigram next token using a provided RNG.
- [x] Implement autoregressive neural-bigram token generation.
- [x] Support configurable neural-bigram generation length.
- [x] Decode generated character IDs back into text.
- [x] Run a noninteractive local Julia experiment script that prints training metrics and generated text.
- [ ] Accept arbitrary text prompts through a generation interface.
- [ ] Integrate full prompt encoding and context handling into generation.
- [ ] Run transformer inference.
- [ ] Support temperature, top-k, and top-p sampling.
- [ ] Provide a local **interactive** command-line interface.

**Exit criteria:** A model trained in Syntheris can be saved, restarted, loaded, and used to generate text without requiring another AI service.

**Release gate: `Syntheris v0.1` — OPEN.** Model training/generation has been demonstrated, but checkpoint serialization, fresh-process loading, and prompt-based inference remain incomplete.

---

## Phase 4 — Dataset engineering and production tokenization

**Goal:** Build reliable, reusable pipelines for training data.

### Dataset library and Julia pipeline (current sprint)

- [x] Create `datasets/raw/general`, `raw/physics`, `raw/mathematics`, and `raw/linguistics`.
- [x] Create `datasets/processed`, `datasets/manifests`, and `datasets/splits`.
- [x] Add the full user-authored galactic evolution review as `datasets/raw/physics/galactic_evolution.txt`.
- [x] Capture an initial descriptive snapshot of that source: **7,176 Unicode characters**, **7,199 UTF-8 bytes**, **1,204 whitespace-separated words**, **65 unique characters**, **7,175 adjacent pairs**. This is an observed dataset summary, **not** an automated manifest pipeline.
- [ ] Implement and test recursive `.txt` discovery in Julia (`src/data/datasets.jl` / `discover_datasets`). **Current lesson; not yet reported complete.**
- [ ] Create source/provenance/license/checksum manifests (including SHA-256 and text statistics).
- [ ] Implement deterministic, Unicode-safe text loading and non-destructive preprocessing.
- [ ] Create leakage-aware train/validation/test data splits and version them. A single document alone is not sufficient for a strong generalization claim.
- [ ] Train Syntheris-0.1 on the **full review**, evaluate appropriately, and archive a *new* experiment without overwriting the original abstract baseline.
- [ ] Connect dataset versions and manifests to the Neural Observatory and model checkpoints.

> **Pipeline ownership:** Julia is the immediate learning/prototype path. The following D/Rust work remains a planned production data/tokenizer pipeline; Julia's character tokenizer does not complete the Rust BPE tasks.

### D language: Data processing

- [ ] Implement ingestion of TXT, Markdown, and JSONL datasets.
- [ ] Track dataset sources, permissions, and licenses.
- [ ] Normalize text encodings.
- [ ] Normalize formatting and whitespace.
- [ ] Implement duplicate detection.
- [ ] Implement basic quality filtering.
- [ ] Detect and exclude sensitive information and secrets.
- [ ] Create document-level training/validation/test splits.
- [ ] Generate corpus statistics.
- [ ] Support large datasets through streaming and chunked processing.
- [ ] Create repeatable, versioned dataset builds.
- [ ] Write D unit and integration tests.

### Rust: Tokenization

- [ ] Design the production tokenizer interface.
- [ ] Implement or integrate a subword tokenizer, initially BPE.
- [ ] Train a tokenizer vocabulary.
- [ ] Define special tokens and their meanings.
- [ ] Implement encoding and decoding.
- [ ] Handle Unicode correctly.
- [ ] Save and reload tokenizer artifacts.
- [ ] Ensure deterministic token IDs.
- [ ] Benchmark tokenizer throughput.
- [ ] Expose tokenizer functionality to Julia.
- [ ] Test consistency between training and inference tokenization.

### Integration

- [ ] Convert cleaned datasets into tokenized training sequences.
- [ ] Implement efficient sharded dataset storage.
- [ ] Support dataset streaming during training.
- [ ] Rebuild and retrain the model using the improved tokenizer.
- [ ] Track dataset and tokenizer versions alongside checkpoints.

**Exit criteria:** Raw permitted text can be reproducibly transformed into clean, tokenized training data.

---

## Phase 5 — Model capability and evaluation

**Goal:** Progress from technical text generation toward useful responses.

### Model improvement

- [ ] Train a more capable model on the improved dataset.
- [ ] Experiment with vocabulary size.
- [ ] Experiment with context length.
- [ ] Compare transformer depth, width, and attention configurations.
- [ ] Profile training throughput and memory.
- [ ] Complete a **data-backed** model configuration comparison system (initial observatory version previews and visual side-by-side comparisons exist).
- [ ] Build a repeatable prompt-based evaluation suite.
- [ ] Measure validation loss and perplexity.
- [ ] Measure practical response quality.
- [ ] Evaluate basic reasoning, coding, and conversational behavior.
- [ ] Check for training-data contamination of evaluation samples.

### Neural Observatory and research lineage

- [x] Build an initial standalone SVG/HTML neural architecture viewer (node inspection, connection highlighting, zoom/pan, and parameter breakdown).
- [x] Create a version-aware evolution timeline and side-by-side **architecture preview**; distinguish trained model versions from planned MLP/GRU/Transformer concepts.
- [x] Correct the neural-bigram display to the recorded **45-token / 1,485-parameter** architecture.
- [x] Preserve and display the first statistical “Whinje” generation, the first neural generation, and reported loss history.
- [ ] Verify the model-metadata exporter and visualization-generator integration in the actual local repository (the standalone HTML preview was browser-tested; this does not prove every Julia exporter path).
- [ ] Load and inspect actual weights, gradients, and activations from trained checkpoints.
- [ ] Save per-epoch parameter/activation snapshots and implement a training-time slider.
- [ ] Link dataset manifests, evaluation metrics, run IDs, and checkpoints to each model's visualization.
- [ ] Add transformer attention-head heatmaps once attention layers exist.

### Assistant-oriented models

- [ ] Define an instruction-following dataset format.
- [ ] Define a consistent chat-message template.
- [ ] Investigate supervised instruction fine-tuning.
- [ ] Evaluate using a compatible locally hosted open-weight base model as a practical assistant baseline.
- [ ] Experiment with LoRA/QLoRA fine-tuning when appropriate.
- [ ] Compare scratch-trained and fine-tuned model capabilities.
- [ ] Establish explicit quality thresholds for promoting model versions.

**Exit criteria:** Syntheris has measurable, repeatable evidence of improving model quality, and a selected model capable of supporting the intended assistant experience.

---

## Phase 6 — Inference engine and backend integration

**Goal:** Expose Syntheris through a reliable local service.

### Rust: Inference engine

- [ ] Define a stable model-worker interface.
- [ ] Integrate the production tokenizer.
- [ ] Implement reliable model loading.
- [ ] Define a compatible weight interchange format.
- [ ] Establish numerical parity against the reference implementation.
- [ ] Implement generation and sampling.
- [ ] Implement token streaming.
- [ ] Implement KV caching.
- [ ] Optimize inference memory usage.
- [ ] Measure latency and tokens per second.
- [ ] Investigate quantization.
- [ ] Add inference regression tests.

### Go: Fiber backend

- [ ] Add the API entry point and verify the application build.
- [ ] Define backend configuration and dependency management.
- [ ] Implement a health endpoint.
- [ ] Implement model discovery and selection.
- [ ] Implement a chat request endpoint.
- [ ] Implement streaming responses through SSE.
- [ ] Add request cancellation.
- [ ] Add input validation and generation limits.
- [ ] Add structured error responses.
- [ ] Implement inference-worker lifecycle management.
- [ ] Add operational logging and request metrics.
- [ ] Test backend and model-worker communication.

**Exit criteria:** A request sent to the backend produces a model-generated response through a stable interface.

---

## Phase 7 — Web interface and conversation storage

**Goal:** Give Syntheris its own interactive application.

### SvelteKit + TypeScript

- [ ] Create the main application shell.
- [ ] Build the conversational interface.
- [ ] Connect the frontend to the backend API.
- [ ] Display streamed model responses.
- [ ] Support multi-turn conversations.
- [ ] Implement chat creation and deletion.
- [ ] Implement conversation navigation.
- [ ] Implement generation cancellation.
- [ ] Implement response regeneration.
- [ ] Add model-selection controls.
- [ ] Add generation settings.
- [ ] Add loading and error states.
- [ ] Add responsive layouts and accessibility support.

### PostgreSQL

- [ ] Design conversations and messages tables.
- [ ] Design model registry and configuration tables.
- [ ] Implement database migrations.
- [ ] Persist conversations and messages.
- [ ] Restore previous conversations.
- [ ] Store generation metadata.
- [ ] Support message and conversation deletion.
- [ ] Add data export functionality.
- [ ] Add database integration tests.

**Exit criteria:** Syntheris can be used in a web browser, stream responses, and preserve conversations across application restarts.

**Release gate: `Syntheris v0.5`**

---

## Phase 8 — Persistent memory and personal AI

**Goal:** Transform the chat application into a stateful assistant.

### Memory

- [ ] Define short-term and long-term memory behavior.
- [ ] Design the persistent memory schema.
- [ ] Implement controlled memory creation.
- [ ] Implement memory retrieval.
- [ ] Implement conversation summarization.
- [ ] Implement context-window management.
- [ ] Support relevant past-context retrieval.
- [ ] Evaluate embeddings and semantic search.
- [ ] Investigate pgvector for PostgreSQL.
- [ ] Support user memory inspection, editing, and deletion.
- [ ] Add tests for retrieval relevance and memory accuracy.

### Tool execution

- [ ] Define a structured tool-calling protocol.
- [ ] Create a tool registry.
- [ ] Implement tool invocation and result processing.
- [ ] Add a tool permission and approval system.
- [ ] Add filesystem tools with restricted access.
- [ ] Add optional external API integrations.
- [ ] Add timeouts and resource limits.
- [ ] Add tool execution logs.
- [ ] Defend against prompt injection and unauthorized actions.
- [ ] Test multi-step tool workflows.

### Personal assistant behavior

- [ ] Implement system instructions and configurable assistant personality.
- [ ] Maintain conversation continuity.
- [ ] Implement memory-aware prompt construction.
- [ ] Support tool-assisted responses.
- [ ] Add transparent tool-action reporting.
- [ ] Evaluate assistant usefulness across representative tasks.

**Exit criteria:** Syntheris can remember approved information, use relevant context from previous conversations, and execute permitted tools without unrestricted system access.

---

## Phase 9 — Reliability, security, and deployment

**Goal:** Make Syntheris dependable enough for everyday operation.

### Testing

- [ ] Establish unit tests for all critical components.
- [ ] Establish full-stack integration tests.
- [ ] Establish end-to-end chat tests.
- [ ] Test model loading after cold startup.
- [ ] Test interrupted requests.
- [ ] Test corrupt or missing checkpoints.
- [ ] Test database disconnections.
- [ ] Test resource exhaustion.
- [ ] Create model quality regression tests.
- [ ] Add continuous integration checks.

### Infrastructure

- [ ] Containerize deployable components.
- [ ] Configure local orchestration with Docker Compose.
- [ ] Implement service health checks.
- [ ] Implement clean startup and shutdown.
- [ ] Add structured monitoring and resource metrics.
- [ ] Introduce checkpoint and database backups.
- [ ] Test data restoration.
- [ ] Implement model version rollback.
- [ ] Document minimum hardware requirements.
- [ ] Verify operation within available GPU and system memory.

### Privacy and security

- [ ] Establish authentication if network access is enabled.
- [ ] Protect credentials and configuration secrets.
- [ ] Implement API authorization.
- [ ] Sanitize logs and protect private conversation data.
- [ ] Apply data retention and deletion policies.
- [ ] Secure tool execution.
- [ ] Audit dependency and model licensing requirements.
- [ ] Document dataset provenance and privacy practices.

### Documentation and release

- [ ] Write complete installation instructions.
- [ ] Write architecture and component documentation.
- [ ] Document the training process.
- [ ] Document model evaluation methodology.
- [ ] Write API documentation.
- [ ] Document common troubleshooting procedures.
- [ ] Create a reproducible release process.
- [ ] Pass a complete fresh-install acceptance test.
- [ ] Tag and publish Syntheris v1.0.

**Exit criteria:** Syntheris operates as a dependable personal AI application, with tested persistence, recovery, security boundaries, and reproducible setup.

**Release gate: `Syntheris v1.0`**

---

## Phase 10 — Advanced research and future expansion

**Goal:** Develop Syntheris beyond its initial operational release.

> These tasks are aspirational, **not prerequisites** for v1.0.

- [ ] Investigate efficient Julia-native GPU training kernels.
- [ ] Benchmark Julia training against the PyTorch reference.
- [ ] Optimize Rust inference kernels and memory allocation.
- [ ] Investigate speculative decoding and advanced caching.
- [ ] Explore larger context windows.
- [ ] Explore distributed and multi-GPU training.
- [ ] Experiment with preference optimization.
- [ ] Build scientific computation tools and workflows.
- [ ] Connect Julia simulations and computational physics research.
- [ ] Evaluate multimodal architectures.
- [ ] Explore speech input and output.
- [ ] Investigate agent planning and task decomposition.
- [ ] Implement advanced retrieval and knowledge organization.
- [ ] Experiment with new language-model architectures.
- [ ] Maintain reproducible research notebooks and benchmarks.

---

## Syntheris v1.0 — Final release acceptance checklist

Syntheris is considered **operational** when all of the following hold:

- [ ] A supported model can be initialized and loaded without manual code changes.
- [ ] A user can submit prompts and receive streamed responses.
- [ ] The selected model meets defined quality targets.
- [ ] Conversations persist across restarts.
- [ ] Approved long-term memories can be saved, retrieved, and deleted.
- [ ] Authorized tools can execute with appropriate permission controls.
- [ ] Critical tests pass across the application.
- [ ] The system recovers predictably from common failures.
- [ ] The application can be deployed from documented instructions.
- [ ] Model and database artifacts can be backed up and restored.
- [ ] The complete system can run on its designated hardware.

**All acceptance criteria met → SYNTHERIS v1.0 OPERATIONAL.**

---

## Current sprint — Next five coding challenges (updated November 23, 2026)

1. [ ] Implement `discover_datasets(directory)::Vector{String}` in `core/SyntherisML/src/data/datasets.jl`; handle recursive traversal, case-insensitive `.txt`, sorted absolute paths, empty folders, and missing paths; run the proposed test set.
2. [ ] Build an initial Julia dataset manifest generator: source, category, permission/license, SHA-256 hash, Unicode character counts, UTF-8 bytes, and document/version identifiers.
3. [ ] Implement safe UTF-8 dataset loading and reproducible, leakage-aware train/validation/test splitting; define an honest evaluation strategy for a corpus that currently consists of one document.
4. [ ] Run a **new** Syntheris-0.1 experiment on `datasets/raw/physics/galactic_evolution.txt`; record seed, input hash, metrics, generation, and comparison to the original abstract-based history entry without overwriting it.
5. [ ] Begin **Syntheris-0.2 MLP n-gram** lessons: context-window construction, an initial nonlinear hidden layer, unit tests, and a corresponding actual-architecture Observatory entry.

### Recently completed sprint milestones

- [x] Finish the statistical autoregressive generator and preserve the first “Whinje” sample.
- [x] Implement Julia character tokenization, train/validation splitting, and bigram likelihood evaluation.
- [x] Build and test neural-bigram embeddings, logits, stable loss, full backpropagation, and SGD.
- [x] Implement and test a complete train step, multi-epoch trainer, seeded sampling, and autoregressive neural generation (**162 reported passing assertions**).
- [x] Train Syntheris-0.1 on the original abstract, generate its first neural sample, and report **9.629697 → 2.726427** fixed-parameter training-corpus loss.
- [x] Create the initial Neural Observatory and version-evolution comparison prototype.

## Roadmap maintenance

- Tick a box only after its implementation is demonstrated or its verification test passes. This document includes user-reported progress and does **not** claim an independent fresh checkout audit.
- Record significant milestones in Git commits or release tags.
- Update this file when architecture decisions or dependencies change.
- Keep Phase 10 research separate from v1.0 blockers so ambitious experiments do not indefinitely delay an operational release.
- For repeated tasks (e.g., several model backends), attach test evidence to the relevant GitHub issue or PR rather than checking an item based on intention alone.
