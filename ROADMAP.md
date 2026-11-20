# Syntheris: Development Roadmap

> **Mission:** Build a locally operable, useful personal AI while learning and implementing the underlying language-model engineering, from statistical modeling in Julia to a production application.
>
> **Roadmap baseline:** November 19, 2026  
> **Current focus:** Phase 1 — Julia bigram text generation  
> **Primary ML language:** Julia  
> **Supporting stack:** Python/PyTorch, Rust, D, Java (Nycteris), TypeScript/SvelteKit, PostgreSQL

## Status legend

- `[x]` **Previously completed or verified**, based on reported project progress (not a fresh repository audit).
- `[ ]` **Not yet completed or verified**.
- A phase is complete only when its **exit criteria** are demonstrated.
- The `v0.1`, `v0.5`, and `v1.0` gates represent increasingly useful releases, not model parameter counts.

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
- [x] Define initial responsibilities for Julia, Python, Rust, D, Java, and TypeScript.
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
- [ ] Confirm Julia GPU acceleration works with the RTX 5070.
- [ ] Resolve the previously reported Java/Gradle setup blocker.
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
- [x] Verify the existing Julia test suite (**last reported: 22 passing tests**).
- [x] Complete the autoregressive loop in `generate_text`.
- [ ] Handle characters without available transitions.
- [ ] Support configurable generation length.
- [ ] Add reproducible random generation with configurable seeds.
- [ ] Add appropriate stopping conditions.
- [ ] Test repeated stochastic generation.

### Evaluation and usability

- [x] Split text into training and validation datasets.
- [x] Implement log-likelihood evaluation.
- [ ] Calculate cross-entropy and perplexity.
- [ ] Save and reload vocabulary and bigram probabilities.
- [ ] Provide a simple Julia command-line demonstration.
- [ ] Document the statistical limitations of bigram models.

**Exit criteria:** Syntheris can learn bigram probabilities from a text corpus, generate complete character sequences, and evaluate its results.

**Milestone:** First working text generator.

---

## Phase 2 — First neural language model

**Goal:** Build Syntheris's first trainable neural network.

### Neural network fundamentals

- [ ] Implement a learnable neural bigram model.
- [ ] Convert training sequences into input and target tensors.
- [ ] Implement or integrate cross-entropy loss.
- [ ] Implement automatic differentiation and gradient updates.
- [ ] Train on a small text dataset.
- [ ] Verify training loss decreases.
- [ ] Verify a small batch can deliberately be overfitted.
- [ ] Add neural model generation.

### Decoder-only transformer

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

**Exit criteria:** A decoder-only transformer can predict next-token probabilities, and training updates its parameters successfully.

**Milestone:** Syntheris's first original transformer.

---

## Phase 3 — Model training and checkpointing

**Goal:** Train, save, reload, and run the original model.

### Training engine

- [ ] Build reproducible data batches.
- [ ] Implement a configurable training loop.
- [ ] Configure the optimizer (initially AdamW).
- [ ] Add learning-rate scheduling.
- [ ] Add gradient clipping.
- [ ] Track training and validation loss.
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
- [ ] Save training metadata and metrics.
- [ ] Reload a trained model into a fresh process.
- [ ] Resume interrupted training.
- [ ] Introduce versioned checkpoints.

### Inference

- [ ] Accept an input prompt.
- [ ] Encode it into model tokens.
- [ ] Run transformer inference.
- [ ] Sample the next token.
- [ ] Implement autoregressive token generation.
- [ ] Support temperature, top-k, and top-p sampling.
- [ ] Support configurable maximum generation length.
- [ ] Decode tokens back into text.
- [ ] Provide a local interactive command-line interface.

**Exit criteria:** A model trained in Syntheris can be saved, restarted, loaded, and used to generate text without requiring another AI service.

**Release gate: `Syntheris v0.1`**

---

## Phase 4 — Dataset engineering and production tokenization

**Goal:** Build reliable, reusable pipelines for training data.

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
- [ ] Develop a model configuration comparison system.
- [ ] Build a repeatable prompt-based evaluation suite.
- [ ] Measure validation loss and perplexity.
- [ ] Measure practical response quality.
- [ ] Evaluate basic reasoning, coding, and conversational behavior.
- [ ] Check for training-data contamination of evaluation samples.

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

### Java: Nycteris backend

- [ ] Establish the Java application build.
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

## Current sprint — Next five coding challenges

1. [ ] Complete `generate_text` in `core/SyntherisML/src/models/bigram.jl` so generated characters feed back into the context.
2. [ ] Add tests for generation length, unavailable transitions, and deterministic randomness.
3. [ ] Add train/validation splits and cross-entropy evaluation.
4. [ ] Build a trainable neural bigram model with Julia automatic differentiation.
5. [ ] Start transformer embeddings and causal attention, with targeted tensor-shape tests.

## Roadmap maintenance

- Tick a box only after its implementation is demonstrated or its verification test passes.
- Record significant milestones in Git commits or release tags.
- Update this file when architecture decisions or dependencies change.
- Keep Phase 10 research separate from v1.0 blockers so ambitious experiments do not indefinitely delay an operational release.
- For repeated tasks (e.g., several model backends), attach test evidence to the relevant GitHub issue or PR rather than checking an item based on intention alone.
