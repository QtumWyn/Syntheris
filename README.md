# Syntheris

Syntheris is an artificial intelligence engineering and research project.

## Goals

1. Build and train original language models from first principles.
2. Develop a persistent, customizable personal AI assistant.
3. Research experimental neural-network architectures.
4. Explore high-performance native inference and numerical computing.

## Technology Stack

- Python + PyTorch: Model development and training
- Rust: Tokenization and inference
- D: Dataset utilities and numerical research
- Go + Fiber v3: API and orchestration
- SvelteKit + TypeScript: Frontend
- PostgreSQL: Persistent storage

## Project Modules

- `core/SyntherisML` - Julia neural-network architectures, training, and numerical optimization
- `native/tokenizer` - Rust tokenizer
- `native/inference` - Rust inference engine
- `native/data-tools` - D data utilities
- `apps/api` - Go/Fiber orchestration API
- `apps/web` - SvelteKit frontend
- `infrastructure` - Database infrastructure
- `research` - Experimental architectures and benchmarks
- `datasets` - Local training datasets
- `checkpoints` - Saved model weights

## API scaffold

`apps/api` is a standalone Go module (Go 1.26+) with Fiber v3 pinned.
Run `go mod download` from that directory to fetch dependencies. There is
no server or entry point yet.
