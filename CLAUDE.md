# akara-ocr

## Build & Test
- Build: make build
- Test: make test
- Language: Go

## Instructions
- Read SPEC.md for full requirements
- Implement all functionality described in SPEC.md
- Write real tests that pass
- Run make test before finishing

## Architecture

Entry point is `main.go` (Cobra CLI). Two subcommands: `serve` (`cmd/server/`) and `bench` (`cmd/bench/`).

Data flow for inference:
1. HTTP POST /v1/recognize → `internal/api/rest.go`
2. Base64 decode + image preprocess → `internal/inference/preprocess.go` → `[1,28,28]` float32 tensor
3. Budget string → `internal/router/sla.go` → SLA struct
4. Router selects cheapest model satisfying SLA → `internal/router/model_router.go`
5. Model forward pass → `internal/inference/engine.go` using ops in `internal/inference/tensor.go`
6. Energy recorded → `internal/router/energy_tracker.go`
7. Result returned as JSON

Model kinds: `cnn-small` (2 conv layers, 0.94 accuracy, 0.5W), `cnn-base` (3 conv layers, 0.972, 1.0W), `cnn-large` (3 conv layers, 0.988, 2.0W). Weights use He initialization with a fixed LCG seed.

Config is loaded from env vars in `internal/config/config.go`. Model registry is in `internal/models/registry.go`.

## Patterns

- **Error handling**: functions return `(value, error)`; HTTP handlers write JSON error responses with appropriate status codes
- **Naming**: packages are lowercase single words; exported types use PascalCase; internal helpers are unexported camelCase
- **Concurrency**: `EnergyTracker` uses `sync/atomic` for request count and `sync.Mutex` for energy totals; `Registry` uses `sync.RWMutex`
- **Tests**: table-driven tests using `testing.T`; synthetic image generation via LCG for reproducibility; benchmark runner in `internal/benchmark/runner.go`
- **No external ML deps**: all tensor ops (Conv2D, MaxPool2D, Linear, ReLU, Softmax) are implemented in `internal/inference/tensor.go`

## Common Tasks

- Add a new model variant: implement the `Model` interface in `internal/inference/engine.go`, register in `internal/models/registry.go`
- Add a new SLA preset: add to `internal/router/sla.go` and extend `ParseBudget`
- Add a new API endpoint: add route and handler in `internal/api/rest.go`
- Fix a routing bug: look in `internal/router/model_router.go` (`Select` method)
- Fix a preprocessing bug: look in `internal/inference/preprocess.go`
- Run tests: make test
