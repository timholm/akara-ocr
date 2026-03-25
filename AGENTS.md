# akara-ocr

## Overview

Akara-OCR is an energy-aware OCR inference server for Myanmar digit recognition, targeting fintech and government digitization use cases in Southeast Asia where mainstream OCR APIs lack regional script support. It embeds three CNN models (small/base/large) and auto-selects the most energy-efficient model that satisfies a caller's accuracy/latency/energy budget per request. Deployed as a single static binary exposing a REST API with per-request energy tracking.

## Quick Start

```
make build
make test
./bin/akara-ocr --help
```

Start the server:
```
./bin/akara-ocr serve --addr :8080 --budget balanced
```

Run benchmarks:
```
./bin/akara-ocr bench --samples 50
```

## Key Files

| File | Description |
|------|-------------|
| `main.go` | CLI entry point; registers serve and bench subcommands via Cobra |
| `cmd/server/server.go` | serve subcommand; --addr and --budget flags, loads registry, starts HTTP server |
| `cmd/bench/bench.go` | bench subcommand; synthetic image benchmark, prints MODEL/SAMPLES/LAT/ENERGY table |
| `internal/api/rest.go` | All HTTP handlers: POST /v1/recognize, GET /v1/models, GET /v1/health, GET /v1/energy |
| `internal/inference/engine.go` | CNN model structs (cnn-small, cnn-base, cnn-large), He-initialized weights, Predict, energy calculation |
| `internal/inference/tensor.go` | Dense float32 tensor with Conv2D, MaxPool2D, ReLU, Linear, Softmax, Flatten, Argmax |
| `internal/inference/preprocess.go` | PNG/JPEG/raw 784-byte decoding, bilinear resize to 28×28, float32 normalization |
| `internal/router/model_router.go` | SLA-based model selection (cheapest-first), latency/energy heuristics, Infer method |
| `internal/router/energy_tracker.go` | Thread-safe energy accumulator; total and 60-second rolling window |
| `internal/router/sla.go` | SLA struct, fast/balanced/accurate presets, ParseBudget |
| `internal/models/registry.go` | Loads all models into registry, exposes Router |
| `internal/benchmark/runner.go` | RunAll/RunModel, synthetic image generation, p95/avg statistics, FormatDuration |
| `internal/config/config.go` | Reads AKARA_LISTEN, AKARA_BUDGET, AKARA_LOG_LEVEL with defaults |

## How to Extend

**Add a new model architecture:**
1. Implement the `Model` interface in `internal/inference/engine.go` (requires `Meta() ModelMeta` and `Predict(Tensor) Result`)
2. Add a constructor (e.g. `NewCNNXLarge`) following the He-initialization pattern
3. Register it in `internal/models/registry.go` `NewRegistry`

**Add a new SLA budget:**
1. Define an `SLA` value in `internal/router/sla.go`
2. Add a case to `ParseBudget`

**Add a new API endpoint:**
1. Add a handler method on `Server` in `internal/api/rest.go`
2. Register the route in `NewServer`

**Add a new script/language:**
The inference pipeline is script-agnostic — swap the model weights and update `InputWidth`/`InputHeight` in `internal/inference/preprocess.go` if the input size differs.

## Testing

Run all tests:
```
make test
```

Tests live alongside their packages (`*_test.go`). To add a new test:
- Use table-driven tests with `testing.T`
- For inference tests, generate synthetic images using the LCG pattern in `internal/benchmark/runner.go` (`syntheticImage`)
- For router tests, construct `SLA` values directly from `internal/router/sla.go`
- Tests must pass with `make test` before submitting changes
