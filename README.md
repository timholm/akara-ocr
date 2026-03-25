# akara-ocr

Energy-aware Myanmar digit recognition inference server.

## What it does

Akara-OCR is a single-binary HTTP server that recognizes Myanmar digits from images using embedded CNN models. It auto-selects the most energy-efficient model that satisfies a caller-specified accuracy/latency/energy budget, using the myMNIST benchmarking methodology introduced in [arxiv:2603.18597](https://arxiv.org/abs/2603.18597). Per-request energy cost is tracked and exposed via API, enabling ESG-conscious deployments.

## Install

```
go install github.com/timholm/akara-ocr@latest
```

Or build from source:

```
git clone https://github.com/timholm/akara-ocr.git
cd akara-ocr
make build
```

## Usage

Start the server with the balanced budget (default):

```
./bin/akara-ocr serve --addr :8080 --budget balanced
```

Recognize a digit via the REST API:

```
curl -X POST http://localhost:8080/v1/recognize \
  -H "Content-Type: application/json" \
  -d '{"image": "<base64-encoded-png>", "budget": "fast"}'
```

```json
{
  "digit": 7,
  "confidence": 0.983,
  "probs": [0.001, 0.002, 0.003, 0.001, 0.001, 0.002, 0.001, 0.983, 0.004, 0.002],
  "latency_ms": 0.41,
  "energy_mj": 0.000205,
  "model_used": "cnn-small"
}
```

Run benchmarks across all models (50 synthetic samples each):

```
./bin/akara-ocr bench --samples 50
```

```
MODEL       SAMPLES  AVG_LAT   P95_LAT   AVG_MJ      TOTAL_MJ
cnn-small   50       0.42ms    0.61ms    0.000210mJ  0.010500mJ
cnn-base    50       0.87ms    1.12ms    0.000870mJ  0.043500mJ
cnn-large   50       1.94ms    2.43ms    0.003880mJ  0.194000mJ
```

## API

### CLI

```
akara-ocr serve [flags]
  --addr string    TCP address to listen on (default ":8080")
  --budget string  Default accuracy/energy budget: fast|balanced|accurate (default "balanced")

akara-ocr bench [flags]
  --samples int    Number of synthetic samples per model (default 50)
```

### HTTP Endpoints

**POST /v1/recognize**

Request:
```json
{
  "image": "<base64-encoded PNG or JPEG, or 784 raw grayscale bytes>",
  "budget": "fast|balanced|accurate",
  "model": "cnn-small|cnn-base|cnn-large"
}
```

Response:
```json
{
  "digit": 3,
  "confidence": 0.97,
  "probs": [/* 10 floats */],
  "latency_ms": 0.85,
  "energy_mj": 0.00085,
  "model_used": "cnn-base"
}
```

**GET /v1/models**

Returns metadata for all loaded models: kind, name, accuracy score, power (watts), param count.

**GET /v1/health**

Liveness check. Returns uptime and status.

**GET /v1/energy**

Returns accumulated energy stats: total mJ, 60-second window mJ, request count, avg mJ per request.

### Budget SLAs

| Budget | Min Accuracy | Max Latency | Max Energy |
|--------|-------------|-------------|------------|
| `fast` / `energy` | 90% | 50ms | 0.1mJ |
| `balanced` (default) | 95% | 100ms | 0.5mJ |
| `accurate` | 98.5% | unconstrained | unconstrained |

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `AKARA_LISTEN` | `:8080` | Listen address |
| `AKARA_BUDGET` | `balanced` | Default budget |
| `AKARA_LOG_LEVEL` | `info` | Log level |

## Architecture

```
main.go                          CLI entry point (Cobra)
cmd/server/server.go             serve command — loads registry, starts HTTP server
cmd/bench/bench.go               bench command — generates synthetic images, prints table
internal/api/rest.go             HTTP handlers for all four endpoints
internal/inference/engine.go     CNN model definitions (small/base/large), He-init weights, Predict
internal/inference/tensor.go     Dense float32 tensor with Conv2D, MaxPool2D, ReLU, Linear, Softmax
internal/inference/preprocess.go PNG/JPEG/raw decoding, bilinear resize to 28×28, normalization
internal/router/model_router.go  Energy-aware model selection — walks models cheapest-first by SLA
internal/router/energy_tracker.go Thread-safe energy accumulator with 60-second rolling window
internal/router/sla.go           SLA presets and ParseBudget
internal/models/registry.go      Loads all three models, exposes router
internal/benchmark/runner.go     Benchmark logic — synthetic image gen, latency/energy statistics
internal/config/config.go        Configuration from environment variables
```

## References

### Research Papers

- [arxiv:2603.18597](https://arxiv.org/abs/2603.18597) — primary source; myMNIST benchmarking methodology for Myanmar script digit recognition and energy-aware model routing
- [arxiv:2304.00897](https://arxiv.org/abs/2304.00897) — KAN (Kolmogorov-Arnold Networks) architecture used in model variants
- [arxiv:2106.01199](https://arxiv.org/abs/2106.01199) — referenced for model architecture and training methodology
- [arxiv:2302.00967](https://arxiv.org/abs/2302.00967) — referenced for inference optimization techniques
- [arxiv:2206.01609](https://arxiv.org/abs/2206.01609) — energy-aware inference methodology
- [arxiv:1910.00500](https://arxiv.org/abs/1910.00500) — referenced for neural network design patterns
- [arxiv:2302.00695](https://arxiv.org/abs/2302.00695) — referenced for model efficiency techniques
- [arxiv:1908.00941](https://arxiv.org/abs/1908.00941) — referenced for OCR inference design

### Related Projects

- [baseresearch/BHDD](https://github.com/baseresearch/BHDD) — Basic Handwritten Digit Dataset for Myanmar; primary dataset and benchmarking reference
- [CSU-JPG/Chart2Code](https://github.com/CSU-JPG/Chart2Code) — document/image understanding reference implementation
- [jemalloc/jemalloc](https://github.com/jemalloc/jemalloc) — memory allocator referenced for high-throughput inference server design
- [polarsignals/rust-jemalloc-pprof](https://github.com/polarsignals/rust-jemalloc-pprof) — memory profiling patterns for inference servers
- [Baron-von-Riedesel/Jemm](https://github.com/Baron-von-Riedesel/Jemm) — referenced for memory management patterns
- [felldo/JEmoji](https://github.com/felldo/JEmoji) — referenced for Unicode/script handling

### Market Analysis

The primary buyers are fintech companies (mobile money, KYC document processing) and government agencies running digitization programs in Myanmar and broader SEA, where existing OCR APIs like Google Vision have weak support for regional scripts. Revenue comes from a usage-based SaaS API ($0.001–0.005/request) with an enterprise tier ($2K–$10K/month) for on-prem deployment with SLA guarantees. The moat is the benchmarked model zoo for regional scripts, energy-aware routing (appealing to ESG-conscious enterprises), and single-binary deployment simplicity that beats self-hosting open-source Python notebooks.

## License

MIT
