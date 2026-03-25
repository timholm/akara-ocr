# akara-ocr

**Language:** Go
**Source:** https://arxiv.org/abs/2603.18597
**Estimated lines:** 4500

## Problem

Fintech and government digitization projects in Southeast Asia lack production-grade OCR for regional scripts like Myanmar, with no easy way to deploy optimized models that balance accuracy, latency, and compute cost.

## Solution

Akara is a single-binary OCR inference server for underserved Southeast Asian scripts, starting with Myanmar digit recognition. It embeds ONNX-exported models (CNN, PETNN, KAN variants) benchmarked per-script, auto-selects the optimal architecture based on a user-specified accuracy/latency/energy budget, and exposes a REST+gRPC API with per-request energy cost tracking. The key innovation is combining the myMNIST benchmarking methodology with energy-aware model routing, so each request is served by the most efficient model that meets the caller's accuracy SLA.

## Expected Files

["main.go","cmd/server/server.go","cmd/bench/bench.go","internal/api/rest.go","internal/api/grpc.go","internal/api/middleware.go","internal/inference/engine.go","internal/inference/onnx.go","internal/inference/preprocess.go","internal/inference/postprocess.go","internal/router/model_router.go","internal/router/energy_tracker.go","internal/router/sla.go","internal/models/registry.go","internal/models/loader.go","internal/models/metadata.go","internal/benchmark/runner.go","internal/benchmark/metrics.go","internal/benchmark/report.go","internal/scripts/myanmar.go","internal/scripts/registry.go","internal/config/config.go","internal/telemetry/usage.go","internal/telemetry/energy.go","proto/akara/v1/ocr.proto","proto/akara/v1/benchmark.proto","tools/export_onnx.py","tools/train_models.py","tools/convert_bhdd.py","go.mod","go.sum","Dockerfile","README.md"]

## Research Papers

This product is based on the following research papers. READ these to understand the technique you are implementing:

- 2603.18597
- 2304.00897
- 2106.01199
- 2302.00967
- 2206.01609
- 1910.00500
- 2302.00695
- 2106.01199
- 2304.00897
- 1908.00941
- 2302.00967


## Reference Implementations

Existing repos that informed this design. STUDY these for prior art and patterns to improve on:

- https://github.com/baseresearch/BHDD
- https://github.com/jemalloc/jemalloc
- https://github.com/polarsignals/rust-jemalloc-pprof
- https://github.com/Baron-von-Riedesel/Jemm
- https://github.com/felldo/JEmoji
- https://github.com/CSU-JPG/Chart2Code
- https://github.com/baseresearch/BHDD


## Market Analysis

The primary buyers are fintech companies (mobile money, KYC document processing) and government agencies running digitization programs in Myanmar and broader SEA, where existing OCR APIs like Google Vision have weak support for regional scripts. Revenue comes from a usage-based SaaS API ($0.001-0.005/request) with an enterprise tier ($2K-10K/month) for on-prem deployment with SLA guarantees. The moat is the benchmarked model zoo for regional scripts, energy-aware routing (appealing to ESG-conscious enterprises), and single-binary deployment simplicity that beats self-hosting open-source Python notebooks.
