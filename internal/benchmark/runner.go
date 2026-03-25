// Package benchmark measures model accuracy, latency, and energy on synthetic data.
package benchmark

import (
	"fmt"
	"math/rand"
	"time"

	"github.com/timholm/akara-ocr/internal/inference"
)

// Config controls the benchmark run.
type Config struct {
	Samples   int     // number of synthetic samples per model
	ImageSeed int64   // RNG seed for synthetic image generation
}

// DefaultConfig returns sensible defaults.
func DefaultConfig() Config {
	return Config{Samples: 100, ImageSeed: 42}
}

// ModelResult holds benchmark results for a single model.
type ModelResult struct {
	Kind      inference.ModelKind
	Samples   int
	AvgLatMs  float64
	MinLatMs  float64
	MaxLatMs  float64
	P95LatMs  float64
	TotalMJ   float64
	AvgMJReq  float64
}

// RunAll benchmarks all provided models and returns per-model results.
func RunAll(models []inference.Model, cfg Config) ([]ModelResult, error) {
	results := make([]ModelResult, 0, len(models))
	for _, m := range models {
		r, err := RunModel(m, cfg)
		if err != nil {
			return nil, fmt.Errorf("benchmark %s: %w", m.Meta().Kind, err)
		}
		results = append(results, r)
	}
	return results, nil
}

// RunModel benchmarks a single model on synthetic 28×28 grayscale images.
func RunModel(m inference.Model, cfg Config) (ModelResult, error) {
	rng := rand.New(rand.NewSource(cfg.ImageSeed))
	latencies := make([]float64, 0, cfg.Samples)
	var totalMJ float64

	for i := 0; i < cfg.Samples; i++ {
		img := syntheticImage(rng)
		t, err := inference.Preprocess(img)
		if err != nil {
			return ModelResult{}, fmt.Errorf("preprocess sample %d: %w", i, err)
		}
		result, err := m.Predict(t)
		if err != nil {
			return ModelResult{}, fmt.Errorf("predict sample %d: %w", i, err)
		}
		latencies = append(latencies, result.LatencyMs)
		totalMJ += result.EnergyMJ
	}

	return ModelResult{
		Kind:     m.Meta().Kind,
		Samples:  cfg.Samples,
		AvgLatMs: avg(latencies),
		MinLatMs: minFloat(latencies),
		MaxLatMs: maxFloat(latencies),
		P95LatMs: percentile(latencies, 95),
		TotalMJ:  totalMJ,
		AvgMJReq: totalMJ / float64(cfg.Samples),
	}, nil
}

// syntheticImage creates a random 784-byte grayscale image.
func syntheticImage(rng *rand.Rand) []byte {
	b := make([]byte, 28*28)
	rng.Read(b)
	return b
}

func avg(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	var s float64
	for _, v := range xs {
		s += v
	}
	return s / float64(len(xs))
}

func minFloat(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	m := xs[0]
	for _, v := range xs[1:] {
		if v < m {
			m = v
		}
	}
	return m
}

func maxFloat(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	m := xs[0]
	for _, v := range xs[1:] {
		if v > m {
			m = v
		}
	}
	return m
}

func percentile(xs []float64, p float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	sorted := make([]float64, len(xs))
	copy(sorted, xs)
	// Insertion sort (small N)
	for i := 1; i < len(sorted); i++ {
		for j := i; j > 0 && sorted[j] < sorted[j-1]; j-- {
			sorted[j], sorted[j-1] = sorted[j-1], sorted[j]
		}
	}
	idx := int(float64(len(sorted)-1) * p / 100.0)
	return sorted[idx]
}

// FormatDuration formats a sub-second duration readably.
func FormatDuration(ms float64) string {
	d := time.Duration(ms * float64(time.Millisecond))
	if d < time.Millisecond {
		return fmt.Sprintf("%.3fms", ms)
	}
	return d.Round(time.Microsecond).String()
}
