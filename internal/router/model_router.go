package router

import (
	"fmt"

	"github.com/timholm/akara-ocr/internal/inference"
)

// Router selects the most energy-efficient model that satisfies an SLA.
type Router struct {
	// models are ordered from cheapest (lowest power) to most expensive.
	models  []inference.Model
	tracker *EnergyTracker
}

// NewRouter creates a router with the given ordered model list and tracker.
// Models should be provided in ascending order of compute cost.
func NewRouter(models []inference.Model, tracker *EnergyTracker) (*Router, error) {
	if len(models) == 0 {
		return nil, fmt.Errorf("router requires at least one model")
	}
	if tracker == nil {
		tracker = NewEnergyTracker()
	}
	return &Router{models: models, tracker: tracker}, nil
}

// Select returns the cheapest model whose metadata satisfies the SLA.
// It falls back to the most accurate model when no model meets accuracy.
func (r *Router) Select(sla SLA) inference.Model {
	// Walk models from cheapest to most accurate; pick first that meets SLA.
	for _, m := range r.models {
		meta := m.Meta()
		if sla.MinAccuracy > 0 && meta.AccuracyScore < sla.MinAccuracy {
			continue
		}
		// Latency and energy constraints are best-effort; we don't have
		// per-model profiling at selection time, so we use the power budget
		// to estimate: energy ≈ maxLatency * powerWatts.
		if sla.MaxLatencyMs > 0 {
			estimatedLatencyMs := estimateLatencyMs(meta)
			if estimatedLatencyMs > sla.MaxLatencyMs {
				continue
			}
		}
		if sla.MaxEnergyMJ > 0 {
			estimatedEnergyMJ := estimateEnergyMJ(meta)
			if estimatedEnergyMJ > sla.MaxEnergyMJ {
				continue
			}
		}
		return m
	}
	// No model met the SLA — return the most accurate one as a fallback.
	return r.models[len(r.models)-1]
}

// Infer runs end-to-end: select model → predict → record energy.
func (r *Router) Infer(input inference.Tensor, sla SLA) (inference.Result, error) {
	model := r.Select(sla)
	result, err := model.Predict(input)
	if err != nil {
		return inference.Result{}, fmt.Errorf("inference failed: %w", err)
	}
	r.tracker.Record(result.EnergyMJ)
	return result, nil
}

// Tracker returns the energy tracker for external inspection.
func (r *Router) Tracker() *EnergyTracker { return r.tracker }

// Models returns all registered models.
func (r *Router) Models() []inference.Model { return r.models }

// estimateLatencyMs uses a rough heuristic based on parameter count.
// A more accurate version would use per-device profiling data.
func estimateLatencyMs(meta inference.ModelMeta) float64 {
	// Assume 1M params ≈ 1ms on modern CPU; adjust as needed.
	return float64(meta.ParamCount) / 1_000_000.0
}

// estimateEnergyMJ estimates energy as latency * power.
func estimateEnergyMJ(meta inference.ModelMeta) float64 {
	latencyS := estimateLatencyMs(meta) / 1000.0
	return latencyS * meta.PowerWatts * 1000.0 // → mJ
}
