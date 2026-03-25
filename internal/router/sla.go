// Package router implements energy-aware model selection for Myanmar OCR.
package router

import "fmt"

// SLA describes the caller's service-level agreement for a single request.
// Zero values mean "no constraint".
type SLA struct {
	// MinAccuracy is the minimum expected top-1 accuracy on myMNIST (0–1).
	MinAccuracy float64

	// MaxLatencyMs is the maximum allowed inference latency in milliseconds.
	// 0 means unconstrained.
	MaxLatencyMs float64

	// MaxEnergyMJ is the maximum allowed energy consumption per inference in
	// millijoules. 0 means unconstrained.
	MaxEnergyMJ float64
}

// DefaultSLA returns a balanced SLA (95% accuracy, 100ms, 0.5mJ).
func DefaultSLA() SLA {
	return SLA{
		MinAccuracy:  0.95,
		MaxLatencyMs: 100,
		MaxEnergyMJ:  0.5,
	}
}

// AccuracySLA returns a high-accuracy SLA with no latency/energy constraint.
func AccuracySLA() SLA {
	return SLA{MinAccuracy: 0.985}
}

// EnergyEfficientSLA returns an SLA optimised for minimum energy.
func EnergyEfficientSLA() SLA {
	return SLA{
		MinAccuracy:  0.90,
		MaxLatencyMs: 50,
		MaxEnergyMJ:  0.1,
	}
}

// ParseBudget converts a named budget string to an SLA.
func ParseBudget(budget string) (SLA, error) {
	switch budget {
	case "fast", "energy":
		return EnergyEfficientSLA(), nil
	case "balanced", "":
		return DefaultSLA(), nil
	case "accurate":
		return AccuracySLA(), nil
	default:
		return SLA{}, fmt.Errorf("unknown budget %q: choose fast|balanced|accurate", budget)
	}
}
