// Package models provides the model registry and lifecycle management.
package models

import (
	"fmt"
	"sync"

	"github.com/timholm/akara-ocr/internal/inference"
	"github.com/timholm/akara-ocr/internal/router"
)

// Registry holds loaded models and exposes a ready-to-use Router.
type Registry struct {
	mu     sync.RWMutex
	models map[inference.ModelKind]inference.Model
	router *router.Router
}

// NewRegistry loads the default model set (small→base→large) and builds a router.
func NewRegistry() (*Registry, error) {
	kinds := []inference.ModelKind{
		inference.ModelCNNSmall,
		inference.ModelCNNBase,
		inference.ModelCNNLarge,
	}

	models := make([]inference.Model, 0, len(kinds))
	byKind := make(map[inference.ModelKind]inference.Model, len(kinds))

	for _, k := range kinds {
		m, err := inference.NewModel(k)
		if err != nil {
			return nil, fmt.Errorf("load model %s: %w", k, err)
		}
		models = append(models, m)
		byKind[k] = m
	}

	r, err := router.NewRouter(models, router.NewEnergyTracker())
	if err != nil {
		return nil, fmt.Errorf("create router: %w", err)
	}

	return &Registry{models: byKind, router: r}, nil
}

// Router returns the energy-aware model router.
func (r *Registry) Router() *router.Router {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.router
}

// Get returns a model by kind.
func (r *Registry) Get(kind inference.ModelKind) (inference.Model, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	m, ok := r.models[kind]
	if !ok {
		return nil, fmt.Errorf("model %q not found", kind)
	}
	return m, nil
}

// List returns metadata for all registered models.
func (r *Registry) List() []inference.ModelMeta {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]inference.ModelMeta, 0, len(r.models))
	for _, m := range r.models {
		out = append(out, m.Meta())
	}
	return out
}
