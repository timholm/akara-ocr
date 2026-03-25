// Package api implements the Akara REST API.
package api

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"time"

	"github.com/timholm/akara-ocr/internal/inference"
	"github.com/timholm/akara-ocr/internal/models"
	"github.com/timholm/akara-ocr/internal/router"
)

// Server wraps the HTTP mux and application state.
type Server struct {
	registry *models.Registry
	mux      *http.ServeMux
	started  time.Time
}

// NewServer creates and wires up all REST routes.
func NewServer(reg *models.Registry) *Server {
	s := &Server{
		registry: reg,
		mux:      http.NewServeMux(),
		started:  time.Now(),
	}
	s.mux.HandleFunc("GET /v1/health", s.handleHealth)
	s.mux.HandleFunc("GET /v1/models", s.handleListModels)
	s.mux.HandleFunc("POST /v1/recognize", s.handleRecognize)
	s.mux.HandleFunc("GET /v1/energy", s.handleEnergy)
	return s
}

// Handler returns the http.Handler for use with http.ListenAndServe.
func (s *Server) Handler() http.Handler { return s.mux }

// -----------------------------------------------------------------------
// Request / Response types
// -----------------------------------------------------------------------

// RecognizeRequest is the JSON body for POST /v1/recognize.
type RecognizeRequest struct {
	// Image is a base64-encoded PNG, JPEG, or 784 raw grayscale bytes.
	Image string `json:"image"`
	// Budget selects the model tier: fast | balanced | accurate
	Budget string `json:"budget,omitempty"`
	// Model overrides automatic selection (optional).
	Model string `json:"model,omitempty"`
}

// RecognizeResponse is returned by POST /v1/recognize.
type RecognizeResponse struct {
	Digit       int       `json:"digit"`
	Confidence  float32   `json:"confidence"`
	Probs       []float32 `json:"probs"`
	LatencyMs   float64   `json:"latency_ms"`
	EnergyMJ    float64   `json:"energy_mj"`
	ModelUsed   string    `json:"model_used"`
}

// HealthResponse is returned by GET /v1/health.
type HealthResponse struct {
	Status  string  `json:"status"`
	UptimeS float64 `json:"uptime_seconds"`
}

// ModelInfo describes one model in GET /v1/models.
type ModelInfo struct {
	Kind          string  `json:"kind"`
	Name          string  `json:"name"`
	Accuracy      float64 `json:"accuracy"`
	PowerWatts    float64 `json:"power_watts"`
	ParamCount    int     `json:"param_count"`
}

// EnergyResponse is returned by GET /v1/energy.
type EnergyResponse struct {
	TotalMJ      float64 `json:"total_mj"`
	WindowMJ     float64 `json:"window_mj"`
	RequestCount uint64  `json:"request_count"`
	AvgMJPerReq  float64 `json:"avg_mj_per_req"`
}

// -----------------------------------------------------------------------
// Handlers
// -----------------------------------------------------------------------

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, HealthResponse{
		Status:  "ok",
		UptimeS: time.Since(s.started).Seconds(),
	})
}

func (s *Server) handleListModels(w http.ResponseWriter, r *http.Request) {
	metas := s.registry.List()
	sort.Slice(metas, func(i, j int) bool {
		return metas[i].AccuracyScore < metas[j].AccuracyScore
	})
	out := make([]ModelInfo, len(metas))
	for i, m := range metas {
		out[i] = ModelInfo{
			Kind:       string(m.Kind),
			Name:       m.Name,
			Accuracy:   m.AccuracyScore,
			PowerWatts: m.PowerWatts,
			ParamCount: m.ParamCount,
		}
	}
	writeJSON(w, http.StatusOK, out)
}

func (s *Server) handleRecognize(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(io.LimitReader(r.Body, 4*1024*1024))
	if err != nil {
		writeError(w, http.StatusBadRequest, "read body: "+err.Error())
		return
	}

	var req RecognizeRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	if req.Image == "" {
		writeError(w, http.StatusBadRequest, "image field is required")
		return
	}

	imgBytes, err := base64.StdEncoding.DecodeString(req.Image)
	if err != nil {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("base64 decode: %v", err))
		return
	}

	tensor, err := inference.Preprocess(imgBytes)
	if err != nil {
		writeError(w, http.StatusUnprocessableEntity, "preprocess: "+err.Error())
		return
	}

	var result inference.Result

	// Direct model override
	if req.Model != "" {
		model, err := s.registry.Get(inference.ModelKind(req.Model))
		if err != nil {
			writeError(w, http.StatusBadRequest, "unknown model: "+req.Model)
			return
		}
		result, err = model.Predict(tensor)
		if err != nil {
			writeError(w, http.StatusInternalServerError, "predict: "+err.Error())
			return
		}
		s.registry.Router().Tracker().Record(result.EnergyMJ)
	} else {
		budget := req.Budget
		if budget == "" {
			budget = "balanced"
		}
		sla, err := router.ParseBudget(budget)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		result, err = s.registry.Router().Infer(tensor, sla)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
	}

	writeJSON(w, http.StatusOK, RecognizeResponse{
		Digit:      result.Digit,
		Confidence: result.Confidence,
		Probs:      result.Probs,
		LatencyMs:  result.LatencyMs,
		EnergyMJ:   result.EnergyMJ,
		ModelUsed:  string(result.ModelUsed),
	})
}

func (s *Server) handleEnergy(w http.ResponseWriter, r *http.Request) {
	stats := s.registry.Router().Tracker().Stats()
	writeJSON(w, http.StatusOK, EnergyResponse{
		TotalMJ:      stats.TotalMJ,
		WindowMJ:     stats.WindowMJ,
		RequestCount: stats.RequestCount,
		AvgMJPerReq:  stats.AvgMJPerReq,
	})
}

// -----------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]string{"error": msg})
}
