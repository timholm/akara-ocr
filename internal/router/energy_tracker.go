package router

import (
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
)

// EnergyTracker accumulates energy measurements across requests.
type EnergyTracker struct {
	mu            sync.Mutex
	totalMJ       float64
	requestCount  uint64
	windowStart   time.Time
	windowMJ      float64 // energy in current 60-second window
}

// NewEnergyTracker creates a new tracker.
func NewEnergyTracker() *EnergyTracker {
	return &EnergyTracker{windowStart: time.Now()}
}

// Record adds an energy measurement for a single inference.
func (t *EnergyTracker) Record(mj float64) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.totalMJ += mj
	t.windowMJ += mj
	atomic.AddUint64(&t.requestCount, 1)

	// Reset window every 60 s
	if time.Since(t.windowStart) > 60*time.Second {
		t.windowStart = time.Now()
		t.windowMJ = mj
	}
}

// TotalMJ returns cumulative energy since creation.
func (t *EnergyTracker) TotalMJ() float64 {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.totalMJ
}

// WindowMJ returns energy consumed in the current 60-second window.
func (t *EnergyTracker) WindowMJ() float64 {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.windowMJ
}

// RequestCount returns the total number of inferences tracked.
func (t *EnergyTracker) RequestCount() uint64 {
	return atomic.LoadUint64((*uint64)(unsafe.Pointer(&t.requestCount)))
}

// Stats returns a snapshot of tracker statistics.
type EnergyStats struct {
	TotalMJ      float64
	WindowMJ     float64
	RequestCount uint64
	AvgMJPerReq  float64
}

// Stats returns a snapshot.
func (t *EnergyTracker) Stats() EnergyStats {
	t.mu.Lock()
	defer t.mu.Unlock()
	s := EnergyStats{
		TotalMJ:      t.totalMJ,
		WindowMJ:     t.windowMJ,
		RequestCount: t.requestCount,
	}
	if s.RequestCount > 0 {
		s.AvgMJPerReq = s.TotalMJ / float64(s.RequestCount)
	}
	return s
}
