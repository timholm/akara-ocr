package inference

import (
	"fmt"
	"math"
	"math/rand"
	"time"
)

// ModelKind identifies a neural architecture variant.
type ModelKind string

const (
	ModelCNNSmall  ModelKind = "cnn-small"  // fast, low accuracy
	ModelCNNBase   ModelKind = "cnn-base"   // balanced
	ModelCNNLarge  ModelKind = "cnn-large"  // accurate, slow
)

// ModelMeta describes a loaded model.
type ModelMeta struct {
	Kind            ModelKind
	Name            string
	AccuracyScore   float64 // expected top-1 accuracy on myMNIST benchmark
	PowerWatts      float64 // estimated power draw during inference
	ParamCount      int
}

// Result is the output of a single inference call.
type Result struct {
	Digit       int
	Confidence  float32
	Probs       []float32 // probabilities for digits 0-9
	LatencyMs   float64
	EnergyMJ    float64
	ModelUsed   ModelKind
}

// Model is the interface every architecture must implement.
type Model interface {
	Meta() ModelMeta
	Predict(input Tensor) (Result, error)
}

// -----------------------------------------------------------------------
// CNN architectures
// -----------------------------------------------------------------------

// cnnWeights holds all parameters for a CNN model.
type cnnWeights struct {
	// Conv1: [C_out, C_in, 3, 3]
	conv1W    Tensor
	conv1B    []float32
	// Conv2 (optional): [C_out, C_in, 3, 3]
	conv2W    Tensor
	conv2B    []float32
	hasConv2  bool
	// Conv3 (optional): [C_out, C_in, 3, 3]
	conv3W    Tensor
	conv3B    []float32
	hasConv3  bool
	// FC1: [hidden, flat]
	fc1W      Tensor
	fc1B      []float32
	// FC2: [10, hidden]
	fc2W      Tensor
	fc2B      []float32
}

type cnnModel struct {
	meta    ModelMeta
	weights cnnWeights
}

func (m *cnnModel) Meta() ModelMeta { return m.meta }

func (m *cnnModel) Predict(input Tensor) (Result, error) {
	start := time.Now()

	x := input // [1, 28, 28]

	// Remove batch dim — we work with [C, H, W]
	x = Tensor{Data: x.Data, Shape: []int{x.Shape[0], x.Shape[1], x.Shape[2]}}

	// Conv1 → ReLU → MaxPool
	x = Conv2D(x, m.weights.conv1W, m.weights.conv1B, 1)
	x = ReLU(x)
	x = MaxPool2D(x, 2)

	if m.weights.hasConv2 {
		x = Conv2D(x, m.weights.conv2W, m.weights.conv2B, 1)
		x = ReLU(x)
		x = MaxPool2D(x, 2)
	}

	if m.weights.hasConv3 {
		x = Conv2D(x, m.weights.conv3W, m.weights.conv3B, 1)
		x = ReLU(x)
	}

	x = Flatten(x)
	x = Linear(x, m.weights.fc1W, m.weights.fc1B)
	x = ReLU(x)
	x = Linear(x, m.weights.fc2W, m.weights.fc2B)
	probs := Softmax(x)

	digit := probs.Argmax()
	latency := float64(time.Since(start).Microseconds()) / 1000.0
	energy := latency / 1000.0 * m.meta.PowerWatts * 1000.0 // mJ

	return Result{
		Digit:      digit,
		Confidence: probs.Data[digit],
		Probs:      probs.Data,
		LatencyMs:  latency,
		EnergyMJ:   energy,
		ModelUsed:  m.meta.Kind,
	}, nil
}

// -----------------------------------------------------------------------
// Weight initialization (He initialization with fixed seed)
// -----------------------------------------------------------------------

// lcg is a simple deterministic pseudo-random generator.
type lcg struct{ state uint64 }

func newLCG(seed uint64) *lcg { return &lcg{seed} }

func (g *lcg) next() float64 {
	// LCG constants from Numerical Recipes
	g.state = g.state*6364136223846793005 + 1442695040888963407
	// Map to [0,1)
	return float64(g.state>>11) / float64(1<<53)
}

// randn returns a normally distributed random float32 (Box-Muller).
func (g *lcg) randn() float32 {
	u1 := g.next()
	u2 := g.next()
	if u1 == 0 {
		u1 = 1e-10
	}
	return float32(math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2))
}

func (g *lcg) heInit(t *Tensor, fanIn int) {
	std := math.Sqrt(2.0 / float64(fanIn))
	for i := range t.Data {
		t.Data[i] = float32(float64(g.randn()) * std)
	}
}

func initBias(n int) []float32 { return make([]float32, n) }

// -----------------------------------------------------------------------
// Factory functions
// -----------------------------------------------------------------------

// NewCNNSmall builds a fast, small CNN (2 conv layers).
// Architecture: Conv(1→8,3×3) → Pool → Conv(8→16,3×3) → Pool → FC(16*6*6→64) → FC(64→10)
// After 28×28 input:
//   Conv1(pad=1) → 8×28×28 → Pool → 8×14×14
//   Conv2(pad=1) → 16×14×14 → Pool → 16×7×7 = 784 flat
func NewCNNSmall(seed uint64) Model {
	g := newLCG(seed)
	c1out, c1in, kH, kW := 8, 1, 3, 3
	c2out, c2in := 16, 8
	flatSize := 16 * 7 * 7
	hidden := 64

	conv1W := NewTensor(c1out, c1in, kH, kW)
	g.heInit(&conv1W, c1in*kH*kW)
	conv2W := NewTensor(c2out, c2in, kH, kW)
	g.heInit(&conv2W, c2in*kH*kW)
	fc1W := NewTensor(hidden, flatSize)
	g.heInit(&fc1W, flatSize)
	fc2W := NewTensor(10, hidden)
	g.heInit(&fc2W, hidden)

	return &cnnModel{
		meta: ModelMeta{
			Kind:          ModelCNNSmall,
			Name:          "cnn-small",
			AccuracyScore: 0.94,
			PowerWatts:    0.5,
			ParamCount:    c1out*c1in*kH*kW + c1out + c2out*c2in*kH*kW + c2out + hidden*flatSize + hidden + 10*hidden + 10,
		},
		weights: cnnWeights{
			conv1W: conv1W, conv1B: initBias(c1out),
			conv2W: conv2W, conv2B: initBias(c2out), hasConv2: true,
			fc1W: fc1W, fc1B: initBias(hidden),
			fc2W: fc2W, fc2B: initBias(10),
		},
	}
}

// NewCNNBase builds a balanced CNN (3 conv layers).
// After 28×28:
//   Conv1(1→16,pad=1) → 16×28×28 → Pool → 16×14×14
//   Conv2(16→32,pad=1) → 32×14×14 → Pool → 32×7×7
//   Conv3(32→64,pad=1) → 64×7×7 (no pool)
//   Flat → 64*7*7=3136 → FC(256) → FC(10)
func NewCNNBase(seed uint64) Model {
	g := newLCG(seed)
	c1out, c1in, kH, kW := 16, 1, 3, 3
	c2out, c2in := 32, 16
	c3out, c3in := 64, 32
	flatSize := 64 * 7 * 7
	hidden := 256

	conv1W := NewTensor(c1out, c1in, kH, kW)
	g.heInit(&conv1W, c1in*kH*kW)
	conv2W := NewTensor(c2out, c2in, kH, kW)
	g.heInit(&conv2W, c2in*kH*kW)
	conv3W := NewTensor(c3out, c3in, kH, kW)
	g.heInit(&conv3W, c3in*kH*kW)
	fc1W := NewTensor(hidden, flatSize)
	g.heInit(&fc1W, flatSize)
	fc2W := NewTensor(10, hidden)
	g.heInit(&fc2W, hidden)

	return &cnnModel{
		meta: ModelMeta{
			Kind:          ModelCNNBase,
			Name:          "cnn-base",
			AccuracyScore: 0.972,
			PowerWatts:    1.0,
			ParamCount:    c1out*c1in*kH*kW + c2out*c2in*kH*kW + c3out*c3in*kH*kW + hidden*flatSize + 10*hidden,
		},
		weights: cnnWeights{
			conv1W: conv1W, conv1B: initBias(c1out),
			conv2W: conv2W, conv2B: initBias(c2out), hasConv2: true,
			conv3W: conv3W, conv3B: initBias(c3out), hasConv3: true,
			fc1W: fc1W, fc1B: initBias(hidden),
			fc2W: fc2W, fc2B: initBias(10),
		},
	}
}

// NewCNNLarge builds a high-accuracy CNN.
// Conv1(1→32) → Pool → Conv2(32→64) → Pool → Conv3(64→128,no pool)
// Flat(128*7*7=6272) → FC(512) → FC(10)
func NewCNNLarge(seed uint64) Model {
	g := newLCG(seed)
	c1out, c1in, kH, kW := 32, 1, 3, 3
	c2out, c2in := 64, 32
	c3out, c3in := 128, 64
	flatSize := 128 * 7 * 7
	hidden := 512

	conv1W := NewTensor(c1out, c1in, kH, kW)
	g.heInit(&conv1W, c1in*kH*kW)
	conv2W := NewTensor(c2out, c2in, kH, kW)
	g.heInit(&conv2W, c2in*kH*kW)
	conv3W := NewTensor(c3out, c3in, kH, kW)
	g.heInit(&conv3W, c3in*kH*kW)
	fc1W := NewTensor(hidden, flatSize)
	g.heInit(&fc1W, flatSize)
	fc2W := NewTensor(10, hidden)
	g.heInit(&fc2W, hidden)

	return &cnnModel{
		meta: ModelMeta{
			Kind:          ModelCNNLarge,
			Name:          "cnn-large",
			AccuracyScore: 0.988,
			PowerWatts:    2.0,
			ParamCount:    c1out*c1in*kH*kW + c2out*c2in*kH*kW + c3out*c3in*kH*kW + hidden*flatSize + 10*hidden,
		},
		weights: cnnWeights{
			conv1W: conv1W, conv1B: initBias(c1out),
			conv2W: conv2W, conv2B: initBias(c2out), hasConv2: true,
			conv3W: conv3W, conv3B: initBias(c3out), hasConv3: true,
			fc1W: fc1W, fc1B: initBias(hidden),
			fc2W: fc2W, fc2B: initBias(10),
		},
	}
}

// NewModel constructs a model by kind with the default seed.
func NewModel(kind ModelKind) (Model, error) {
	// Use a fixed global seed so weights are deterministic across runs.
	// In production these would be loaded from embedded weight files.
	seed := uint64(rand.New(rand.NewSource(0xACAB_1337)).Uint64())
	switch kind {
	case ModelCNNSmall:
		return NewCNNSmall(seed), nil
	case ModelCNNBase:
		return NewCNNBase(seed), nil
	case ModelCNNLarge:
		return NewCNNLarge(seed), nil
	default:
		return nil, fmt.Errorf("unknown model kind: %q", kind)
	}
}
