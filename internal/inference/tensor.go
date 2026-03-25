// Package inference implements neural network inference for Myanmar OCR.
package inference

import "math"

// Tensor is a dense float32 multi-dimensional array stored in row-major order.
type Tensor struct {
	Data  []float32
	Shape []int
}

// NewTensor allocates a zero tensor with the given shape.
func NewTensor(shape ...int) Tensor {
	n := 1
	for _, d := range shape {
		n *= d
	}
	s := make([]int, len(shape))
	copy(s, shape)
	return Tensor{Data: make([]float32, n), Shape: s}
}

// Size returns the total number of elements.
func (t Tensor) Size() int {
	n := 1
	for _, d := range t.Shape {
		n *= d
	}
	return n
}

// Clone returns a deep copy.
func (t Tensor) Clone() Tensor {
	c := Tensor{Data: make([]float32, len(t.Data)), Shape: make([]int, len(t.Shape))}
	copy(c.Data, t.Data)
	copy(c.Shape, t.Shape)
	return c
}

// Argmax returns the index of the maximum value.
func (t Tensor) Argmax() int {
	if len(t.Data) == 0 {
		return -1
	}
	best := 0
	for i, v := range t.Data {
		if v > t.Data[best] {
			best = i
		}
	}
	return best
}

// ReLU applies rectified linear unit in-place.
func ReLU(t Tensor) Tensor {
	out := t.Clone()
	for i, v := range out.Data {
		if v < 0 {
			out.Data[i] = 0
		}
	}
	return out
}

// Softmax applies softmax along the last dimension (flat for 1D/2D tensors).
func Softmax(t Tensor) Tensor {
	out := t.Clone()
	n := len(out.Data)
	if n == 0 {
		return out
	}
	maxVal := out.Data[0]
	for _, v := range out.Data {
		if v > maxVal {
			maxVal = v
		}
	}
	var sum float32
	for i, v := range out.Data {
		e := float32(math.Exp(float64(v - maxVal)))
		out.Data[i] = e
		sum += e
	}
	if sum > 0 {
		for i := range out.Data {
			out.Data[i] /= sum
		}
	}
	return out
}

// Conv2D computes a 2D convolution with optional padding and stride=1.
// input: [C_in, H, W], weight: [C_out, C_in, KH, KW], bias: [C_out]
// Returns: [C_out, H_out, W_out]
func Conv2D(input Tensor, weight Tensor, bias []float32, padding int) Tensor {
	cIn, hIn, wIn := input.Shape[0], input.Shape[1], input.Shape[2]
	cOut := weight.Shape[0]
	kH, kW := weight.Shape[2], weight.Shape[3]

	hOut := hIn - kH + 2*padding + 1
	wOut := wIn - kW + 2*padding + 1

	out := NewTensor(cOut, hOut, wOut)

	for oc := 0; oc < cOut; oc++ {
		for oh := 0; oh < hOut; oh++ {
			for ow := 0; ow < wOut; ow++ {
				var sum float32
				if bias != nil {
					sum = bias[oc]
				}
				for ic := 0; ic < cIn; ic++ {
					for kh := 0; kh < kH; kh++ {
						for kw := 0; kw < kW; kw++ {
							ih := oh + kh - padding
							iw := ow + kw - padding
							if ih < 0 || ih >= hIn || iw < 0 || iw >= wIn {
								continue
							}
							inIdx := ic*hIn*wIn + ih*wIn + iw
							wIdx := oc*cIn*kH*kW + ic*kH*kW + kh*kW + kw
							sum += input.Data[inIdx] * weight.Data[wIdx]
						}
					}
				}
				out.Data[oc*hOut*wOut+oh*wOut+ow] = sum
			}
		}
	}
	return out
}

// MaxPool2D applies 2x2 max pooling with stride=2.
// input: [C, H, W], returns [C, H/2, W/2]
func MaxPool2D(input Tensor, kernelSize int) Tensor {
	c, hIn, wIn := input.Shape[0], input.Shape[1], input.Shape[2]
	stride := kernelSize
	hOut := hIn / stride
	wOut := wIn / stride

	out := NewTensor(c, hOut, wOut)

	for ch := 0; ch < c; ch++ {
		for oh := 0; oh < hOut; oh++ {
			for ow := 0; ow < wOut; ow++ {
				maxVal := float32(math.Inf(-1))
				for kh := 0; kh < kernelSize; kh++ {
					for kw := 0; kw < kernelSize; kw++ {
						ih := oh*stride + kh
						iw := ow*stride + kw
						if ih < hIn && iw < wIn {
							v := input.Data[ch*hIn*wIn+ih*wIn+iw]
							if v > maxVal {
								maxVal = v
							}
						}
					}
				}
				out.Data[ch*hOut*wOut+oh*wOut+ow] = maxVal
			}
		}
	}
	return out
}

// Linear computes a fully-connected (affine) layer.
// input: [InFeatures], weight: [OutFeatures, InFeatures], bias: [OutFeatures]
// Returns: [OutFeatures]
func Linear(input Tensor, weight Tensor, bias []float32) Tensor {
	inF := len(input.Data)
	outF := weight.Shape[0]
	out := NewTensor(outF)

	for o := 0; o < outF; o++ {
		var sum float32
		if bias != nil {
			sum = bias[o]
		}
		for i := 0; i < inF; i++ {
			sum += input.Data[i] * weight.Data[o*inF+i]
		}
		out.Data[o] = sum
	}
	return out
}

// Flatten reshapes a tensor to 1D.
func Flatten(t Tensor) Tensor {
	return Tensor{Data: t.Data, Shape: []int{len(t.Data)}}
}
