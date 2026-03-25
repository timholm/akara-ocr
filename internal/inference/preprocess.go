package inference

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	_ "image/png"
	"math"
)

const (
	InputWidth  = 28
	InputHeight = 28
)

// Preprocess converts raw image bytes (PNG, JPEG, or 784 raw bytes) to a
// normalized float32 tensor of shape [1, 28, 28].
func Preprocess(data []byte) (Tensor, error) {
	// If exactly 784 bytes, treat as raw 8-bit grayscale 28×28
	if len(data) == InputWidth*InputHeight {
		return rawBytesToTensor(data), nil
	}

	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return Tensor{}, fmt.Errorf("decode image: %w", err)
	}

	gray := toGrayscale(img)
	resized := bilinearResize(gray, InputWidth, InputHeight)
	return grayToTensor(resized), nil
}

// rawBytesToTensor converts 784 raw uint8 pixels to a [1, 28, 28] tensor.
func rawBytesToTensor(data []byte) Tensor {
	t := NewTensor(1, InputHeight, InputWidth)
	for i, b := range data {
		t.Data[i] = float32(b) / 255.0
	}
	return t
}

// toGrayscale converts any image to a *image.Gray.
func toGrayscale(src image.Image) *image.Gray {
	if g, ok := src.(*image.Gray); ok {
		return g
	}
	b := src.Bounds()
	dst := image.NewGray(b)
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			c := color.GrayModel.Convert(src.At(x, y))
			dst.SetGray(x, y, c.(color.Gray))
		}
	}
	return dst
}

// bilinearResize resizes a grayscale image to w×h using bilinear interpolation.
func bilinearResize(src *image.Gray, w, h int) *image.Gray {
	sb := src.Bounds()
	sw := sb.Max.X - sb.Min.X
	sh := sb.Max.Y - sb.Min.Y

	if sw == w && sh == h {
		return src
	}

	dst := image.NewGray(image.Rect(0, 0, w, h))
	xScale := float64(sw) / float64(w)
	yScale := float64(sh) / float64(h)

	for dy := 0; dy < h; dy++ {
		fy := (float64(dy)+0.5)*yScale - 0.5
		y0 := int(math.Floor(fy))
		y1 := y0 + 1
		wy := float32(fy - math.Floor(fy))
		y0 = clampInt(y0+sb.Min.Y, sb.Min.Y, sb.Max.Y-1)
		y1 = clampInt(y1+sb.Min.Y, sb.Min.Y, sb.Max.Y-1)

		for dx := 0; dx < w; dx++ {
			fx := (float64(dx)+0.5)*xScale - 0.5
			x0 := int(math.Floor(fx))
			x1 := x0 + 1
			wx := float32(fx - math.Floor(fx))
			x0 = clampInt(x0+sb.Min.X, sb.Min.X, sb.Max.X-1)
			x1 = clampInt(x1+sb.Min.X, sb.Min.X, sb.Max.X-1)

			v00 := float32(src.GrayAt(x0, y0).Y)
			v10 := float32(src.GrayAt(x1, y0).Y)
			v01 := float32(src.GrayAt(x0, y1).Y)
			v11 := float32(src.GrayAt(x1, y1).Y)

			v := v00*(1-wx)*(1-wy) + v10*wx*(1-wy) + v01*(1-wx)*wy + v11*wx*wy
			dst.SetGray(dx, dy, color.Gray{Y: uint8(v)})
		}
	}
	return dst
}

// grayToTensor converts a grayscale image to a [1, H, W] tensor normalized to [0,1].
func grayToTensor(img *image.Gray) Tensor {
	b := img.Bounds()
	h := b.Max.Y - b.Min.Y
	w := b.Max.X - b.Min.X
	t := NewTensor(1, h, w)
	i := 0
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			t.Data[i] = float32(img.GrayAt(x, y).Y) / 255.0
			i++
		}
	}
	return t
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
