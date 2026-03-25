// Akara-OCR: energy-aware Myanmar digit recognition inference server.
//
// Install:
//
//	go install github.com/timholm/akara-ocr@latest
//
// Usage:
//
//	akara-ocr serve [--addr :8080] [--budget balanced]
//	akara-ocr bench [--samples 100]
package main

import (
	"fmt"
	"os"

	"github.com/spf13/cobra"

	benchcmd "github.com/timholm/akara-ocr/cmd/bench"
	servercmd "github.com/timholm/akara-ocr/cmd/server"
)

func main() {
	root := &cobra.Command{
		Use:   "akara-ocr",
		Short: "Energy-aware Myanmar OCR inference server",
		Long: `Akara-OCR is a production-grade single-binary OCR server for Myanmar digits.

It embeds multiple CNN architectures (small/base/large) and auto-selects the
most efficient model that satisfies the caller's accuracy/latency/energy SLA.`,
	}

	root.AddCommand(servercmd.New())
	root.AddCommand(benchcmd.New())

	if err := root.Execute(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
