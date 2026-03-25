// Package bench implements the "akara-ocr bench" command.
package bench

import (
	"fmt"
	"os"
	"text/tabwriter"

	"github.com/spf13/cobra"

	"github.com/timholm/akara-ocr/internal/benchmark"
	"github.com/timholm/akara-ocr/internal/inference"
	"github.com/timholm/akara-ocr/internal/models"
)

// New returns the cobra command for the bench subcommand.
func New() *cobra.Command {
	var samples int

	cmd := &cobra.Command{
		Use:   "bench",
		Short: "Benchmark OCR models on synthetic Myanmar digit images",
		Long: `Run latency and energy benchmarks for all model variants.

The benchmark generates synthetic 28×28 grayscale images, runs inference on
each model, and prints a per-model summary table.`,
		RunE: func(cmd *cobra.Command, args []string) error {
			return run(samples)
		},
	}

	cmd.Flags().IntVar(&samples, "samples", 50, "number of samples per model")
	return cmd
}

func run(samples int) error {
	fmt.Fprintln(os.Stderr, "loading models...")
	reg, err := models.NewRegistry()
	if err != nil {
		return fmt.Errorf("init registry: %w", err)
	}

	modelList := reg.Router().Models()
	if len(modelList) == 0 {
		return fmt.Errorf("no models loaded")
	}

	all := make([]inference.Model, len(modelList))
	copy(all, modelList)

	cfg := benchmark.Config{Samples: samples, ImageSeed: 42}
	results, err := benchmark.RunAll(all, cfg)
	if err != nil {
		return fmt.Errorf("benchmark: %w", err)
	}

	w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, "MODEL\tSAMPLES\tAVG_LAT\tP95_LAT\tAVG_MJ\tTOTAL_MJ")
	for _, r := range results {
		fmt.Fprintf(w, "%s\t%d\t%s\t%s\t%.4f\t%.4f\n",
			r.Kind,
			r.Samples,
			benchmark.FormatDuration(r.AvgLatMs),
			benchmark.FormatDuration(r.P95LatMs),
			r.AvgMJReq,
			r.TotalMJ,
		)
	}
	_ = w.Flush()
	return nil
}
