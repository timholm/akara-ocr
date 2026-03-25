// Package server implements the "akara-ocr serve" command.
package server

import (
	"fmt"
	"net/http"
	"os"

	"github.com/spf13/cobra"

	"github.com/timholm/akara-ocr/internal/api"
	"github.com/timholm/akara-ocr/internal/config"
	"github.com/timholm/akara-ocr/internal/models"
)

// New returns the cobra command for the serve subcommand.
func New() *cobra.Command {
	var (
		addr   string
		budget string
	)

	cmd := &cobra.Command{
		Use:   "serve",
		Short: "Start the Akara OCR inference server",
		Long: `Start an HTTP inference server that exposes Myanmar digit recognition via
a REST API.

Endpoints:
  POST /v1/recognize  – submit an image, receive digit + probability scores
  GET  /v1/models     – list available model variants
  GET  /v1/health     – liveness probe
  GET  /v1/energy     – per-session energy statistics`,
		RunE: func(cmd *cobra.Command, args []string) error {
			return run(addr, budget)
		},
	}

	cfg := config.Load()
	cmd.Flags().StringVar(&addr, "addr", cfg.ListenAddr, "TCP address to listen on")
	cmd.Flags().StringVar(&budget, "budget", cfg.DefaultBudget, "default model budget (fast|balanced|accurate)")

	return cmd
}

func run(addr, budget string) error {
	fmt.Fprintf(os.Stderr, "loading models...\n")
	reg, err := models.NewRegistry()
	if err != nil {
		return fmt.Errorf("init registry: %w", err)
	}

	srv := api.NewServer(reg)

	fmt.Fprintf(os.Stderr, "akara-ocr listening on %s (default budget: %s)\n", addr, budget)
	if err := http.ListenAndServe(addr, srv.Handler()); err != nil {
		return fmt.Errorf("server: %w", err)
	}
	return nil
}
