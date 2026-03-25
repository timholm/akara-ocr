// Package config handles server configuration via environment variables and defaults.
package config

import (
	"os"
	"strconv"
)

// Config holds all runtime configuration.
type Config struct {
	// ListenAddr is the TCP address the REST server binds to (default ":8080").
	ListenAddr string

	// DefaultBudget controls model selection when no per-request budget is set.
	// Values: fast | balanced | accurate
	DefaultBudget string

	// LogLevel: debug | info | warn | error
	LogLevel string
}

// Load reads configuration from environment variables, applying defaults.
func Load() Config {
	c := Config{
		ListenAddr:    ":8080",
		DefaultBudget: "balanced",
		LogLevel:      "info",
	}

	if v := os.Getenv("AKARA_LISTEN"); v != "" {
		c.ListenAddr = v
	}
	if v := os.Getenv("AKARA_BUDGET"); v != "" {
		c.DefaultBudget = v
	}
	if v := os.Getenv("AKARA_LOG_LEVEL"); v != "" {
		c.LogLevel = v
	}
	return c
}

// getEnvInt reads an integer env var with a default.
func getEnvInt(key string, def int) int {
	v := os.Getenv(key)
	if v == "" {
		return def
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return def
	}
	return n
}

// Unused but exported for testing convenience.
var GetEnvInt = getEnvInt
