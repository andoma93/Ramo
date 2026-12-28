package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"
)

//go:embed whole_fixtures.json
var wholeFixtureData []byte

type wholeFixture struct {
	wholeGroup
	Hashes []string `json:"hashes"`
}

func wholeFixtures() ([][]wholeFixture, error) {
	var orders [][]wholeFixture
	if bytes.Contains(wholeFixtureData, []byte("null")) || strictJSON(wholeFixtureData, &orders) != nil || len(orders) != 2 {
		return nil, errProtocol
	}
	for _, order := range orders {
		if len(order) != 3 {
			return nil, errProtocol
		}
		for _, f := range order {
			if validateWholeGroups([]wholeGroup{f.wholeGroup}) != nil || f.Output != 32 || len(f.Prompts) != 4 || len(f.Hashes) != 4 {
				return nil, errProtocol
			}
			for _, digest := range f.Hashes {
				if b, err := hex.DecodeString(digest); err != nil || len(b) != sha256.Size {
					return nil, errProtocol
				}
			}
		}
	}
	return orders, nil
}

func wholeLaneMatches(ids []uint32, length int, digest string) bool {
	data, err := json.Marshal(ids)
	sum := sha256.Sum256(data)
	return err == nil && len(ids) == length && hex.EncodeToString(sum[:]) == digest
}

func wholeMatches(f wholeFixture, r wholeResult) bool {
	if len(r.Tokens) != len(f.Hashes) || len(f.Hashes) != len(f.Prompts) {
		return false
	}
	for i, ids := range r.Tokens {
		if !wholeLaneMatches(ids, f.Output, f.Hashes[i]) {
			return false
		}
	}
	return true
}

type wholeOrder struct {
	wholeStats
	Order     int           `json:"order"`
	Groups    []wholeResult `json:"groups"`
	SessionNs int64         `json:"session_ns"`
	Released  bool          `json:"released"`
}

type wholeReport struct {
	Model            string       `json:"model"`
	Revision         string       `json:"revision"`
	ProcessBudgetMiB int          `json:"process_budget_mib"`
	CacheMiB         int          `json:"cache_mib"`
	Orders           []wholeOrder `json:"orders"`
	Matched          int          `json:"matched"`
}

var errWholeMismatch = errors.New("native Qwen output did not match the public reference")

func wholeBenchmark(ctx context.Context, root, worker string) (wholeReport, error) {
	orders, err := wholeFixtures()
	if err != nil {
		return wholeReport{}, err
	}
	report := wholeReport{Model: qwenModel, Revision: shapes[1].asset().Revision,
		ProcessBudgetMiB: wholeBudgetMiB, CacheMiB: wholeCacheMiB}
	for i, order := range orders {
		groups := make([]wholeGroup, len(order))
		for j := range order {
			groups[j] = order[j].wholeGroup
		}
		start := time.Now()
		results, stats, err := runWholeSession(ctx, root, worker, groups, make(chan struct{}))
		elapsed := time.Since(start)
		if err != nil {
			return wholeReport{}, err
		}
		for j, result := range results {
			if !wholeMatches(order[j], result) {
				return wholeReport{}, fmt.Errorf("%w at order %d group %d", errWholeMismatch, i, j)
			}
			report.Matched += len(result.Tokens)
			results[j].Tokens = nil
		}
		report.Orders = append(report.Orders, wholeOrder{wholeStats: stats, Order: i, Groups: results,
			SessionNs: elapsed.Nanoseconds(), Released: true})
	}
	return report, nil
}

// The owner selects a fixed offline benchmark. Never open a desktop identity,
// grant, listener or model URL. No custom directory, token IDs or helper path
// can be supplied on the command line.
func wholeCommand(path string, args []string, output, diagnostic io.Writer) int {
	if len(args) != 1 || args[0] != "--allow-public-prompts" {
		fmt.Fprintln(diagnostic, "Usage: ramo-agent --benchmark-qwen --allow-public-prompts")
		return 2
	}
	dir, err := os.UserConfigDir()
	helper := bundledExpert(path)
	if err != nil || helper == "" {
		fmt.Fprintln(diagnostic, "Use the packaged Apple silicon agent and its native helper.")
		return 1
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	report, err := wholeBenchmark(ctx, filepath.Join(dir, "Ramo", "ClusterModels"), helper)
	if err != nil {
		switch {
		case errors.Is(err, errWholeCapacity), errors.Is(err, errWholeMismatch):
			fmt.Fprintln(diagnostic, err)
		default:
			fmt.Fprintln(diagnostic, "Qwen benchmark incomplete. Check the installed helper, pinned local model and available memory.")
		}
		return 1
	}
	if json.NewEncoder(output).Encode(report) != nil {
		return 1
	}
	return 0
}
