package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"testing"
	"time"
)

// Feed the original wire tests through the same interactive path as the CLI.
func wholeExchange(in io.Writer, out io.Reader, groups []wholeGroup, started time.Time, loaded chan struct{}) ([]wholeResult, int64, error) {
	w, err := startWholeWorker(context.Background(), func(ctx context.Context, w *wholeWorker) (wholeStats, error) {
		setup, err := wholeReady(out, started, w.ready)
		if err == nil {
			close(loaded)
			err = w.serve(ctx, in, out, func() error { return nil }, wholeIdle)
		}
		return wholeStats{SetupNs: setup}, err
	})
	if err != nil {
		return nil, 0, err
	}
	var results []wholeResult
	for _, g := range groups {
		r, err := w.Run(g)
		if err != nil {
			stats, _ := w.Close()
			return nil, stats.SetupNs, err
		}
		results = append(results, r)
	}
	stats, err := w.Close()
	return results, stats.SetupNs, err
}

func syntheticWhole(t *testing.T, parent context.Context, idle time.Duration, check func(context.Context) error) (*wholeWorker, wholeGroup) {
	t.Helper()
	g := wholeGroup{Prompts: [][]uint32{{9}}, Output: 1}
	var b bytes.Buffer
	for token := uint32(11); token <= 13; token++ {
		b.Write([]byte{29, 0, 0, 0, 1})
		for _, n := range []uint64{wholeKVPerToken, 3000 * MiB, 1} {
			b.Write(binary.LittleEndian.AppendUint64(nil, n))
		}
		b.Write(binary.LittleEndian.AppendUint32(nil, token))
	}
	w, err := startWholeWorker(parent, func(ctx context.Context, w *wholeWorker) (wholeStats, error) {
		close(w.ready)
		err := w.serve(ctx, io.Discard, timedFixtureReader{&b}, func() error { return check(ctx) }, idle)
		return wholeStats{CloseNs: 5}, err
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { w.Close() })
	return w, g
}

func waitWholeShutdown(t *testing.T, w *wholeWorker, want error) {
	t.Helper()
	select {
	case <-w.done:
	case <-time.After(2 * time.Second):
		t.Fatal("worker retained a finished session")
	}
	for range 2 {
		stats, err := w.Close()
		if !errors.Is(err, want) || stats.CloseNs != 5 {
			t.Fatal("close did not retain the reason or final measurements")
		}
	}
}

func TestWholeReuseThreeGroups(t *testing.T) {
	w, g := syntheticWhole(t, t.Context(), wholeIdle, func(context.Context) error { return nil })
	for i := range 3 {
		result, err := w.Run(g)
		if err != nil || result.Tokens[0][0] != uint32(i+11) {
			t.Fatal("wrong reply from sequential group")
		}
	}
	waitWholeShutdown(t, w, nil)
	if r, err := w.Run(g); err == nil || r.Tokens != nil {
		t.Fatal("accepted a fourth group")
	}
}

func TestWholeReuseStopBetweenGroups(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	w, g := syntheticWhole(t, ctx, wholeIdle, func(context.Context) error { return nil })
	if _, err := w.Run(g); err != nil {
		t.Fatal(err)
	}
	cancel()
	waitWholeShutdown(t, w, context.Canceled)
	if r, err := w.Run(g); err == nil || r.Tokens != nil {
		t.Fatal("revoked session accepted more work")
	}
}

func TestWholeReuseIdleNeverInterruptsActiveWork(t *testing.T) {
	const idle = 100 * time.Millisecond
	first := true
	w, g := syntheticWhole(t, t.Context(), idle, func(ctx context.Context) error {
		if first {
			first = false
			time.Sleep(2 * idle)
		}
		return ctx.Err()
	})
	if _, err := w.Run(g); err != nil {
		t.Fatal("idle timer interrupted an active response")
	}
	waitWholeShutdown(t, w, context.DeadlineExceeded)
}

func TestWholeReuseCloseInFlight(t *testing.T) {
	started := make(chan struct{})
	w, g := syntheticWhole(t, t.Context(), wholeIdle, func(ctx context.Context) error {
		close(started)
		<-ctx.Done()
		return ctx.Err()
	})
	failed := make(chan bool, 1)
	go func() {
		r, err := w.Run(g)
		failed <- errors.Is(err, context.Canceled) && r.Tokens == nil
	}()
	select {
	case <-started:
	case <-time.After(time.Second):
		t.Fatal("group did not start")
	}
	if _, err := w.Run(g); err == nil {
		t.Fatal("accepted overlapping accesses to one pipe")
	}
	if _, err := w.Close(); !errors.Is(err, context.Canceled) || !<-failed {
		t.Fatal("active group survived close")
	}
}

func TestWholeReuseRejectUnavailableGroup(t *testing.T) {
	checks := 0
	w, g := syntheticWhole(t, t.Context(), wholeIdle, func(context.Context) error {
		checks++
		if checks == 2 {
			return errWholeCapacity
		}
		return nil
	})
	r, err := w.Run(g)
	if !errors.Is(err, errWholeCapacity) || r.Tokens != nil {
		t.Fatal("released results before the final headroom check")
	}
	waitWholeShutdown(t, w, errWholeCapacity)
}
