package main

import (
	"bytes"
	"encoding/json"
	"sync"
	"testing"
	"time"
)

func TestWorkerRSS(t *testing.T) {
	kinds := []string{"blocks", "moe"}
	if expertSupported {
		kinds = append(kinds, "qwen")
	}
	for _, kind := range kinds {
		t.Run(kind, func(t *testing.T) {
			var client, provider *agent
			if kind == "qwen" {
				client, provider, _ = expertGrant(t, "normal")
			} else {
				client, provider = testAgent(t), testAgent(t)
				connectWork(t, client, provider, provide(t, provider), kind, 16, 16, false)
			}
			checkJSON := func(value any, present bool) {
				t.Helper()
				b, err := json.Marshal(value)
				if err != nil || bytes.Contains(b, []byte(`"workerRSSBytes"`)) != present ||
					bytes.Contains(bytes.ToLower(b), []byte(`"pid"`)) {
					t.Fatal("unexpected process information in JSON")
				}
			}
			checkJSON(provider.snapshot().Incoming, false)
			before := time.Now()
			provider.sampleWorkerRSS()
			view := provider.snapshot().Incoming
			if view == nil || view.WorkerRSSBytes < 0 {
				t.Fatal("invalid provider measurement")
			}
			checkJSON(view, view.WorkerRSSBytes > 0)
			client.sampleWorkerRSS()
			checkJSON(client.snapshot(), false)
			provider.mu.Lock()
			stamp := provider.lastRSSSample
			wire := provider.in.terms("ready")
			provider.mu.Unlock()
			checkJSON(wire, false)
			provider.sampleWorkerRSS()
			if stamp.Before(before) || (time.Since(stamp) < time.Second && provider.lastRSSSample != stamp) ||
				!client.lastRSSSample.IsZero() {
				t.Fatal("missing, excessive or requester-side sampling")
			}
			if view.WorkerRSSBytes == 0 {
				t.Log("OS did not report a resident set")
			} else {
				t.Logf("worker_rss_bytes=%d", view.WorkerRSSBytes)
			}

			// A new sampling interval can overlap teardown and UI refreshes.
			provider.mu.Lock()
			provider.lastRSSSample = time.Now().Add(-time.Second)
			provider.mu.Unlock()
			var wg sync.WaitGroup
			start := make(chan struct{})
			for range 8 {
				wg.Go(func() {
					<-start
					provider.sampleWorkerRSS()
					provider.snapshot()
				})
			}
			close(start)
			provider.action(command{Op: "close", Id: view.Id})
			wg.Wait()
			provider.sampleWorkerRSS()
			if provider.snapshot().Incoming != nil {
				t.Fatal("measurement retained an ended grant")
			}
			checkJSON(provider.snapshot(), false)
		})
	}
}
