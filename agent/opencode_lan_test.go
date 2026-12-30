package main

import (
	"context"
	"fmt"
	"net"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
)

// Only expose the isolated worker model on a random loopback port.
type lanWorkerBackend struct{ *openCodeBridge }

func (b lanWorkerBackend) start(ctx context.Context, model, prompt string, j *openCodeJob) (func(), int, string) {
	if model != workerPrefix+largeModels[vulkanModelCode].id && model != workerPrefix+mixedDeepSeek && model != workerPrefix+q4DeepSeek {
		return nil, 404, "Choose the DeepSeek worker."
	}
	start := time.Now()
	stop, code, msg := b.openCodeBridge.start(ctx, model, prompt, j)
	if code != 0 {
		fmt.Println("REJECT", code, msg)
		return nil, code, msg
	}
	return func() {
		stop()
		fmt.Printf("WORKER remote=%t prompt=%d ms=%d q4=%t bytes=%d read_ms=%d\n", j.peer.Load() != nil, j.promptTokens, time.Since(start).Milliseconds(), j.routedQ4, j.weightReadBytes, j.weightWaitMS)
	}, 0, ""
}

func runOpenCodeLAN(t *testing.T, ctx context.Context, bridge *openCodeBridge, group string) {
	t.Helper()
	server := httptest.NewUnstartedServer(nil)
	host := server.Listener.Addr().String()
	if !strings.HasPrefix(host, "127.0.0.1:") {
		t.Fatal("requires IPv4 loopback")
	}
	server.Config.BaseContext = func(net.Listener) context.Context { return ctx }
	server.Config.Handler = openCodeHandler{host, lanWorkerBackend{bridge}}
	server.Config.ReadHeaderTimeout = 5 * time.Second
	server.Config.ReadTimeout = 15 * time.Second
	server.Start()
	defer server.Close()
	fmt.Println("BRIDGE", host)
	a := bridge.owner
	for {
		var command string
		if _, err := fmt.Fscan(os.Stdin, &command); err != nil || command == "STOP" {
			return
		}
		if command != "LOCAL" && (command != "CLUSTER" || group == "") || ctx.Err() != nil {
			t.Fatal("invalid command or expired test")
		}
		a.mu.Lock()
		if a.team.busy() {
			a.mu.Unlock()
			t.Fatal("previous work still active")
		}
		a.cluster.ActiveID = ""
		if command == "CLUSTER" {
			a.cluster.ActiveID = group
		}
		var mode byte
		if a.q4 != nil {
			mode = localQ4
		}
		pair := a.metalPairModeLocked(largeModels[vulkanModelCode], false, mode)
		a.mu.Unlock()
		fmt.Printf("MODE %s pair=%t available=%d\n", command, pair, hardware.AvailableMiB())
	}
}
