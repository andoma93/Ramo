package main

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"net"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

func idleFixture(key modelKey, files ...os.FileInfo) *modelProcess {
	done := make(chan struct{})
	return &modelProcess{engine: &engine{cancel: sync.OnceFunc(func() { close(done) }), done: done}, key: key, files: files}
}

func weightInfo(t *testing.T, name string) os.FileInfo {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte("weights"), 0600); err != nil {
		t.Fatal(err)
	}
	st, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	return st
}

func TestModelIdleSelection(t *testing.T) {
	file := weightInfo(t, "shard")
	key := modelKey{model: largeModels[4], end: 27, helper: "metal", pin: "peer"}
	for _, reason := range []string{"pin", "model", "helper", "file", "shape", "expired", "same"} {
		t.Run(reason, func(t *testing.T) {
			a := &agent{}
			old := a.registerIdleLocked(idleFixture(key, file))
			files := []os.FileInfo{file}
			wanted := key
			switch reason {
			case "pin":
				wanted.pin = "other"
			case "model":
				wanted.model = largeModels[3]
			case "helper":
				wanted.helper = "other"
			case "shape":
				wanted.end = 10
			case "file":
				files[0] = weightInfo(t, "shard")
			case "expired":
				old.expires = time.Now().Add(-time.Second)
			}
			hit := a.takeIdle(wanted, files)
			select {
			case <-old.done:
				if reason == "same" || hit != nil {
					t.Fatal("incorrect eviction")
				}
			default:
				if reason != "same" || hit != old {
					t.Fatal("reused incompatible process")
				}
				hit.cancel()
			}
			if len(a.idle) != 0 {
				t.Fatal("entry was not consumed")
			}
		})
	}
}

func TestModelIdleTimeoutCannotKillNewUse(t *testing.T) {
	file := weightInfo(t, "shard")
	synctest.Test(t, func(t *testing.T) {
		a := &agent{}
		p := idleFixture(modelKey{model: largeModels[4], end: 27}, file)
		old := a.registerIdleLocked(p)
		time.Sleep(modelIdleTTL / 2)
		if a.takeIdle(p.key, p.files) != old {
			t.Fatal("lost worker")
		}
		a.registerIdleLocked(p)
		a.expireModel(old) // a timer that was already racing checkout
		time.Sleep(modelIdleTTL/2 + time.Millisecond)
		select {
		case <-p.done:
			t.Fatal("old timer killed a new entry")
		default:
		}
		time.Sleep(modelIdleTTL / 2)
		synctest.Wait()
		select {
		case <-p.done:
		default:
			t.Fatal("timer did not release helper")
		}
		if len(a.idle) != 0 {
			t.Fatal("expired entry still visible")
		}
	})
}

func TestModelIdleStageHeadroom(t *testing.T) {
	m := largeModels[4]
	a := &agent{expert: "metal"}
	a.hardware.TotalMiB = 24576
	defer a.purgeIdleLocked()
	first := a.registerIdleLocked(idleFixture(modelKey{model: m, end: m.localBoundary(), helper: a.expert}))
	last := a.registerIdleLocked(idleFixture(modelKey{model: m, first: m.localBoundary(), end: m.layers, helper: a.expert}))
	first.process, last.process = &os.Process{}, &os.Process{}
	close(first.ready)
	fits := func(available, resident int) bool {
		return a.fitsWarmStagesLocked(m, available, func(*os.Process) uint64 { return uint64(resident) * MiB })
	}
	if fits(6904, 1300) {
		t.Fatal("pending reset reduced the memory requirement")
	}
	close(last.ready)
	if !fits(6904, 1300) || !fits(5120, 1300) || fits(5119, 1300) {
		t.Fatal("keep a full helper budget free above the 3072 MiB host reserve")
	}
	if !fits(6904, 132) || fits(6903, 132) || fits(6904, 0) || fits(6904, 2049) {
		t.Fatal("count only the measured part of the two 2048 MiB allocations")
	}
	last.key.pin = "remote"
	if fits(6904, 1300) {
		t.Fatal("a provider cannot subsidize local placement")
	}
	last.key.pin = ""
	last.key.first--
	if fits(6904, 1300) {
		t.Fatal("a different layer boundary cannot reduce the requirement")
	}
	last.key.first++
	first.cancel()
	if fits(6904, 1300) {
		t.Fatal("exited process counted")
	}
}

func TestModelIdleVisibility(t *testing.T) {
	m := largeModels[4]
	slot := &modelSlot{clusterModel: clusterModel{Enabled: true, State: "ready"}}
	a := &agent{caller: "desktop", openCodeEnabled: true, openCode: &openCodeBridge{},
		catalog: &clusterCache{slots: map[string]*modelSlot{m.id: slot}}}
	a.me = &identity{path: "test"}
	idle := a.registerIdleLocked(idleFixture(modelKey{model: m, pin: "peer"}))
	defer a.purgeIdleLocked()
	if !a.catalog.readyForReuse(m.id) {
		t.Fatal("ready checkpoint unavailable")
	}
	check := func(want string) {
		t.Helper()
		if got := a.openCodeViewLocked().Status; got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	}
	const listening = "Listening on this Mac"
	close(idle.ready)
	check(listening)
	local := a.registerIdleLocked(idleFixture(modelKey{model: m}))
	check(listening)
	close(local.ready)
	check(listening + " · Model warm")
	slot.State = "failed"
	if a.catalog.readyForReuse(m.id) {
		t.Fatal("failed checkpoint still eligible")
	}
	a.checkIdleLocked(8192)
	check(listening)
}

func TestModelIdlePressureAndCancellation(t *testing.T) {
	for _, reason := range []string{"pressure", "cancel", "restart", "invalidated"} {
		t.Run(reason, func(t *testing.T) {
			a := &agent{}
			p := idleFixture(modelKey{model: largeModels[4]})
			a.registerIdleLocked(p)
			switch reason {
			case "pressure":
				a.applyPressureLocked(0)
			case "cancel":
				a.cancelGenerationLocked()
			case "restart":
				a.resetLocked("test")
			case "invalidated":
				a.checkIdleLocked(8192)
			}
			select {
			case <-p.done:
			default:
				t.Fatal("worker survived invalidation")
			}
		})
	}
}

func TestModelIdleResetBarrier(t *testing.T) {
	file := weightInfo(t, "shard")
	for _, scenario := range []string{"success", "delivery", "reset", "canceled"} {
		t.Run(scenario, func(t *testing.T) {
			a := &agent{}
			client, server := net.Pipe()
			defer server.Close()
			p := idleFixture(modelKey{model: largeModels[4], end: 27}, file)
			p.in, p.out = client, client
			prev := p.cancel
			p.cancel = sync.OnceFunc(func() { client.Close(); prev() })
			defer p.cancel()
			pending := a.registerIdleLocked(p)
			idle := a.takeIdle(p.key, p.files)
			if idle != pending {
				t.Fatal("claim failed")
			}
			ctx, stop := context.WithCancel(t.Context())
			defer stop()
			got := make(chan *modelUse, 1)
			if scenario == "canceled" {
				stop()
			}
			go func() { got <- idle.resume(ctx, 17) }()
			if scenario == "canceled" {
				if <-got != nil {
					t.Fatal("canceled checkout accepted")
				}
				return
			}
			finished := make(chan struct{})
			go func() { a.completeHandoff([]*idleModel{pending}, scenario != "delivery"); close(finished) }()
			server.SetDeadline(time.Now().Add(4 * time.Second))
			if scenario != "delivery" {
				for _, skip := range []uint16{0, 17} {
					var request [7]byte
					if _, err := io.ReadFull(server, request[:]); err != nil || binary.LittleEndian.Uint32(request[:4]) != 3 || request[4] != 0x52 || binary.LittleEndian.Uint16(request[5:]) != skip {
						t.Fatalf("reset handshake for skip %d failed (%v)", skip, err)
					}
					if scenario == "reset" {
						server.Write([]byte{1, 0, 0, 0, 0})
						break
					}
					if _, err := server.Write([]byte{1, 0, 0, 0, 1}); err != nil {
						t.Fatal(err)
					}
				}
			}
			<-finished
			use := <-got
			if scenario == "success" {
				if use == nil || !use.reused || use.modelProcess != p {
					t.Fatal("worker was not reused")
				}
				stop()
				select {
				case <-p.done:
				case <-time.After(time.Second):
					t.Fatal("next owner cannot cancel")
				}
			} else if use != nil {
				t.Fatal("worker reused after failed delivery or reset")
			}
		})
	}
}

func TestModelIdleVulkanSlot(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a := &agent{}
		release, err := a.claimVulkan(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		if _, err = a.claimVulkan(ctx); !errors.Is(err, context.Canceled) {
			t.Fatal("canceled Vulkan request admitted")
		}
		if _, err = a.claimVulkan(t.Context()); !errors.Is(err, errUnavailable) {
			t.Fatal("two Vulkan children admitted")
		}
		release()
		release, err = a.claimVulkan(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		release()
	})
}
