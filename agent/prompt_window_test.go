package main

import (
	"context"
	"encoding/binary"
	"io"
	"net"
	"testing"
	"time"
)

func TestPromptWindow(t *testing.T) {
	for _, tt := range []struct {
		rtt, p95            float64
		samples, rows, want int
	}{
		{0.2, 0.4, 21, 12, 2},
		{3, 7, 3, 12, 3},
		{8, 22, 21, 12, 5},
		{50, 100, 3, 12, 8},
		{50, 100, 3, 4, 4},
		{50, 100, 1, 12, 2},
	} {
		metrics := []linkMetric{
			{RTTMS: 100, P95MS: 200, Samples: 21},
			{RTTMS: tt.rtt, P95MS: tt.p95, Samples: tt.samples, Selected: true},
		}
		if got := promptWindow(metrics, tt.rows); got != tt.want {
			t.Errorf("%+v: got %d", tt, got)
		}
	}
}

func promptPipe(t *testing.T, discard int) (*agent, *session, net.Conn, chan []byte) {
	t.Helper()
	owner := policyOwner(t)
	a, _ := catalogDesktop(t, owner)
	a.sdkLinks = map[string]string{}
	m := largeModels[4]
	if !a.catalog.change(catalogToggle(owner, m.id, true)) {
		t.Fatal("enable test model")
	}
	s := a.newSession("peer", "primary", largeBudgetMiB, 600)
	s.State, s.Workload, s.Caller = "active", "catalog", "sdk"
	s.Trusted, s.Unlimited, s.Reconnect, s.attached = true, true, true, true
	s.deadline = time.Time{}
	s.Metrics = []linkMetric{{Selected: true, RTTMS: 25, P95MS: 35, Samples: 3}}
	var err error
	s.bank, _, err = s.bank.planLarge(m.header(1, 17, uint16(discard)))
	if err != nil {
		t.Fatal(err)
	}
	a.out = []*session{s}
	client, peer := net.Pipe()
	s.data = client
	peer.SetDeadline(time.Now().Add(5 * time.Second))
	t.Cleanup(func() { s.cancel(); client.Close(); peer.Close() })
	rows := make(chan []byte, discard+1)
	for i := 0; i <= discard; i++ {
		row := make([]byte, stageRowBytes+1)
		row[0], row[1] = 1, byte(i)
		rows <- row
	}
	return a, s, peer, rows
}

func TestSinglePromptOrdered(t *testing.T) {
	const discard = 19
	for _, tt := range []struct {
		name  string
		group int
	}{{"serial peer", 1}, {"full window", 8}} {
		t.Run(tt.name, func(t *testing.T) {
			a, s, peer, rows := promptPipe(t, discard)
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			done := make(chan error, 1)
			go func() {
				defer peer.Close()
				for start := 0; start < discard; start += tt.group {
					end := min(start+tt.group, discard)
					for i := start; i < end; i++ {
						body, err := readExpert(peer, 0)
						if err != nil || !isPromptStep(body) || int(binary.BigEndian.Uint16(body[24:])) != i ||
							int(body[largeHeader]) != i {
							done <- errProtocol
							return
						}
					}
					for i := start; i < end; i++ {
						if err := writeExpert(peer, []byte{1, 255, 255, 255, 255}); err != nil {
							done <- err
							return
						}
					}
				}
				body, err := readExpert(peer, 0)
				if err != nil || !isPromptStep(body) || int(binary.BigEndian.Uint16(body[24:])) != discard {
					done <- errProtocol
					return
				}
				done <- writeExpert(peer, []byte{1, 42, 0, 0, 0})
			}()
			peak, sent := 0, 0
			n, err := a.singlePrompt(ctx, s, largeModels[4], 17, discard+1, rows,
				func() bool { return true }, func(i int) {
					if i != sent+1 {
						t.Errorf("out of order progress %d after %d", i, sent)
					}
					sent = i
					peak = max(peak, i-int(s.bank.largePosition))
				})
			if err != nil || n != discard || sent != discard || s.bank.largePosition != discard ||
				len(rows) != 1 || peak > maxPromptWindow || peak < tt.group {
				t.Fatalf("n=%d, sent=%d, committed=%d, remaining=%d, peak=%d, err=%v",
					n, sent, s.bank.largePosition, len(rows), peak, err)
			}
			// A stray reader could consume the first real prediction.
			row := <-rows
			reply, err := a.expertCall(s, append(largeModels[4].header(2, 17, discard), row[1:]...))
			if err != nil || binary.LittleEndian.Uint32(reply[1:]) != 42 || s.bank.largePosition != discard+1 {
				t.Fatal("primary did not resume", err)
			}
			if err := <-done; err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestSinglePromptStopsOnFailure(t *testing.T) {
	for _, reason := range []string{"bad token", "bad status", "short ack", "revoked", "session ended", "blocked write"} {
		t.Run(reason, func(t *testing.T) {
			a, s, peer, rows := promptPipe(t, 4)
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			done := make(chan error, 1)
			go func() {
				if reason == "blocked write" {
					_, err := io.ReadFull(peer, make([]byte, 1))
					cancel()
					done <- err
					return
				}
				if _, err := readExpert(peer, 0); err != nil {
					done <- err
					return
				}
				switch reason {
				case "bad token":
					done <- writeExpert(peer, []byte{1, 42, 0, 0, 0})
				case "bad status":
					done <- writeExpert(peer, []byte{0, 255, 255, 255, 255})
				case "short ack":
					// The invalid frame length alone must interrupt the writer.
					_, err := peer.Write([]byte{expertMarker, 0, 0, 0, 1})
					done <- err
				default:
					done <- nil // Hold the first ACK indefinitely.
				}
			}()
			allowed := true
			n, err := a.singlePrompt(ctx, s, largeModels[4], 17, 5, rows,
				func() bool { return allowed }, func(int) {
					switch reason {
					case "revoked":
						allowed = false
					case "session ended":
						s.cancel()
					}
				})
			if err == nil || n != 0 || s.bank.largePosition != 0 || ctx.Err() == context.DeadlineExceeded {
				t.Fatalf("n=%d, committed=%d, err=%v, ctx=%v", n, s.bank.largePosition, err, ctx.Err())
			}
			if err := <-done; err != nil {
				t.Fatal(err)
			}
			if _, err := peer.Read(make([]byte, 1)); err != io.EOF {
				t.Fatal("stream still usable after failure", err)
			}
		})
	}
}

func TestSinglePromptEligibility(t *testing.T) {
	a, s, _, rows := promptPipe(t, 1)
	n, err := a.singlePrompt(t.Context(), s, largeModels[4], 17, 2, rows,
		func() bool { return true }, func(int) { t.Error("unexpected prefill") })
	if err != nil || n != 0 || len(rows) != 2 {
		t.Fatal("short prompt was consumed")
	}
	for _, offset := range []int{-1, 1, maxPromptWindow} {
		// The first prediction cannot be planned ahead of the discard ACK.
		body := append(largeModels[4].header(2, 17, uint16(offset)), make([]byte, stageRowBytes)...)
		a.mu.Lock()
		_, _, err := a.planExpertLocked(s, body, offset)
		a.mu.Unlock()
		if err == nil {
			t.Fatal("accepted invalid advance", offset)
		}
	}
}

func TestSinglePromptChecksBeforeWrite(t *testing.T) {
	for _, reason := range []string{"untrusted", "nonfinite", "access withdrawn"} {
		t.Run(reason, func(t *testing.T) {
			a, s, peer, _ := promptPipe(t, 3)
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			row := make([]byte, stageRowBytes+1)
			row[0] = 1
			switch reason {
			case "untrusted":
				s.Trusted = false
			case "nonfinite":
				binary.LittleEndian.PutUint16(row[1:], 0x7f80)
			}
			rows := make(chan []byte, 1)
			rows <- row
			_, err := a.singlePrompt(ctx, s, largeModels[4], 17, 4, rows,
				func() bool { return reason != "access withdrawn" }, func(int) { t.Error("unexpected write") })
			if err == nil || ctx.Err() != nil || s.bank.largePosition != 0 {
				t.Fatal("invalid request reached the wire", err)
			}
			if _, err := peer.Read(make([]byte, 1)); err != io.EOF {
				t.Fatal("stream still usable", err)
			}
		})
	}
}

// Declining the second route must leave ordinary phase-2 frames usable
// on the original authenticated TLS connection.
func TestSinglePromptAfterDeclinedPair(t *testing.T) {
	const discard = 12
	a, b, s, in, pipe := promptPair(t, discard)
	ctx, cancel := context.WithTimeout(t.Context(), 4*time.Second)
	defer cancel()
	s.promptLinks.other.target = s.routes[0].target
	m := largeModels[3]
	rows := make(chan []byte, discard+1)
	for i := 0; i <= discard; i++ {
		row := make([]byte, stageRowBytes+1)
		row[0], row[1] = 1, byte(i)
		rows <- row
	}
	allowed := func() bool { return true }
	progress := func(int) {}
	n, _, err := a.pairedPrompt(ctx, s, m, 29, discard+1, rows, allowed, progress)
	if err != nil || n != 0 || len(rows) != discard+1 {
		t.Fatal("declined pair consumed a row", err)
	}
	done := make(chan error, 1)
	go func() {
		for i := 0; i < discard; i++ {
			var row [4 + stageRowBytes]byte
			if _, err := io.ReadFull(pipe, row[:]); err != nil || binary.LittleEndian.Uint32(row[:]) != stageRowBytes ||
				int(row[4]) != i {
				done <- errProtocol
				return
			}
			if _, err := pipe.Write([]byte{5, 0, 0, 0, 1, 255, 255, 255, 255}); err != nil {
				done <- err
				return
			}
		}
		done <- nil
	}()
	n, err = a.singlePrompt(ctx, s, m, 29, discard+1, rows, allowed, progress)
	if err != nil || n != discard || len(rows) != 1 || s.bank.largePosition != discard {
		t.Fatal("primary prefill failed", n, err)
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if !b.live(in) || in.bank.largePosition != discard || in.promptLinks != nil {
		t.Fatal("provider did not commit the ordered prefix")
	}
}
