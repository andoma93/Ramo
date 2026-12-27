package main

import (
	"bytes"
	"crypto/tls"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// TestTrialSavedAccessAndRevocation uses two simultaneous loopback providers.
// Only pairing decisions touch the temporary directory. The private test
// certificate is reconstructed from an in-memory record on every restart.
func TestTrialSavedAccessAndRevocation(t *testing.T) {
	client := testAgent(t)
	owner := generate()
	path := filepath.Join(t.TempDir(), "pairing.json")
	const primaryMiB, otherMiB = 64, 8
	const once, save, automatic, decline = "once", "save", "automatic", "decline"

	// Do not include an agent snapshot, path or identity in failure output.
	wait := func(what string, ready func() bool) {
		t.Helper()
		until := time.Now().Add(10 * time.Second)
		for !ready() {
			if time.Now().After(until) {
				t.Fatalf("timed out waiting for %s", what)
			}
			time.Sleep(2 * time.Millisecond)
		}
	}
	outgoing := func(p *agent) *sessionView {
		for _, s := range client.snapshot().Outgoings {
			if s.Fingerprint == p.me.fingerprint {
				return &s
			}
		}
		return nil
	}
	process := func(p *agent) *worker {
		t.Helper()
		p.mu.Lock()
		defer p.mu.Unlock()
		if p.in == nil || p.in.worker == nil || p.in.worker.cmd.Process == nil {
			t.Fatal("expected a live memory worker")
		}
		return p.in.worker
	}
	stopped := func(w *worker) {
		t.Helper()
		select {
		case <-w.exited:
		case <-time.After(5 * time.Second):
			t.Fatal("worker survived its grant")
		}
	}
	restart := func(paired, saved bool) *agent {
		t.Helper()
		d := loadRecord(owner)
		d.path = path
		p := newAgent(d, client.worker)
		t.Cleanup(func() { p.action(command{Op: "reset"}) })
		v := p.snapshot()
		if !v.Persistent || v.Offer || v.Browse || v.Incoming != nil || v.AccessError != "" ||
			len(v.Outgoings) != 0 || (!paired && len(v.Known) != 0) {
			t.Fatal("provider did not start offline with the expected identity")
		}
		for _, link := range v.Links {
			if link.Enabled || link.Port != 0 {
				t.Fatal("restart enabled an interface")
			}
		}
		if paired && (len(v.Known) != 1 || v.Known[0].Fingerprint != client.me.fingerprint ||
			v.Known[0].Blocked || (v.Known[0].Access != nil) != saved) {
			t.Fatal("unexpected persisted access")
		}
		if saved {
			want := accessView{Workload: "blocks", Link: "test", Mib: primaryMiB, Seconds: 120}
			if *v.Known[0].Access != want {
				t.Fatal("saved grant changed across restart")
			}
		}
		return p
	}
	request := func(p *agent, mib int, mode string) string {
		t.Helper()
		r := provide(t, p)
		terms := workload("request", "blocks", "", mib, false)
		client.mu.Lock()
		client.startReviewLocked([]route{r}, terms)
		client.mu.Unlock()
		wait("pinned provider review", func() bool { return outgoing(p) != nil })
		out := outgoing(p)
		if out == nil || out.State != "verify" || out.Peer != r.run || p.snapshot().Incoming != nil {
			t.Fatal("provider activated before confirmation")
		}
		invoke(t, client, query{command: workload("confirm", "blocks", out.Id, mib, false)})
		wait("incoming request", func() bool { return p.snapshot().Incoming != nil })
		in := p.snapshot().Incoming
		if in == nil || in.Fingerprint != client.me.fingerprint || in.Workload != "blocks" ||
			in.Adaptive || in.Mib != mib || in.Seconds != terms.Seconds || in.Route != r.link ||
			in.Automatic != (mode == automatic) || in.Used != 0 {
			t.Fatal("incoming request did not match the reviewed terms")
		}
		if mode != automatic {
			if in.State != "pending" {
				t.Fatal("request bypassed manual review")
			}
			if mode == decline {
				p.action(command{Op: "close", Id: in.Id})
				wait("declined request", func() bool { return outgoing(p) == nil })
				return ""
			}
			allow := workload("allow", "blocks", in.Id, mib, false)
			allow.Remember = mode == save
			p.action(allow)
		}
		wait("active lease", func() bool { s := outgoing(p); return s != nil && s.State == "active" })
		v := p.snapshot()
		if v.Incoming == nil || v.Incoming.State != "active" || v.Incoming.Automatic != (mode == automatic) ||
			v.AccessError != "" || v.Budget.MaximumMiB < mib || v.Limit < mib || len(v.Known) != 1 ||
			(v.Known[0].Access != nil) != (mode == save || mode == automatic) {
			t.Fatal("unexpected active grant or budget")
		}
		return out.Id
	}
	disconnect := func(p *agent) {
		t.Helper()
		w := process(p)
		p.action(command{Op: "reset"})
		stopped(w)
		wait("disconnected provider", func() bool { return outgoing(p) == nil })
	}
	usage := func(p *agent, id string, used int) {
		t.Helper()
		s, in := outgoing(p), p.snapshot().Incoming
		if s == nil || s.Id != id || s.State != "active" || s.Used != used ||
			in == nil || in.State != "active" || in.Used != used {
			t.Fatal("provider and requester disagree about the allocation")
		}
	}
	// Recreate each expected chunk from its position instead of keeping a
	// second copy of the complete block on the requester.
	buf := make([]byte, chunk)
	transfer := func(id string, block uint64, op string, size int, seed uint64) {
		t.Helper()
		for offset := 0; offset < size; offset += chunk {
			for i := 0; i < len(buf); i += 8 {
				binary.LittleEndian.PutUint64(buf[i:], seed^uint64(offset+i))
			}
			q := query{command: command{Op: op, Id: id}, Block: block, Offset: offset, Size: chunk}
			if op == "write" {
				q.Data = buf
				invoke(t, client, q)
			} else if !bytes.Equal(invoke(t, client, q).Data, buf) {
				t.Fatal("returned bytes differ from the original payload")
			}
		}
	}
	allocateBlock := func(id string, mib int) uint64 {
		return invoke(t, client, query{command: command{Op: "allocate", Id: id}, Size: mib * MiB}).Block
	}
	releaseBlock := func(id string, block uint64) {
		invoke(t, client, query{command: command{Op: "release", Id: id}, Block: block})
	}

	// The second provider holds the same live block across every restart.
	other := testAgent(t)
	keep := request(other, otherMiB, once)
	otherWorker := process(other)
	held := allocateBlock(keep, otherMiB)
	transfer(keep, held, "write", otherMiB*MiB, 17)
	usage(other, keep, otherMiB*MiB)
	first := restart(false, false)
	request(first, primaryMiB, once)
	disconnect(first)

	// A one-time approval pairs the device but still requires manual review.
	second := restart(true, false)
	request(second, primaryMiB, save)
	disconnect(second)
	active := restart(true, true)
	id := request(active, primaryMiB, automatic)
	if len(client.snapshot().Outgoings) != 2 || process(other) != otherWorker {
		t.Fatal("restart replaced an unrelated grant")
	}
	b := active.snapshot().Budget
	t.Logf("Loopback TLS, two providers. Host available_mib=%d reserve_mib=%d recommended_mib=%d maximum_mib=%d",
		b.AvailableMiB, b.ReserveMiB, b.RecommendedMiB, b.MaximumMiB)

	original := process(active)
	full := allocateBlock(id, primaryMiB)
	transfer(id, full, "write", primaryMiB*MiB, 29)
	usage(active, id, primaryMiB*MiB)
	usage(other, keep, otherMiB*MiB)
	transfer(id, full, "read", primaryMiB*MiB, 29)
	active.sampleWorkerRSS()
	if rss := active.snapshot().Incoming.WorkerRSSBytes; rss > 0 {
		t.Logf("Before release allocated_bytes=%d worker_rss_bytes=%d", primaryMiB*MiB, rss)
	}
	releaseBlock(id, full)
	usage(active, id, 0)
	stopped(original)
	replacement := process(active)
	if replacement == original {
		t.Fatal("empty large store retained its old worker")
	}
	if active.snapshot().Incoming.WorkerRSSBytes != 0 {
		t.Fatal("replacement inherited the retired worker's RSS")
	}
	t.Logf("Automatic grant verified_mib=%d combined_used_mib=%d released_used_bytes=0 retired_workers=1",
		primaryMiB, primaryMiB+otherMiB)

	// Start a new block on the replacement worker. Interrupt a real TLS
	// frame after half its payload, while the independent control link lives.
	partial := allocateBlock(id, primaryMiB)
	if partial <= full {
		t.Fatal("recycled an earlier block ID")
	}
	transfer(id, partial, "write", MiB, 71)
	readPartial := query{command: command{Op: "read", Id: id}, Block: partial, Size: 1}
	if client.handle(t.Context(), readPartial, &reply{}) == nil {
		t.Fatal("unpublished block was readable")
	}
	usage(active, id, primaryMiB*MiB)
	client.mu.Lock()
	s := client.outgoingLocked(id)
	var conn *tls.Conn
	if s != nil {
		conn, _ = s.data.(*tls.Conn)
	}
	client.mu.Unlock()
	if conn == nil || conn.ConnectionState().Version != tls.VersionTLS13 || conn.SetDeadline(time.Now().Add(5*time.Second)) != nil {
		t.Fatal("expected an attached TLS 1.3 data connection")
	}
	h := frame(write, partial, MiB, chunk)
	if n, err := conn.Write(h[:]); n != len(h) || err != nil {
		t.Fatal("write header failed")
	}
	if n, err := conn.Write(buf[:chunk/2]); n != chunk/2 || err != nil {
		t.Fatal("partial payload failed")
	}
	started := time.Now()
	active.action(command{Op: "revokeAccess", Fingerprint: client.me.fingerprint})
	stopped(replacement)
	wait("revocation", func() bool { return outgoing(active) == nil })
	elapsed := time.Since(started)
	if n, err := conn.Read(buf[:1]); n != 0 || err == nil || errors.Is(err, os.ErrDeadlineExceeded) {
		t.Fatal("incomplete frame was acknowledged or data channel remained open")
	}
	if !errors.Is(client.handle(t.Context(), readPartial, &reply{}), errUnavailable) ||
		active.snapshot().Incoming != nil || client.snapshot().Ended[id] == "" {
		t.Fatal("revoked grant remained accessible")
	}
	active.action(command{Op: "reset"})
	again := restart(true, false)
	request(again, primaryMiB, decline)
	if len(client.snapshot().Outgoings) != 1 || process(other) != otherWorker {
		t.Fatal("revocation interrupted the second provider")
	}
	usage(other, keep, otherMiB*MiB)
	transfer(keep, held, "read", otherMiB*MiB, 17)
	releaseBlock(keep, held)
	usage(other, keep, 0)
	disconnect(other)
	if len(client.snapshot().Outgoings) != 0 {
		t.Fatal("trial left a live grant")
	}
	t.Logf("Revocation acknowledged_bytes=%d partial_frame_bytes=%d stop_observed_ms=%.2f next_request_manual=true",
		MiB, chunk/2, float64(elapsed)/float64(time.Millisecond))
	t.Logf("Surviving grant verified_mib=%d released_used_bytes=0 final_grants=0", otherMiB)
}
