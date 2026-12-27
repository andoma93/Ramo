package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

func TestExpertLayouts(t *testing.T) {
	var empty expertBank
	reject := func(b expertBank, bodies ...[]byte) {
		t.Helper()
		for _, body := range bodies {
			if _, _, err := b.plan(body); err == nil {
				t.Fatal("unexpected expert transition")
			}
		}
	}
	reject(empty, nil, []byte{1}, []byte{1, 0}, []byte{1, 3}, []byte{1, 1, 1}, []byte{2, 1}, []byte{3, 1}, []byte{4}, []byte{5})
	fullChunk := make([]byte, chunk+1)
	fullChunk[0] = 2
	for _, tc := range []struct {
		layout         byte
		size, width, k int
	}{{1, 221184, 128, 2}, {2, 339738624, 2048, 8}} {
		bank, n, err := empty.plan([]byte{1, tc.layout})
		if err != nil || n != 1 || bank.size != tc.size || bank.remaining != tc.size {
			t.Fatal("bad reservation")
		}
		reject(bank, []byte{1, 1}, []byte{4}, fullChunk[:min(chunk, bank.size)], []byte{3, 1})
		// Reuse a single buffer even for the full layout.
		for bank.remaining > 0 {
			data := fullChunk[:1+min(chunk, bank.remaining)]
			left := bank.remaining - len(data) + 1
			bank, n, err = bank.plan(data)
			if err != nil || n != 1 || bank.remaining != left {
				t.Fatal("incorrect append")
			}
		}
		reject(bank, fullChunk, []byte{1, 2}, []byte{4, 1}, []byte{3}, []byte{3, 0})
		for _, rows := range []int{1, 32, 33} {
			request := make([]byte, 2+rows*(2*tc.width+3*tc.k))
			request[0], request[1] = 3, byte(rows)
			if rows > 32 {
				reject(bank, request)
				continue
			}
			reject(bank, request[:len(request)-1], append(request, 0))
			after, size, err := bank.plan(request)
			if err != nil || size != 1+2*rows*tc.width || after != bank {
				t.Fatal("incorrect output shape")
			}
		}
		if result, n, err := bank.plan([]byte{4}); err != nil || n != 1 || result != empty {
			t.Fatal("release retained a bank")
		}
	}
}

func TestExpertFrames(t *testing.T) {
	var buf bytes.Buffer
	if writeExpert(&buf, []byte{1, 2}) != nil || !bytes.Equal(buf.Bytes(), []byte{0xa7, 0, 0, 0, 2, 1, 2}) {
		t.Fatal("framing changed")
	}
	for _, bad := range [][]byte{{0xa3, 0, 0, 0, 1, 1}, {0xa7, 0, 0, 0, 0}, {0xa7, 255, 255, 255, 255}, {0xa7, 0, 0, 0, 1}, {0xa7, 0, 0, 0, 1, 0}, buf.Bytes()} {
		if _, err := readExpert(bytes.NewReader(bad), 1); err == nil {
			t.Fatal("malformed reply accepted")
		}
	}
	if _, err := readExpert(&buf, 0); err != nil {
		t.Fatal(err)
	}
	if writeExpert(&buf, nil) == nil || writeExpert(&buf, make([]byte, chunk+2)) == nil {
		t.Fatal("invalid length")
	}
}

func expertCommand(op, id string) command {
	return command{Op: op, Id: id, Workload: "qwen", Mib: 384, Seconds: 120, Model: true, Cpu: true, Gpu: true}
}

func TestExpertPermissions(t *testing.T) {
	c := expertCommand("request", "")
	if !c.permits("qwen", false, 384) || c.permits("qwen", false, 383) || c.permits("qwen", true, 384) {
		t.Fatal("bad grant bounds")
	}
	for i := 0; i < 3; i++ {
		q := c
		*[]*bool{&q.Model, &q.Cpu, &q.Gpu}[i] = false
		if q.permits("qwen", false, 384) {
			t.Fatal("missing explicit permission")
		}
	}
	s := session{sessionView: sessionView{Workload: "qwen", Mib: 384, Seconds: 120}, environment: "owner-only"}
	p := s.terms("offer")
	if !p.validWorkload() || p.Revision != "qwen3-mlx-q4-v1" {
		t.Fatal("bad expert revision")
	}
	for _, value := range []any{p, s.sessionView} {
		body, _ := json.Marshal(value)
		if bytes.Contains(body, []byte("owner-only")) || bytes.Contains(body, []byte("environment")) {
			t.Fatal("local environment disclosed")
		}
	}
	if strictJSON([]byte(`{"op":"request","environment":"other"}`), &packet{}) == nil {
		t.Fatal("wire accepted environment")
	}
	for _, bad := range []func(*packet){
		func(p *packet) { p.Revision = "other" }, func(p *packet) { p.Gpu = false }, func(p *packet) { p.Cpu = false },
		func(p *packet) { p.Model = false }, func(p *packet) { p.Adaptive = true }, func(p *packet) { p.Mib = 383 },
	} {
		q := p
		bad(&q)
		if q.validWorkload() {
			t.Fatal("invalid wire terms accepted")
		}
	}
	fast := score{delay: time.Millisecond, speed: 5}
	bulk := score{delay: 4 * time.Millisecond, speed: 30}
	if !fast.betterThan(bulk, "qwen") || fast.betterThan(bulk, "blocks") {
		t.Fatal("wrong probe goal")
	}
}

// Only the test binary handles this mode. A temporary venv symlink invokes
// it as a tiny stand-in for the installed Python worker, without MLX.
func expertFixture() int {
	if !slices.Equal(os.Args[1:], []string{"-I", "-B", "-m", "ramo._expert_worker"}) ||
		filepath.Base(os.Args[0]) != "python" || os.Getenv("HF_HUB_OFFLINE") != "1" ||
		os.Getenv("TRANSFORMERS_OFFLINE") != "1" || os.Getenv("PYTHONPATH") != "" {
		return 2
	}
	dir := filepath.Dir(filepath.Dir(os.Args[0]))
	mode, err := os.ReadFile(filepath.Join(dir, "pyvenv.cfg"))
	if err != nil {
		return 2
	}
	if string(mode) == "waiting" {
		if os.WriteFile(filepath.Join(dir, "waiting"), nil, 0600) != nil {
			return 2
		}
		time.Sleep(time.Minute)
		return 2
	}
	if _, err = os.Stdout.Write([]byte{1}); err != nil {
		return 2
	}
	for {
		data, err := readExpert(os.Stdin, 0)
		if err != nil {
			return 0
		}
		result := []byte{1}
		if data[0] == 3 {
			result = append(result, data[2:2+256*int(data[1])]...)
		}
		if string(mode) == "bad-reply" {
			result[0] = 0
		}
		if writeExpert(os.Stdout, result) != nil {
			return 2
		}
	}
}

func expertEnvironment(t *testing.T, mode string) string {
	t.Helper()
	dir := t.TempDir()
	path, err := os.Executable()
	if err != nil || os.Mkdir(filepath.Join(dir, "bin"), 0700) != nil ||
		os.Symlink(path, filepath.Join(dir, "bin", "python")) != nil ||
		os.WriteFile(filepath.Join(dir, "pyvenv.cfg"), []byte(mode), 0600) != nil {
		t.Fatal("cannot create temporary test environment")
	}
	return dir
}

func TestExpertEnvironment(t *testing.T) {
	if !expertSupported {
		t.Skip("requires the Apple silicon provider path")
	}
	dir := expertEnvironment(t, "normal")
	path := filepath.Join(dir, "bin", "python")
	if got, ok := expertInterpreter(dir); !ok || got != path {
		t.Fatal("Python symlink must retain its virtual environment")
	}
	if os.Remove(path) != nil || os.WriteFile(path, nil, 0600) != nil {
		t.Fatal("cannot create non-executable test file")
	}
	if _, ok := expertInterpreter(dir); ok {
		t.Fatal("selected a non-executable interpreter")
	}
	dir = expertEnvironment(t, "normal")
	if os.Remove(filepath.Join(dir, "pyvenv.cfg")) != nil {
		t.Fatal("cannot remove fixture metadata")
	}
	if _, ok := expertInterpreter(dir); ok {
		t.Fatal("missing virtual environment metadata")
	}
}

func expertGrant(t *testing.T, mode string) (*agent, *agent, string) {
	t.Helper()
	a, b := testAgent(t), testAgent(t)
	r := provide(t, b)
	request := expertCommand("request", "")
	a.action(request)
	if a.snapshot().Connecting {
		t.Fatal("desktop initiated an outbound expert request")
	}
	request.Peer = r.run
	a.mu.Lock()
	a.enabled[r.link], a.browse = true, true
	a.candidates[r.run] = &candidate{peerView: peerView{Id: r.run}, routes: map[route]time.Time{r: time.Now().Add(time.Minute)}, last: time.Now()}
	a.mu.Unlock()
	invoke(t, a, query{command: request})
	out := waitFor(t, a, func(s screen) bool { return s.Outgoing != nil && s.Outgoing.State == "verify" }).Outgoing
	if out.Fingerprint != b.me.fingerprint {
		t.Fatal("unexpected provider")
	}
	confirm := expertCommand("confirm", out.Id)
	confirm.Gpu = false
	if a.handle(t.Context(), query{command: confirm}, &reply{}) == nil {
		t.Fatal("missing requester consent")
	}
	confirm.Gpu = true
	invoke(t, a, query{command: confirm})
	if !expertSupported {
		waitFor(t, a, func(s screen) bool { return s.Outgoing == nil })
		if b.snapshot().Incoming != nil {
			t.Fatal("unsupported provider received expert request")
		}
		return a, b, out.Id
	}
	in := waitFor(t, b, func(s screen) bool { return s.Incoming != nil }).Incoming
	if in.Fingerprint != a.me.fingerprint || in.Workload != "qwen" || in.State != "pending" {
		t.Fatal("unexpected approval")
	}
	allow := expertCommand("allow", in.Id)
	b.action(allow)
	if b.snapshot().Incoming.State != "pending" {
		t.Fatal("missing local environment accepted")
	}
	allow.Environment = expertEnvironment(t, mode)
	for _, change := range []func(*command){
		func(c *command) { c.Gpu = false }, func(c *command) { c.Mib = 383 }, func(c *command) { c.Adaptive = true },
		func(c *command) { c.Id = randomID() }, func(c *command) { c.Environment = "relative" },
	} {
		bad := allow
		change(&bad)
		b.action(bad)
		if b.snapshot().Incoming.State != "pending" {
			t.Fatal("invalid approval accepted")
		}
	}
	b.action(allow)
	if mode == "waiting" {
		deadline := time.Now().Add(5 * time.Second)
		for {
			if _, err := os.Stat(filepath.Join(allow.Environment, "waiting")); err == nil {
				break
			}
			if time.Now().After(deadline) {
				t.Fatal("fixture did not start")
			}
			time.Sleep(time.Millisecond)
		}
	} else {
		waitFor(t, a, func(s screen) bool { return s.Outgoing == nil || s.Outgoing.State == "active" })
		if a.snapshot().Outgoing == nil {
			t.Fatal("fixture worker unavailable")
		}
	}
	return a, b, out.Id
}

func TestExpertLoopback(t *testing.T) {
	a, b, id := expertGrant(t, "normal")
	if !expertSupported {
		return
	}
	q := query{command: command{Op: "expert", Id: id}}
	send := func(body []byte) []byte {
		t.Helper()
		q.Data = body
		return invoke(t, a, q).Data
	}
	if !bytes.Equal(send([]byte{1, 1}), []byte{1}) || a.snapshot().Outgoing.Used != 221184 || b.snapshot().Incoming.Used != 221184 {
		t.Fatal("bank reservation not reflected on both peers")
	}
	upload := make([]byte, 221185)
	upload[0] = 2
	send(upload)
	request := make([]byte, 2+2*(2*128+3*2))
	request[0], request[1], request[2] = 3, 2, 32
	if result := send(request); len(result) != 513 || result[0] != 1 || !bytes.Equal(result[1:], request[2:514]) {
		t.Fatal("wrong tensor response")
	}
	send([]byte{4})
	if a.snapshot().Outgoing.Used != 0 || b.snapshot().Incoming.Used != 0 {
		t.Fatal("release not reflected on both peers")
	}
	send([]byte{1, 2})
	if a.snapshot().Outgoing.Used != 339738624 {
		t.Fatal("wrong full reservation")
	}
	b.mu.Lock()
	worker := b.in.compute
	b.mu.Unlock()
	q.Data = []byte{4}
	if err := a.handle(context.Background(), q, &reply{}); !errors.Is(err, errUnavailable) {
		t.Fatal("released incomplete bank")
	}
	select {
	case <-worker.done:
	case <-time.After(5 * time.Second):
		t.Fatal("worker survived failed session")
	}
}

func TestExpertRejectsBadWorkerOutput(t *testing.T) {
	if !expertSupported {
		t.Skip("requires the Apple silicon provider path")
	}
	a, b, id := expertGrant(t, "bad-reply")
	q := query{command: command{Op: "expert", Id: id}, Data: []byte{1, 1}}
	if a.handle(t.Context(), q, &reply{}) == nil {
		t.Fatal("invalid result accepted")
	}
	waitFor(t, b, func(s screen) bool { return s.Incoming == nil })
}

func TestExpertRevoke(t *testing.T) {
	if !expertSupported {
		t.Skip("requires the Apple silicon provider path")
	}
	a, b, id := expertGrant(t, "normal")
	q := query{command: command{Op: "expert", Id: id}, Data: []byte{1, 1}}
	invoke(t, a, q)
	b.mu.Lock()
	worker, incoming := b.in.compute, b.in.Id
	b.mu.Unlock()
	b.action(command{Op: "close", Id: incoming})
	select {
	case <-worker.done:
	case <-time.After(5 * time.Second):
		t.Fatal("worker survived owner revocation")
	}
	waitFor(t, a, func(s screen) bool { return s.Outgoing == nil })
	if a.handle(t.Context(), q, &reply{}) == nil {
		t.Fatal("call on a revoked grant")
	}
}

func TestExpertExpiry(t *testing.T) {
	if !expertSupported {
		t.Skip("requires the Apple silicon provider path")
	}
	dir := expertEnvironment(t, "normal")
	worker, err := spawnExpert(t.Context(), time.Now().Add(time.Second), dir)
	if err != nil {
		t.Fatal("fixture worker unavailable")
	}
	defer worker.cancel()
	select {
	case <-worker.done:
	case <-time.After(5 * time.Second):
		t.Fatal("idle worker survived its deadline")
	}
}

func TestExpertCancelDuringStartup(t *testing.T) {
	if !expertSupported {
		t.Skip("requires the Apple silicon provider path")
	}
	a, b, id := expertGrant(t, "waiting")
	b.mu.Lock()
	pending := b.in
	b.mu.Unlock()
	a.action(command{Op: "close", Id: id})
	deadline := time.Now().Add(5 * time.Second)
	for {
		b.mu.Lock()
		stopped := b.in == nil && pending.environment == ""
		b.mu.Unlock()
		if stopped {
			return
		}
		if time.Now().After(deadline) {
			t.Fatal("startup continued after requester left")
		}
		time.Sleep(time.Millisecond)
	}
}
