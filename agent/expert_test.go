package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestExpertLayouts(t *testing.T) {
	var empty expertBank
	reject := func(b expertBank, bodies ...[]byte) {
		t.Helper()
		for _, body := range bodies {
			if _, _, err := b.plan("qwen", body); err == nil {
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
		bank, n, err := empty.plan("qwen", []byte{1, tc.layout})
		if err != nil || n != 1 || bank.size != tc.size || bank.remaining != tc.size {
			t.Fatal("bad reservation")
		}
		reject(bank, []byte{1, 1}, []byte{4}, fullChunk[:min(chunk, bank.size)], []byte{3, 1})
		// Reuse a single buffer even for the full layout.
		for bank.remaining > 0 {
			data := fullChunk[:1+min(chunk, bank.remaining)]
			left := bank.remaining - len(data) + 1
			bank, n, err = bank.plan("qwen", data)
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
			after, size, err := bank.plan("qwen", request)
			if err != nil || size != 1+2*rows*tc.width || after != bank {
				t.Fatal("incorrect output shape")
			}
		}
		if result, n, err := bank.plan("qwen", []byte{4}); err != nil || n != 1 || result != empty {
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
	s := session{sessionView: sessionView{Workload: "qwen", Mib: 384, Seconds: 120}}
	p := s.terms("offer")
	if !p.validWorkload() || p.Revision != "qwen3-mlx-q4-v1" {
		t.Fatal("bad expert revision")
	}
	for _, value := range []any{p, s.sessionView} {
		body, _ := json.Marshal(value)
		if bytes.Contains(body, []byte("ramo-expert")) || bytes.Contains(body, []byte("environment")) {
			t.Fatal("local worker details disclosed")
		}
	}
	for _, field := range []string{"environment", "expert", "path", "executable", "args"} {
		data := []byte(`{"op":"allow","` + field + `":"other"}`)
		if strictJSON(data, &packet{}) == nil || strictJSON(data, &command{}) == nil || strictJSON(data, &query{}) == nil {
			t.Fatal("peer, desktop or SDK selected the executable")
		}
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

// Only the test binary handles this mode. It is installed in a temporary
// bundle as a stand-in for the native helper, without using MLX.
func expertFixture() int {
	cwd, err := os.Getwd()
	if err != nil || cwd != "/" || len(os.Args) != 1 || len(os.Environ()) != 0 {
		return 2
	}
	dir := filepath.Dir(os.Args[0])
	mode, err := os.ReadFile(filepath.Join(dir, "mode"))
	if err != nil {
		return 2
	}
	if string(mode) == "waiting" {
		lock, err := lockDecisions(filepath.Join(dir, "startup.lock"))
		if err != nil {
			return 2
		}
		defer lock.Close()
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
		} else if data[0] == 6 {
			result = append(result, data[4:]...)
		}
		if string(mode) == "bad-reply" {
			result[0] = 0
		}
		if writeExpert(os.Stdout, result) != nil {
			return 2
		}
	}
}

func expertFixturePath(t *testing.T, mode string) string {
	t.Helper()
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal("cannot resolve test directory")
	}
	contents := filepath.Join(root, "Ramo.app", "Contents")
	agentDir := filepath.Join(contents, "MacOS")
	dir := filepath.Join(contents, "Helpers", "RamoExpert.app", "Contents", "MacOS")
	agentPath := filepath.Join(agentDir, "ramo-agent")
	helperPath := filepath.Join(dir, "ramo-expert")
	path, err := os.Executable()
	if err != nil || os.MkdirAll(agentDir, 0700) != nil || os.MkdirAll(dir, 0700) != nil ||
		os.Link(path, helperPath) != nil || os.Link(path, agentPath) != nil ||
		os.WriteFile(filepath.Join(dir, "mode"), []byte(mode), 0600) != nil {
		t.Fatal("cannot create temporary helper bundle")
	}
	if bundledExpert(agentPath) != helperPath {
		t.Fatal("desktop agent did not select the nested helper app")
	}
	return helperPath
}

func TestExpertBundle(t *testing.T) {
	if !expertSupported {
		t.Skip("requires the Apple silicon provider path")
	}
	path := expertFixturePath(t, "normal")
	dir := filepath.Dir(path)
	testBinary, err := os.Executable()
	if err != nil || !validExpertHelper(path) {
		t.Fatal("missing bundled worker")
	}
	if bundledExpert("Ramo.app/Contents/MacOS/ramo-agent") != "" ||
		bundledExpert(filepath.Join(t.TempDir(), "ramo-agent")) != "" ||
		bundledExpert(filepath.Join(dir, "other")) != "" || validExpertHelper(testBinary) {
		t.Fatal("accepted a non-bundled path")
	}
	link := filepath.Join(filepath.Dir(dir), "alias")
	if os.Symlink(dir, link) != nil || validExpertHelper(filepath.Join(link, "ramo-expert")) {
		t.Fatal("accepted a symlinked helper directory")
	}
	if os.Remove(path) != nil || validExpertHelper(path) || os.Symlink(testBinary, path) != nil || validExpertHelper(path) {
		t.Fatal("accepted an absent or symlinked helper")
	}
	a := &agent{expert: path}
	if _, err := a.spawnExpert(t.Context(), time.Now().Add(time.Second)); !errors.Is(err, errWorkload) {
		t.Fatal("launch did not recheck an invalid helper")
	}
	if os.Remove(path) != nil || os.WriteFile(path, nil, 0600) != nil {
		t.Fatal("cannot create non-executable test file")
	}
	if validExpertHelper(path) {
		t.Fatal("selected a non-executable helper")
	}
}

func expertGrant(t *testing.T, mode string) (*agent, *agent, string) {
	t.Helper()
	return mlxGrant(t, mode, "qwen", 384)
}

func mlxGrant(t *testing.T, mode, work string, mib int) (*agent, *agent, string) {
	t.Helper()
	cmd := func(op, id string) command {
		c := expertCommand(op, id)
		c.Workload, c.Mib = work, mib
		return c
	}
	a, b := testAgent(t), testAgent(t)
	if expertSupported && mode != "missing" {
		b.expert = expertFixturePath(t, mode)
	}
	r := provide(t, b)
	request := cmd("request", "")
	a.action(request)
	if a.snapshot().Connecting {
		t.Fatal("desktop initiated an outbound expert request")
	}
	request.Peer = r.run
	a.mu.Lock()
	a.enabled[r.link], a.browse = true, true
	a.candidates[r.run] = &candidate{peerView: peerView{Id: r.run, Compatible: true, ProtocolVersion: protocolVersion}, routes: map[route]time.Time{r: time.Now().Add(time.Minute)}, last: time.Now()}
	a.mu.Unlock()
	invoke(t, a, query{command: request})
	out := waitFor(t, a, func(s screen) bool { return s.Outgoing != nil && s.Outgoing.State == "verify" }).Outgoing
	if out.Fingerprint != b.me.fingerprint {
		t.Fatal("unexpected provider")
	}
	confirm := cmd("confirm", out.Id)
	confirm.Gpu = false
	if a.handle(t.Context(), query{command: confirm}, &reply{}) == nil {
		t.Fatal("missing requester consent")
	}
	confirm.Gpu = true
	invoke(t, a, query{command: confirm})
	if !expertSupported || mode == "missing" {
		waitFor(t, a, func(s screen) bool { return s.Outgoing == nil })
		if b.snapshot().Incoming != nil {
			t.Fatal("unsupported provider received expert request")
		}
		return a, b, out.Id
	}
	in := waitFor(t, b, func(s screen) bool { return s.Incoming != nil }).Incoming
	if in.Fingerprint != a.me.fingerprint || in.Workload != work || in.State != "pending" {
		t.Fatal("unexpected approval")
	}
	allow := cmd("allow", in.Id)
	// Removal during review must prevent approval.
	if os.Rename(b.expert, b.expert+".away") != nil {
		t.Fatal("cannot simulate a missing helper")
	}
	b.action(allow)
	if b.snapshot().Incoming.State != "pending" {
		t.Fatal("missing bundled worker accepted")
	}
	if os.Rename(b.expert+".away", b.expert) != nil {
		t.Fatal("cannot restore fixture")
	}
	for _, change := range []func(*command){
		func(c *command) { c.Gpu = false }, func(c *command) { c.Mib = mib - 1 }, func(c *command) { c.Adaptive = true },
		func(c *command) {
			if c.Workload == "stage" {
				c.Workload = "qwen"
			} else {
				c.Workload = "stage"
			}
		},
		func(c *command) { c.Id = randomID() },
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
			if _, err := os.Stat(filepath.Join(filepath.Dir(b.expert), "waiting")); err == nil {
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

func TestExpertMissingHelperKeepsStorage(t *testing.T) {
	client, provider, _ := expertGrant(t, "missing")
	connectWork(t, client, provider, provide(t, provider), "blocks", 1, 1, false)
	if in := provider.snapshot().Incoming; in == nil || in.Workload != "blocks" || in.State != "active" {
		t.Fatal("unavailable expert helper affected storage grants")
	}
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
	a := &agent{expert: expertFixturePath(t, "normal")}
	worker, err := a.spawnExpert(t.Context(), time.Now().Add(time.Second))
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
	lockPath := filepath.Join(filepath.Dir(b.expert), "startup.lock")
	if lock, err := lockDecisions(lockPath); err == nil {
		lock.Close()
		t.Fatal("fixture did not hold the startup lock")
	}
	a.action(command{Op: "close", Id: id})
	deadline := time.Now().Add(5 * time.Second)
	for {
		if b.snapshot().Incoming == nil {
			if lock, err := lockDecisions(lockPath); err == nil {
				lock.Close()
				return
			}
		}
		if time.Now().After(deadline) {
			t.Fatal("startup continued after requester left")
		}
		time.Sleep(time.Millisecond)
	}
}
