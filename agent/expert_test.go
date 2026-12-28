package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"net"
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
		for opcode, extra := range map[byte]int{3: 0, 7: 8} {
			reject(bank, []byte{opcode})
			for _, rows := range []int{0, 1, 32, 33} {
				request := make([]byte, 2+rows*(2*tc.width+3*tc.k))
				request[0], request[1] = opcode, byte(rows)
				if rows < 1 || rows > 32 {
					reject(bank, request)
					continue
				}
				incomplete := bank
				incomplete.remaining = 1
				reject(incomplete, request)
				reject(empty, request)
				reject(bank, request[:len(request)-1], append(request, 0))
				stage := expertBank{size: stageLayerBytes, layers: 1}
				if _, _, err := stage.plan("stage", request); err == nil {
					t.Fatal("stage accepted a bank evaluation")
				}
				after, size, err := bank.plan("qwen", request)
				if err != nil || size != 1+extra+2*rows*tc.width || after != bank {
					t.Fatal("incorrect output shape")
				}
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
			if string(mode) == "busy" {
				if os.WriteFile(filepath.Join(dir, "computing"), nil, 0600) != nil {
					return 2
				}
				time.Sleep(time.Minute)
				return 2
			}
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
	request[0] = 7
	start := time.Now()
	timed := send(request)
	elapsed := time.Since(start)
	if len(timed) != 529 || timed[0] != 1 || !bytes.Equal(timed[17:], request[2:514]) {
		t.Fatal("profiled evaluation changed the tensor response")
	}
	provider, socket := binary.BigEndian.Uint64(timed[1:]), binary.BigEndian.Uint64(timed[9:])
	if provider == 0 || provider > socket || socket > uint64(elapsed) {
		t.Fatal("helper and socket durations are outside their enclosing intervals")
	}
	request[0] = 3
	if result := send(request); !bytes.Equal(result, append([]byte{1}, request[2:514]...)) {
		t.Fatal("one profiled call changed the following ordinary reply")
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

// A legacy provider closes on opcode 7. A normal reply in its place or an
// unexpected timing header on an ordinary reply must also end the session.
func TestExpertTimingRejectsMismatchedPeer(t *testing.T) {
	for _, tc := range []struct {
		name     string
		op       byte
		size     int
		duration uint64
	}{
		{"legacy-close", 7, 0, 0},
		{"missing-header", 7, 257, 0},
		{"unexpected-header", 3, 265, 1},
		{"extra-header", 7, 273, 1},
		{"zero-duration", 7, 265, 0},
		{"longer-than-round-trip", 7, 265, uint64(expertStep)},
		{"oversized-duration", 7, 265, uint64(expertStep) + 1},
		{"overflow", 7, 265, ^uint64(0)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := newAgent(loadRecord(generate()), "")
			s := a.newSession("peer", "test", expertMinMiB, 120)
			s.Workload, s.State = "qwen", "active"
			s.bank = expertBank{size: 221184, width: 128, top: 2}
			a.out = []*session{s}
			local, peer := net.Pipe()
			s.data = local
			defer local.Close()
			defer peer.Close()
			defer s.cancel()
			context.AfterFunc(s.ctx, func() { local.Close() })
			q := query{command: command{Op: "expert", Id: s.Id}, Data: make([]byte, 264)}
			q.Data[0], q.Data[1] = tc.op, 1
			done := make(chan bool, 1)
			go func() {
				got, err := readExpert(peer, 0)
				done <- err == nil && bytes.Equal(got, q.Data)
				if tc.size > 0 {
					answer := make([]byte, tc.size)
					answer[0] = 1
					binary.BigEndian.PutUint64(answer[1:], tc.duration)
					writeExpert(peer, answer)
				}
				peer.Close()
			}()
			var r reply
			if err := a.handle(t.Context(), q, &r); !errors.Is(err, errUnavailable) ||
				r.Data != nil || s.ctx.Err() == nil || len(a.out) != 0 {
				t.Fatal("accepted a mismatched reply or retained the session")
			}
			select {
			case ok := <-done:
				if !ok {
					t.Fatal("did not send the requested opcode unchanged")
				}
			case <-time.After(time.Second):
				t.Fatal("peer did not receive the request")
			}
		})
	}
}

func trustedExpertSession(t *testing.T, helper string) (*agent, *agent, *identity, string) {
	t.Helper()
	user, owner := policyOwner(t), policyOwner(t)
	peers := owner.peers()
	peers[user.fingerprint] = false
	owner.access[user.fingerprint] = trustedRule()
	if !owner.save(peers) {
		t.Fatal("cannot create isolated pairing")
	}
	bridge := sdkBridge{links: map[string]string{}, pins: map[string]bool{owner.fingerprint: false}}
	a, b := bridge.outbound(user, "", randomID()), newAgent(owner, "")
	b.expert = helper
	t.Cleanup(func() {
		a.action(command{Op: "reset"})
		b.action(command{Op: "reset"})
	})
	r := provide(t, b)
	request := expertCommand("request", randomID())
	request.Unlimited, request.Reconnect = true, true
	a.mu.Lock()
	a.startReviewLocked([]route{r}, request)
	a.mu.Unlock()
	out := waitFor(t, a, func(v screen) bool { return !v.Connecting }).Outgoing
	if out == nil || !out.Reconnect || !out.Known || out.Fingerprint != owner.fingerprint {
		t.Fatal("missing verified SDK pairing")
	}
	invoke(t, a, query{command: expertCommand("confirm", out.Id)})
	out = waitFor(t, a, func(v screen) bool { return v.Outgoing == nil || v.Outgoing.State == "active" }).Outgoing
	in := b.snapshot().Incoming
	if out == nil || !out.Trusted || !out.Unlimited || in == nil || !in.Automatic {
		t.Fatal("missing trusted bank lease")
	}
	return a, b, owner, out.Id
}

func TestExpertTimedRevokeInFlight(t *testing.T) {
	if !expertSupported {
		t.Skip("requires the Apple silicon provider path")
	}
	a, b, owner, id := trustedExpertSession(t, expertFixturePath(t, "busy"))
	q := query{command: command{Op: "expert", Id: id}, Data: []byte{1, 1}}
	invoke(t, a, q)
	q.Data = make([]byte, 221185)
	q.Data[0] = 2
	invoke(t, a, q)
	b.mu.Lock()
	worker := b.in.compute
	b.mu.Unlock()
	q.Data = make([]byte, 264)
	q.Data[0], q.Data[1] = 7, 1
	done := make(chan bool, 1)
	go func() {
		var r reply
		err := a.handle(t.Context(), q, &r)
		done <- errors.Is(err, errUnavailable) && r.Data == nil
	}()
	limit := time.Now().Add(5 * time.Second)
	for {
		if _, err := os.Stat(filepath.Join(filepath.Dir(b.expert), "computing")); err == nil {
			break
		}
		if time.Now().After(limit) {
			t.Fatal("helper did not receive the bank operation")
		}
		time.Sleep(time.Millisecond)
	}
	b.action(command{Op: "revokeAccess", Fingerprint: a.me.fingerprint})
	select {
	case stopped := <-done:
		if !stopped {
			t.Fatal("caller accepted output after revocation")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("caller remained blocked after revocation")
	}
	select {
	case <-worker.done:
	case <-time.After(5 * time.Second):
		t.Fatal("helper kept the bank after revocation")
	}
	v := newAgent(owner, "").snapshot()
	if a.snapshot().Outgoing != nil || b.snapshot().Incoming != nil || len(v.Known) != 1 ||
		v.Known[0].Access != nil || a.handle(t.Context(), q, &reply{}) == nil {
		t.Fatal("revoked session or trust survived")
	}
}

// Use only an explicitly selected local helper with fresh loopback identities.
// One ordinary evaluation warms Metal before measuring single-row requests.
func TestExpertNativeTimingLoopback(t *testing.T) {
	helper := os.Getenv("RAMO_TEST_EXPERT")
	if helper == "" || !expertSupported {
		t.Skip("Set RAMO_TEST_EXPERT to the trusted native expert helper on Apple silicon.")
	}
	if !validExpertHelper(helper) {
		t.Fatal("expected an absolute, local, non-symlink RAMO_TEST_EXPERT")
	}
	a, b, _, id := trustedExpertSession(t, helper)
	send := func(body []byte) []byte {
		t.Helper()
		return invoke(t, a, query{command: command{Op: "expert", Id: id}, Data: body}).Data
	}

	// Layout 1 has three affine projections with eight 128 x 128 experts.
	// With zero weights and scales the bias is the dequantized coefficient.
	// On all ones, gate = 32, up = 1 and BF16 SwiGLU = 32. The two selected
	// down projections yield 2 and 1, so the exact weighted response is 1.25.
	const width = 128
	upload := []byte{2}
	for projection, bias := range []uint16{0x3e80, 0x3c00, 0x3980} { // 1/4, 1/128, 1/4096
		upload = append(upload, make([]byte, 8*width*width/2+8*width*width/32)...)
		for expert := range 8 {
			if projection == 2 && expert == 7 {
				bias = 0x3a00 // 1/2048
			}
			for range width * (width / 64) {
				upload = binary.LittleEndian.AppendUint16(upload, bias)
			}
		}
	}
	if !bytes.Equal(send([]byte{1, 1}), []byte{1}) || !bytes.Equal(send(upload), []byte{1}) {
		t.Fatal("tiny bank upload failed")
	}
	body := append([]byte{3, 1}, bytes.Repeat([]byte{0x80, 0x3f}, width)...)
	body = append(body, 7, 0, 0x80, 0x3e, 0x40, 0x3f) // IDs 7, 0 with probabilities 1/4, 3/4.
	want := bytes.Repeat([]byte{0xa0, 0x3f}, width)
	ordinary := func() {
		t.Helper()
		body[0] = 3
		if !bytes.Equal(send(body), append([]byte{1}, want...)) {
			t.Fatal("ordinary evaluation changed the expected BF16 result")
		}
	}
	ordinary()
	body[0] = 7
	for i := range 32 {
		start := time.Now()
		reply := send(body)
		elapsed := time.Since(start)
		if len(reply) != 17+len(want) || reply[0] != 1 || !bytes.Equal(reply[17:], want) {
			t.Fatal("timed evaluation changed the expected BF16 result")
		}
		provider, socket := binary.BigEndian.Uint64(reply[1:]), binary.BigEndian.Uint64(reply[9:])
		if provider == 0 || provider > socket || socket > uint64(elapsed) {
			t.Fatal("invalid nested timing intervals")
		}
		t.Logf("call=%d socket_ns=%d provider_ipc_ns=%d residual_ns=%d", i+1, socket, provider, socket-provider)
	}
	ordinary()
	if !bytes.Equal(send([]byte{4}), []byte{1}) || a.snapshot().Outgoing.Used != 0 || b.snapshot().Incoming.Used != 0 {
		t.Fatal("native bank did not release its reservation")
	}
	invoke(t, a, query{command: command{Op: "close", Id: id}})
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
}
