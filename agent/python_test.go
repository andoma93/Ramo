package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/netip"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"
)

type pythonProvider struct {
	Run  string
	Port uint16
}

// Only the re-executed test binary knows this switch. The SDK still launches
// an ordinary --sdk child and talks to it through its real private pipes.
func runPythonFixture(config string) int {
	var providers []pythonProvider
	if strictJSON([]byte(config), &providers) != nil || len(providers) != 2 {
		return 2
	}
	loop := netip.MustParseAddr("127.0.0.1")
	a := newAgent(loadRecord(generate()), "")
	defer a.action(command{Op: "reset"})
	a.links = map[string]*network{"test": {
		iface: net.Interface{Name: "test"}, prefixes: []netip.Prefix{netip.PrefixFrom(loop, 8)},
	}}
	peers := make(map[string]*candidate)
	for i, provider := range providers {
		if provider.Port == 0 || !validID(provider.Run, 32) {
			return 2
		}
		r := route{scope: context.Background(), link: "test", source: loop, target: netip.AddrPortFrom(loop, provider.Port), run: provider.Run}
		peers[provider.Run] = &candidate{
			peerView: peerView{Id: provider.Run, Name: []string{"B", "C"}[i], Compatible: true},
			last:     time.Now(), routes: map[route]time.Time{r: time.Now().Add(time.Minute)},
		}
	}

	// The production SDK loop periodically replaces the interface inventory.
	// Keep this synthetic link stable and invoke the same Go command handler,
	// substituting only the two loopback discovery results for multicast.
	input := bufio.NewScanner(os.Stdin)
	input.Buffer(make([]byte, 4096), 384<<10)
	output := json.NewEncoder(os.Stdout)
	var seq uint64
	for input.Scan() {
		var q query
		if strictJSON(input.Bytes(), &q) != nil || q.Seq <= seq {
			return 2
		}
		seq = q.Seq
		if q.Op == "configure" {
			if !q.Browse || q.Offer || len(q.Links) != 1 || q.Links[0] != "test" {
				return 2
			}
			q.Browse = false
		}
		r := reply{Seq: q.Seq}
		if err := a.handle(context.Background(), q, &r); err != nil {
			r = reply{Seq: q.Seq, Error: err.Error()}
		} else if q.Op == "configure" {
			a.mu.Lock()
			a.browse, a.candidates = true, peers
			a.mu.Unlock()
		}
		r.Screen = a.snapshot()
		if output.Encode(r) != nil {
			return 1
		}
	}
	if input.Err() != nil {
		return 1
	}
	return 0
}

func pythonInterpreter(t *testing.T) string {
	t.Helper()
	for _, name := range []string{"python3.13", "python3", "python"} {
		if path, err := exec.LookPath(name); err == nil {
			if exec.Command(path, "-I", "-c", "import sys; sys.exit(sys.version_info < (3, 10))").Run() == nil {
				return path
			}
		}
	}
	t.Skip("Python 3.10 or later is required for the Python SDK test.")
	return ""
}

func TestPythonSDKLoopback(t *testing.T) {
	python := pythonInterpreter(t)
	b, c := testAgent(t), testAgent(t)
	var endpoints []pythonProvider
	for _, provider := range []*agent{b, c} {
		r := provide(t, provider)
		endpoints = append(endpoints, pythonProvider{r.run, r.target.Port()})
	}
	config, err := json.Marshal(endpoints)
	if err != nil {
		t.Fatal(err)
	}
	binary, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(t.Context(), 60*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, python, "-I", "-B", "-u", "testdata/python_sdk.py",
		binary, b.me.fingerprint, c.me.fingerprint)
	cmd.Env = append(os.Environ(), "RAMO_SDK_FIXTURE="+string(config))
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err = cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if cmd.ProcessState == nil {
			cancel()
			_ = cmd.Wait()
		}
		if t.Failed() && stderr.Len() > 0 {
			t.Log(stderr.String())
		}
	}()

	scanner := bufio.NewScanner(stdout)
	if !scanner.Scan() || !strings.HasPrefix(scanner.Text(), "identity ") {
		t.Fatal("missing ephemeral client identity")
	}
	pin := strings.TrimPrefix(scanner.Text(), "identity ")
	if !validID(pin, 64) {
		t.Fatal("invalid ephemeral client identity")
	}
	for i, provider := range []*agent{b, c} {
		incoming := waitFor(t, provider, func(v screen) bool { return v.Incoming != nil }).Incoming
		if incoming.State != "pending" || incoming.Fingerprint != pin || incoming.Workload != "blocks" ||
			incoming.Mib != 256 || incoming.Seconds != 120 || incoming.Adaptive || incoming.Used != 0 {
			t.Fatal("unexpected SDK request")
		}
		provider.action(workload("allow", "blocks", incoming.Id, []int{256, 128}[i], false))
	}

	if !scanner.Scan() || scanner.Text() != "revoke C" {
		t.Fatal("Python did not complete both multi-chunk round trips")
	}
	for _, provider := range []*agent{b, c} {
		incoming := provider.snapshot().Incoming
		if incoming == nil || incoming.State != "active" || incoming.Used <= 2*chunk {
			t.Fatal("expected a live multi-chunk allocation on each provider")
		}
	}
	c.action(command{Op: "close", Id: c.snapshot().Incoming.Id})
	if !scanner.Scan() || scanner.Text() != "survived B" {
		t.Fatal("Python did not verify independent revocation")
	}
	if scanner.Scan() || scanner.Err() != nil {
		t.Fatal("unexpected Python test output")
	}
	if err = cmd.Wait(); err != nil {
		t.Fatal(err)
	}
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
	waitFor(t, c, func(v screen) bool { return v.Incoming == nil })
}
