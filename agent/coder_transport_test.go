package main

import (
	"context"
	"crypto/tls"
	"encoding/binary"
	"encoding/json"
	"net"
	"strings"
	"testing"
	"time"
)

func TestCoderCapabilityIsIndependent(t *testing.T) {
	reply := packet{Op: "nodeStatusReply", Run: randomID(), Id: agentCapability, Revision: q4Capability,
		Workload: longQ4Capability, Caller: coderCapability}
	raw, _ := json.Marshal(reply)
	var legacy packet
	if strictJSON(raw, &legacy) != nil || len(raw) > 1024 {
		t.Fatal("status incompatible with earlier agents")
	}
	r := clusterRoute{clusterAdvert: clusterAdvert{OS: "Linux"}}
	r.readAgentCapabilities(legacy)
	if !r.coder || !r.longQ4 || !r.q4 {
		t.Fatal("independent model advertisements conflicted")
	}
	reply.Caller = ""
	r.readAgentCapabilities(reply)
	if r.coder || !r.longQ4 {
		t.Fatal("old capabilities implied coder support")
	}
}

func TestCoderRejectsMalformedFrames(t *testing.T) {
	job := coderSubmission{randomID(), []openCodeTurn{{"system", coderInstruction}, {"user", "question"}}, 12}
	raw, _ := json.Marshal(job)
	for _, change := range []string{
		"", strings.Repeat("x", coderInputFrame+1), string(raw) + "{}",
		strings.Replace(string(raw), "question", "\xff", 1),
		`{"limit":1,` + string(raw[1:]), `{"tools":[],` + string(raw[1:]),
	} {
		client, server := net.Pipe()
		go func() {
			defer client.Close()
			client.Write(append(binary.BigEndian.AppendUint32(nil, uint32(len(change))), change...))
		}()
		var request coderSubmission
		if err := readCoderFrame(server, &request, coderInputFrame, time.Second); err == nil {
			t.Fatal("accepted malformed frame")
		}
		server.Close()
	}
}

func TestCoderOneShot(t *testing.T) {
	turns := []openCodeTurn{{"system", coderInstruction}, {"user", "question"}}
	want := coderAnswer{Text: "response", PromptTokens: 25, CompletionTokens: 3, Finish: "stop"}
	for _, test := range []string{"ok", "revoked-before", "revoked-after", "failed", "too-long", "invalid-reply"} {
		t.Run(test, func(t *testing.T) {
			client, server := net.Pipe()
			defer client.Close()
			run := randomID()
			executed := make(chan bool, 1)
			go func() {
				defer close(executed)
				defer server.Close()
				if p, err := receive(server); err != nil || p != coderHello(run) {
					t.Error("unexpected preflight")
					return
				}
				serveCoderJob(t.Context(), server, run, func() bool { return true },
					func(ctx context.Context, prompt []openCodeTurn, limit int) (coderAnswer, error) {
						executed <- true
						if ctx.Err() != nil || len(prompt) != 2 || prompt[1] != turns[1] || limit != 16 {
							t.Error("job changed during transport")
						}
						if test == "too-long" {
							return coderAnswer{}, errCoderInput
						}
						if test == "failed" {
							return coderAnswer{}, errUnavailable
						}
						if test == "invalid-reply" {
							bad := want
							bad.CompletionTokens = 17
							return bad, nil
						}
						return want, nil
					})
			}()
			checks := 0
			answer, sent, err := requestCoderJob(client, run, turns, 16, func(submitting bool) bool {
				checks++
				return !(test == "revoked-before" && checks == 2 || test == "revoked-after" && !submitting)
			})
			client.Close()
			ran := <-executed
			if test == "too-long" && err != errCoderInput {
				t.Fatal("remote input error lost")
			}
			if sent != ran || sent != (test != "revoked-before") || (err == nil) != (test == "ok") {
				t.Fatalf("sent=%v executed=%v err=%v", sent, ran, err)
			}
			if err == nil && answer != want || err != nil && answer.Text != "" {
				t.Fatal("incorrect result or unauthorized disclosure")
			}
		})
	}
}

func TestCoderDisconnectCancelsGeneration(t *testing.T) {
	client, server := net.Pipe()
	defer client.Close()
	run := randomID()
	started, stopped := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(stopped)
		defer server.Close()
		serveCoderJob(t.Context(), server, run, func() bool { return true },
			func(ctx context.Context, _ []openCodeTurn, _ int) (coderAnswer, error) {
				close(started)
				<-ctx.Done()
				return coderAnswer{}, ctx.Err()
			})
	}()
	ready, err := receive(client)
	job := coderSubmission{ready.Id, []openCodeTurn{{"system", coderInstruction}, {"user", "question"}}, 16}
	if err != nil || writeCoderFrame(client, job, coderInputFrame) != nil {
		t.Fatal("preflight failed")
	}
	select {
	case <-started:
	case <-time.After(time.Second):
		t.Fatal("job did not start")
	}
	client.Close()
	select {
	case <-stopped:
	case <-time.After(time.Second):
		t.Fatal("lost caller did not stop generation")
	}
}

func TestCoderMutualTrustWithoutModel(t *testing.T) {
	a, b := riskDesktop(t, policyOwner(t)), riskDesktop(t, policyOwner(t))
	clusterTrust(t, a, b.me.fingerprint)
	clusterTrust(t, b, a.me.fingerprint)
	r := provide(t, b)
	b.links[r.link] = &network{ctx: r.scope}
	if !b.coderProviderLocked(r.scope, r.link, a.me.fingerprint) ||
		b.coderProviderLocked(context.Background(), r.link, a.me.fingerprint) ||
		b.coderProviderLocked(r.scope, r.link, policyOwner(t).fingerprint) {
		t.Fatal("invalid provider scope")
	}
	status := b.nodeResponseLocked(packet{Op: "nodeStatus", Run: r.run}, a.me.fingerprint)
	if status == nil || status.Caller == coderCapability {
		t.Fatal("advertised a disabled model")
	}
	c, _, err := a.connect(t.Context(), r, b.me.fingerprint)
	if err != nil {
		t.Fatal(err)
	}
	defer c.NetConn().Close()
	_, sent, err := requestCoderJob(c, r.run, []openCodeTurn{{"system", coderInstruction}, {"user", "question"}}, 12, func(bool) bool { return true })
	if err == nil || sent {
		t.Fatal("disclosed a prompt based on trust alone")
	}
}

// Exercise the real pinned requester against a disposable peer. No engine,
// persisted desktop settings or LAN discovery are required.
func TestCoderRequesterPinnedCluster(t *testing.T) {
	if !expertSupported {
		t.Skip("requires OpenCode support")
	}
	a, owner := settingsDesktop(policyOwner(t)), policyOwner(t)
	a.cluster, a.expert = loadClusters(a.me), expertFixturePath(t, "normal")
	pin, run := owner.fingerprint, randomID()
	clusterTrust(t, a, pin)
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	addr := listener.Addr().(*net.TCPAddr).AddrPort()
	r := route{scope: t.Context(), link: "fixture", run: run, source: addr.Addr(), target: addr}
	a.links[r.link] = &network{ctx: r.scope}
	a.browse, a.enabled[r.link] = true, true
	a.coder = newCoderNode(nil, a.me.path+".test-access", false)
	if !replacePrivate(a.coder.access, []byte("client-v1\n")) {
		t.Fatal("cannot create temporary model approval")
	}
	a.openCode = &openCodeBridge{owner: a}
	on := true
	a.setOpenCodeLocked(command{OpenCodeEnabled: &on, Fingerprint: a.me.fingerprint})
	a.candidates[run] = &candidate{peerView: peerView{Id: run, Compatible: true}, routes: map[route]time.Time{r: time.Now().Add(time.Minute)}}
	target := clusterRoute{pin: pin, peer: run, observed: time.Now(), coder: true}
	a.cluster.online[pin] = target
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	request := func(expect bool) {
		t.Helper()
		reply, sent, err := a.remoteCoder(ctx, target, []openCodeTurn{{"system", coderInstruction}, {"user", "question"}}, 20)
		if sent != expect || (err == nil) != expect || (reply.Text == "answer") != expect {
			t.Fatalf("want sent=%v, got %v, err=%v", expect, sent, err)
		}
	}
	request(false) // No selected group.
	a.cluster.ActiveID = randomID()
	a.cluster.Groups = []clusterGroup{{ID: a.cluster.ActiveID}}
	request(false) // Different group.
	a.cluster.Groups[0].Members = []string{pin}
	a.links[r.link].ctx = context.Background()
	request(false) // A new selection cannot inherit an old route.
	a.links[r.link].ctx = r.scope
	done := make(chan struct{})
	go func() {
		defer close(done)
		raw, err := listener.Accept()
		if err != nil {
			return
		}
		defer raw.Close()
		c := tls.Server(raw, owner.config(true, a.me.fingerprint))
		if c.HandshakeContext(ctx) != nil {
			return
		}
		if hello, err := receive(c); err != nil || hello != coderHello(run) {
			return
		}
		serveCoderJob(ctx, c, run, func() bool { return true },
			func(context.Context, []openCodeTurn, int) (coderAnswer, error) {
				return coderAnswer{Text: "answer", PromptTokens: 25, CompletionTokens: 3, Finish: "stop"}, nil
			})
	}()
	request(true)
	<-done
}
