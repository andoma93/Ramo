package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"net/netip"
	"os"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
	"github.com/andoma93/Ramo/agent/modelstore"
)

// The temporary provider and this client exchange only public information
// over an authenticated channel. Inference goes over direct Ramo TLS.
func TestWarmLANClient(t *testing.T) {
	if runtime.GOOS != "darwin" || os.Getenv("RAMO_TEST_LAN") != "client" {
		t.Skip("opt in to a temporary LAN benchmark")
	}
	root, helper := os.Getenv("RAMO_TEST_CLUSTER_ROOT"), os.Getenv("RAMO_TEST_EXPERT")
	if root == "" || !validExpertHelper(helper) {
		t.Fatal("missing cluster files or helper")
	}
	owner := policyOwner(t)
	fmt.Println("CLIENT", owner.fingerprint)
	var pin, source, target, run string
	if _, e := fmt.Fscan(os.Stdin, &pin, &source, &target, &run); e != nil || !validID(pin, 64) || !validID(run, 32) {
		t.Fatal("invalid provider identity")
	}
	src, e1 := netip.ParseAddr(source)
	dst, e2 := netip.ParseAddrPort(target)
	if e1 != nil || e2 != nil || !src.Is4() || !src.IsPrivate() || !dst.Addr().Is4() || !dst.Addr().IsPrivate() || dst.Port() == 0 || dst.Addr() == src {
		t.Fatal("expected a direct private IPv4 link")
	}
	db := owner.peers()
	db[pin] = false
	owner.access[pin] = trustedRule()
	if !owner.save(db) {
		t.Fatal("failed to set isolated trust")
	}
	m := largeModels[vulkanModelCode]
	a := newAgent(owner, "")
	a.caller, a.expert = "desktop", helper
	a.catalog = newClusterCache(owner, a.changed)
	a.catalog.store = offlineCatalogStore{modelstore.New(root)}
	a.action(catalogToggle(owner, m.id, true))
	ctx, cancel := context.WithTimeout(t.Context(), 19*time.Minute)
	defer cancel()
	if _, err := a.catalog.verifyInstalled(ctx, m.id, true); err != nil {
		t.Fatal("checkpoint unavailable")
	}
	a.cluster = loadClusters(owner)
	group := randomID()
	a.cluster.ActiveID = group
	a.cluster.Groups = []clusterGroup{{ID: group, Name: "test", Members: []string{pin}}}
	r := route{ctx, "test", 0, src, dst, run}
	a.browse, a.enabled[r.link] = true, true
	a.links[r.link] = &network{listening: src.String()}
	a.candidates[run] = &candidate{peerView: peerView{Id: run, Compatible: true, AppVersion: appVersion}, routes: map[route]time.Time{r: time.Now().Add(20 * time.Minute)}, last: time.Now()}
	if !replacePrivate(a.me.path+".opencode", []byte("opencode-local-v1 "+a.me.fingerprint)) {
		t.Fatal("test approval failed")
	}
	a.openCodeEnabled = true
	bridge := &openCodeBridge{owner: a}
	a.openCode = bridge
	defer func() {
		cancel()
		a.mu.Lock()
		a.openCode = nil
		a.openCodeEnabled = false
		a.mu.Unlock()
		a.action(command{Op: "reset"})
	}()
	a.mu.Lock()
	a.refreshClusterLocked()
	a.mu.Unlock()
	go refreshAgentRoutes(ctx, a)
	waitFor(t, a, func(v screen) bool {
		a.mu.Lock()
		defer a.mu.Unlock()
		n := a.cluster.online[pin]
		return n.agents && n.OS == "Linux" && n.Ready&(1<<m.code) != 0 && n.MiB >= largeBudgetMiB
	})
	fmt.Println("Connected to verified Vulkan provider")
	if os.Getenv("RAMO_TEST_LAN_OPENCODE") == "1" {
		runOpenCodeLAN(t, ctx, bridge, group)
		if os.Getenv("RAMO_TEST_LAN_REFILL") == "1" {
			checkLANRefill(t, ctx, bridge, group, pin)
		}
		return
	}
	answers := map[string]string{}
	remoteTotal := 0
	trials := os.Getenv("RAMO_TEST_BATCHES")
	if trials == "" {
		trials = "1l,2l,2c,3c,7cm,7lm,7cm,7lm,3l,2l,2c,7c,7l"
	}
	for _, trial := range strings.Split(trials, ",") {
		if len(trial) < 2 || len(trial) > 3 || trial[0] < '1' || trial[0] > '8' || !strings.ContainsRune("lc", rune(trial[1])) {
			t.Fatal("invalid trial")
		}
		n := int(trial[0] - '0')
		cluster := trial[1] == 'c'
		a.mu.Lock()
		a.cluster.ActiveID = ""
		if cluster {
			a.cluster.ActiveID = group
		}
		pair := a.metalPairForLocked(m, false)
		online := a.cluster.online[pin]
		a.mu.Unlock()
		jobs := make([]agentTask, n)
		for i := range jobs {
			prompt := "Hello"
			if len(trial) == 3 {
				if trial[2] != 'm' {
					t.Fatal("unknown prompt set")
				}
				if i > 0 {
					left := i%4 + 1
					right := left
					if i > 4 {
						right--
					}
					prompt = fmt.Sprintf("What is %d + %d? Reply with a single digit.", left, right)
				}
			}
			jobs[i] = agentTask{ID: fmt.Sprintf("job%d", i), Model: m.id, Prompt: prompt, MaxTokens: 4}
		}
		raw, _ := json.Marshal(map[string]any{"tasks": jobs})
		req := localChat(string(raw))
		req.URL.Path = "/v1/agents"
		w := httptest.NewRecorder()
		fmt.Printf("START %s pair=%t available=%d lag_ms=%.2f\n", trial, pair, hardware.AvailableMiB(), float64(online.latency)/1e6)
		started := time.Now()
		openCodeHandler{openCodeAddr, bridge}.ServeHTTP(w, req.WithContext(ctx))
		elapsed := time.Since(started)
		var doc struct{ Results []agentResult }
		if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &doc) != nil || len(doc.Results) != n {
			t.Fatalf("batch failed with HTTP %d after %s", w.Code, elapsed)
		}
		remote := 0
		for i, r := range doc.Results {
			job := jobs[i]
			if r.ID != job.ID || r.Text == "" || r.Attempts != 1 || r.CompletionTokens < 1 || r.CompletionTokens > 4 {
				t.Fatalf("invalid result for task %d: attempts=%d", i, r.Attempts)
			}
			if job.Prompt == "Hello" && (r.PromptTokens != 8 || r.CompletionTokens != 4) {
				t.Fatal("wrong public token counts")
			}
			if prev, ok := answers[job.Prompt]; ok && prev != r.Text {
				t.Fatalf("answer mismatch for task %d", i)
			}
			answers[job.Prompt] = r.Text
			if r.Worker == "Vulkan" && cluster {
				remote++
			} else if r.Worker != "This Mac" {
				t.Fatal("unexpected placement")
			}
			doc.Results[i].Text = ""
		}
		remoteTotal += remote
		data, _ := json.Marshal(doc.Results)
		fmt.Printf("RESULT %s %.6f %d %s\n", trial, elapsed.Seconds(), remote, data)
	}
	if remoteTotal == 0 {
		t.Fatal("no physical offload observed")
	}
}

// An optional protocol check after the timed OpenCode trials. Exercise the
// physical provider directly so a local placement cannot mask a broken refill.
func checkLANRefill(t *testing.T, ctx context.Context, bridge *openCodeBridge, group, pin string) {
	t.Helper()
	a := bridge.owner
	a.mu.Lock()
	a.cluster.ActiveID = group
	a.mu.Unlock()
	b, err := bridge.beginAgents(ctx, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer b.close()
	tasks, err := b.prepare([]agentTask{
		{Model: mixedDeepSeek, Prompt: "Hello", MaxTokens: 24},
		{Model: mixedDeepSeek, Prompt: "Hi", MaxTokens: 1},
		{Model: mixedDeepSeek, Prompt: "Hi", MaxTokens: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	// A paused route can still have an old Q4 capability in the directory.
	// Wait for the same live capacity and trust checks as a scheduled task.
	deadline := time.After(35 * time.Second)
	tick := time.NewTicker(50 * time.Millisecond)
	defer tick.Stop()
admission:
	for {
		for _, w := range b.workers(tasks[0]) {
			if w.ID == pin && w.Continuous && w.Slots == 2 {
				break admission
			}
		}
		select {
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		case <-deadline:
			a.mu.Lock()
			r := a.cluster.online[pin]
			live := a.validRouteLocked(r)
			a.mu.Unlock()
			t.Fatalf("no eligible refill provider: route=%t q4=%t capacity=%d MiB", live, r.q4, r.MiB)
		case <-tick.C:
		}
	}
	long := make(chan peerAnswer, 1)
	go func() { long <- b.continuousTask(b.ctx, pin, tasks[0]) }()
	// Read the grant directly. The UI snapshot prunes discovery entries
	// after 33 seconds, and this fixed LAN route has no multicast beacons.
	deadline = time.After(35 * time.Second)
	var original *continuousGrant
	for original == nil {
		select {
		case answer := <-long:
			t.Fatalf("long request exited before refill: %v", answer.err)
		case <-deadline:
			t.Fatal("long request did not start")
		case <-tick.C:
		}
		a.mu.Lock()
		original = a.team.streams[pin]
		a.mu.Unlock()
	}
	var token uint32
	for i := 1; i <= 2; i++ {
		answer := b.continuousTask(b.ctx, pin, tasks[i])
		if answer.err != nil || len(answer.data) != agentReplySize || answer.data[1] != 1 || answer.reads[0].Bytes == 0 {
			t.Fatal("short task failed during refill")
		}
		got := binary.LittleEndian.Uint32(answer.data[18:])
		if i == 2 && token != got {
			t.Fatal("refilling a slot changed its prediction")
		}
		token = got
	}
	answer := <-long
	if answer.err != nil || len(answer.data) != agentReplySize || answer.data[1] < 2 {
		t.Fatal("long request did not complete")
	}
	a.mu.Lock()
	count := original.accepted
	a.mu.Unlock()
	if count != 3 {
		t.Fatal("requests did not share one grant")
	}
	fmt.Printf("REFILL requests=%d long_tokens=%d repeated_token_equal=true\n", count, answer.data[1])
}
