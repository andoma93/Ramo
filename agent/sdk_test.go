package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// Re-execution must exercise the actual isolated inference process.
func TestMain(m *testing.M) {
	if filepath.Base(os.Args[0]) == "ramo-vulkan" {
		os.Exit(vulkanFixture())
	}
	if filepath.Base(os.Args[0]) == "ramo-expert" {
		os.Exit(expertFixture())
	}
	if len(os.Args) == 2 && os.Args[1] == "--sdk" && os.Getenv("RAMO_SDK_FIXTURE") != "" {
		os.Exit(runPythonFixture(os.Getenv("RAMO_SDK_FIXTURE")))
	}
	if len(os.Args) > 1 && os.Args[1] == "--inference-worker" {
		os.Exit(childMain(os.Args[2:]))
	}
	os.Exit(m.Run())
}

func workload(op, kind, id string, mib int, adaptive bool) command {
	return command{Op: op, Id: id, Workload: kind, Model: kind == "moe", Cpu: kind == "moe", Adaptive: adaptive, Mib: mib, Seconds: 120}
}
func connectWork(t *testing.T, a, b *agent, r route, kind string, ask, grant int, adaptive bool) string {
	t.Helper()
	req := workload("request", kind, "", ask, adaptive)
	a.mu.Lock()
	a.startReviewLocked([]route{r}, req)
	a.mu.Unlock()
	var id string
	waitFor(t, a, func(v screen) bool {
		for _, s := range v.Outgoings {
			if s.Fingerprint == b.me.fingerprint && s.State == "verify" {
				id = s.Id
				return true
			}
		}
		return false
	})
	a.action(workload("confirm", kind, id, ask, adaptive))
	in := waitFor(t, b, func(v screen) bool { return v.Incoming != nil }).Incoming
	if in.State != "pending" || in.Fingerprint != a.me.fingerprint || in.Workload != kind || in.Adaptive != adaptive {
		t.Fatal("wrong review")
	}
	if kind == "moe" {
		for _, attr := range []string{"cpu", "model", "adaptive", "gpu", "quota"} {
			bad := workload("allow", kind, in.Id, grant, adaptive)
			switch attr {
			case "cpu":
				bad.Cpu = false
			case "model":
				bad.Model = false
			case "adaptive":
				bad.Adaptive = !adaptive
			case "gpu":
				bad.Gpu = true
			case "quota":
				bad.Mib = 15
			}
			b.action(bad)
			if b.snapshot().Incoming.State != "pending" {
				t.Fatal("invalid permission accepted", attr)
			}
		}
	}
	b.action(workload("allow", kind, in.Id, grant, adaptive))
	observer := func(state string) func(screen) bool {
		return func(v screen) bool {
			return slices.ContainsFunc(v.Outgoings, func(s sessionView) bool { return s.Id == id && s.State == state && s.Mib == grant })
		}
	}
	if grant < ask {
		waitFor(t, a, observer("offer"))
		a.action(workload("accept", kind, id, grant, adaptive))
	}
	waitFor(t, a, observer("active"))
	return id
}

func invoke(t *testing.T, a *agent, q query) reply {
	t.Helper()
	var r reply
	if e := a.handle(context.Background(), q, &r); e != nil {
		t.Fatal(q.Op, e)
	}
	return r
}
func TestSDKMultipleProviders(t *testing.T) {
	a, b, c := testAgent(t), testAgent(t), testAgent(t)
	first := connectWork(t, a, b, provide(t, b), "blocks", 256, 256, false)
	second := connectWork(t, a, c, provide(t, c), "blocks", 256, 128, false)
	v := a.snapshot()
	if len(v.Outgoings) != 2 || v.Outgoings[0].Mib+v.Outgoings[1].Mib != 384 {
		t.Fatal("incorrect combined limit")
	}
	data := bytes.Repeat([]byte{27}, chunk)
	for _, id := range []string{first, second} {
		alloc := invoke(t, a, query{command: command{Op: "allocate", Id: id}, Size: chunk})
		if alloc.Block != 1 {
			t.Fatal("unexpected block namespace")
		}
		invoke(t, a, query{command: command{Op: "write", Id: id}, Block: 1, Size: chunk, Data: data})
	}
	get := query{command: command{Op: "read", Id: first}, Block: 1, Size: chunk}
	other := testAgent(t)
	if other.handle(context.Background(), get, &reply{}) == nil {
		t.Fatal("separate caller could read a lease")
	}
	if a.handle(context.Background(), query{command: command{Op: "predict", Id: first}, Tokens: []int{1}}, &reply{}) == nil {
		t.Fatal("memory lease allowed inference")
	}
	c.action(command{Op: "close", Id: c.snapshot().Incoming.Id})
	waitFor(t, a, func(v screen) bool { return len(v.Outgoings) == 1 && v.Ended[second] != "" })
	get.Id = second
	if a.handle(context.Background(), get, &reply{}) == nil {
		t.Fatal("lost provider stayed readable")
	}
	get.Id = first
	if !bytes.Equal(invoke(t, a, get).Data, data) {
		t.Fatal("surviving provider lost data")
	}
	invoke(t, a, query{command: command{Op: "release", Id: first}, Block: 1})
	if b.snapshot().Incoming.Used != 0 {
		t.Fatal("release failed")
	}
	a.action(command{Op: "reset"})
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
}

func TestApprovedCompute(t *testing.T) {
	a, b := testAgent(t), testAgent(t)
	id := connectWork(t, a, b, provide(t, b), "moe", 32, 16, true)
	if a.handle(context.Background(), query{command: command{Op: "allocate", Id: id}, Size: 1024}, &reply{}) == nil {
		t.Fatal("CPU lease exposed memory")
	}
	tokens := []int{1, 2, 3, 7, 8}
	q := query{command: workload("local", "moe", "", 16, false), Tokens: tokens}
	local := invoke(t, a, q)
	q.Op = "predict"
	q.Id = id
	if !slices.Equal(local.Tokens, invoke(t, a, q).Tokens) {
		t.Fatal("local and remote predictions differ")
	}
	q.Tokens = []int{-1}
	if a.handle(context.Background(), q, &reply{}) == nil {
		t.Fatal("invalid tokens accepted")
	}
	run := query{command: command{Op: "benchmark", Id: id, Repetitions: 2}}
	if os.Getenv("RAMO_BENCHMARK") == "1" {
		run.Repetitions = 10
	}
	report := invoke(t, a, run).Report
	if !report.Verified || len(report.Results) != 7 || len(report.Predictions) != 24 {
		t.Fatal("incomplete verification")
	}
	t.Log(report.Summary())
	if os.Getenv("RAMO_BENCHMARK") == "1" {
		encoded, e := json.Marshal(report)
		if e != nil {
			t.Fatal(e)
		}
		fmt.Printf("MEASUREMENT %s\n", encoded)
	}
	a.action(command{Op: "test", Id: id, Repetitions: 1})
	done := waitFor(t, a, func(v screen) bool { return v.Outgoing == nil || v.Outgoing.State == "active" })
	if done.Outgoing == nil || done.Outgoing.Result == "" {
		t.Fatal("desktop benchmark failed")
	}
}
func TestComputeCancellation(t *testing.T) {
	a, b := testAgent(t), testAgent(t)
	id := connectWork(t, a, b, provide(t, b), "moe", 16, 16, false)
	b.mu.Lock()
	proc := b.in.compute
	b.mu.Unlock()
	a.action(command{Op: "test", Id: id, Repetitions: 20})
	waitFor(t, b, func(v screen) bool { return v.Incoming != nil && v.Incoming.Reason != "" })
	b.action(command{Op: "close", Id: b.snapshot().Incoming.Id})
	waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })
	select {
	case <-proc.done:
	case <-time.After(5 * time.Second):
		t.Fatal("inference worker survived revocation")
	}
}
func TestInputBoundaries(t *testing.T) {
	p := packet{Workload: "moe", Revision: "other", Mib: 16}
	if p.validWorkload() {
		t.Fatal("accepted different model")
	}
	h := frame(allocate, 1, 0, 500)
	var request any
	if readModel(bytes.NewReader(h[:]), &request) == nil {
		t.Fatal("memory header accepted by inference")
	}
	if strictJSON([]byte(`{"op":"predict","tokens":[null]}`), &query{}) == nil {
		t.Fatal("null token accepted")
	}
	if strictJSON([]byte(`{"op":"predict","path":"model"}`), &query{}) == nil {
		t.Fatal("unexpected fields accepted")
	}
}
func TestPrivateIPC(t *testing.T) {
	a := testAgent(t)
	input, commands := io.Pipe()
	messages, output := io.Pipe()
	defer messages.Close()
	go a.runSDK(input, output)
	send := json.NewEncoder(commands)
	recv := json.NewDecoder(messages)
	for i, c := range []command{{Op: "snapshot"}, {Op: "configure", Offer: true, Limit: 100}, workload("local", "moe", "", 16, false)} {
		q := query{Seq: uint64(i + 1), command: c, Tokens: []int{2, 3}}
		if err := send.Encode(q); err != nil {
			t.Fatal(err)
		}
		var r reply
		if e := recv.Decode(&r); e != nil {
			t.Fatal(e)
		}
		if r.Seq != q.Seq || r.Screen.Persistent || r.Screen.Offer || (i == 1) != (r.Error != "") || i == 2 && len(r.Tokens) != 2 {
			t.Fatal("bad SDK response", r.Error)
		}
	}
	commands.Close()
}

// Keep storage timings separate. This grant never initiates model execution.
// Read the equivalent of two FP32 experts per prefix without a cache.
func TestReadBaseline(t *testing.T) {
	if os.Getenv("RAMO_BENCHMARK") != "1" {
		t.Skip("set RAMO_BENCHMARK=1 to measure the read baseline")
	}
	const expertSize = 2 * 32 * 64 * 4
	a, b := testAgent(t), testAgent(t)
	id := connectWork(t, a, b, provide(t, b), "blocks", 16, 16, false)
	q := query{command: command{Op: "allocate", Id: id}, Size: 8 * expertSize}
	q.Block = invoke(t, a, q).Block
	q.Op = "write"
	q.Data = make([]byte, q.Size)
	for i := range q.Data {
		q.Data[i] = byte(i/expertSize + i)
	}
	invoke(t, a, q)
	data := q.Data
	q.Op, q.Size, q.Data = "read", expertSize, nil
	var samples []int64
	for i := 0; i <= 10; i++ {
		started := time.Now()
		for j := 0; j < 48; j++ {
			q.Offset = j % 8 * expertSize
			if !bytes.Equal(invoke(t, a, q).Data, data[q.Offset:q.Offset+expertSize]) {
				t.Fatal("remote storage read differs")
			}
		}
		if i > 0 {
			samples = append(samples, time.Since(started).Nanoseconds())
		}
	}
	q.Op = "release"
	invoke(t, a, q)
	encoded, err := json.Marshal(samples)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Printf("READ_BASELINE %s\n", encoded)
}

// Exercise the entire confirmed quota, independently from the small-block
// tests. Verify both jobs after revoking one provider and after losing one
// coordinator. Each provider enforces the end of its own grant.
func TestFullSurvivingGrant(t *testing.T) {
	if os.Getenv("RAMO_BENCHMARK") != "1" {
		t.Skip("set RAMO_BENCHMARK=1 for the full three-peer exercise")
	}
	a, b, c := testAgent(t), testAgent(t), testAgent(t)
	first := connectWork(t, a, b, provide(t, b), "blocks", 256, 256, false)
	second := connectWork(t, a, c, provide(t, c), "blocks", 256, 128, false)
	other, independent := testAgent(t), testAgent(t)
	separate := connectWork(t, other, independent, provide(t, independent), "blocks", 1, 1, false)
	load := func(owner *agent, id string, size int) query {
		t.Helper()
		q := query{command: command{Op: "allocate", Id: id}, Size: size}
		q.Block = invoke(t, owner, q).Block
		q.Op, q.Size, q.Data = "write", chunk, make([]byte, chunk)
		for q.Offset = 0; q.Offset < size; q.Offset += chunk {
			for j := range q.Data {
				q.Data[j] = byte(j + q.Offset/chunk + (q.Offset/chunk>>8)*(j%7))
			}
			invoke(t, owner, q)
		}
		q.Op, q.Offset, q.Data = "read", 0, nil
		return q
	}
	check := func(owner *agent, q query, size int) {
		t.Helper()
		for ; q.Offset < size; q.Offset += chunk {
			data := invoke(t, owner, q).Data
			if len(data) != chunk {
				t.Fatal("short read")
			}
			for j, b := range data {
				if b != byte(j+q.Offset/chunk+(q.Offset/chunk>>8)*(j%7)) {
					t.Fatal("corrupt bytes")
				}
			}
		}
	}
	surviving := load(a, first, 256*MiB)
	departing := load(a, second, 128*MiB)
	unrelated := load(other, separate, MiB)
	if b.snapshot().Incoming.Used != 256*MiB || c.snapshot().Incoming.Used != 128*MiB {
		t.Fatal("wrong live allocations")
	}
	c.action(command{Op: "close", Id: c.snapshot().Incoming.Id})
	waitFor(t, a, func(v screen) bool { return len(v.Outgoings) == 1 && v.Ended[second] != "" })
	if a.handle(context.Background(), departing, &reply{}) == nil {
		t.Fatal("revocation failed")
	}
	check(a, surviving, 256*MiB)
	t.Log("384 MiB written across two grants. All 256 MiB on the surviving grant verified.")
	b.mu.Lock()
	worker := b.in.worker
	b.mu.Unlock()
	a.action(command{Op: "reset"})
	select {
	case <-worker.exited:
	case <-time.After(15 * time.Second):
		t.Fatal("worker survived coordinator shutdown")
	}
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
	check(other, unrelated, MiB)
	t.Log("A separate job stayed readable after coordinator shutdown.")
}
