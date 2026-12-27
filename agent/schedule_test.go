package main

import (
	"bytes"
	"context"
	"encoding/json"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
	"github.com/andoma93/Ramo/agent/inference"
)

func TestPrivateProfile(t *testing.T) {
	h := hardware.Profile{CPU: "private processor", GPU: "private display", Threads: 8, TotalMiB: 16555, AvailableMiB: 6789, OS: "darwin", Arch: "arm64"}
	public := sharedProfile(h)
	wire, err := json.Marshal(public)
	if err != nil || !public.valid() || public.TotalMiB != 16384 || bytes.Contains(wire, []byte("private")) || bytes.Contains(wire, []byte("available")) {
		t.Fatal("invalid shared fields")
	}
	public.TotalMiB = 16555
	if public.valid() {
		t.Fatal("unrounded capacity accepted")
	}
	public = sharedProfile(h)
	public.Arch = "device name"
	if public.valid() {
		t.Fatal("unexpected hardware label accepted")
	}
}

func TestProfileOnlyAfterGrant(t *testing.T) {
	a, b := testAgent(t), testAgent(t)
	r := provide(t, b)
	in := review(t, a, b, r, 1)
	v := a.snapshot()
	if v.Outgoing.Hardware != nil || len(v.Outgoing.Metrics) > 0 {
		t.Fatal("premature profile or probes")
	}
	a.mu.Lock()
	session := a.out[0]
	a.mu.Unlock()
	// An unapproved review cannot reveal the provider inventory.
	a.fetchProfile(session)
	if b.snapshot().Incoming.Hardware != nil || a.snapshot().Outgoing.Hardware != nil {
		t.Fatal("profile before consent")
	}
	b.action(command{Op: "allow", Id: in.Id, Mib: 1, Seconds: 600})
	v = waitFor(t, a, func(s screen) bool { return s.Outgoing != nil && s.Outgoing.Hardware != nil })
	if *v.Outgoing.Hardware != sharedProfile(b.snapshot().Hardware) || len(v.Outgoing.Metrics) > 0 {
		t.Fatal("wrong post-grant data")
	}
	verify(t, a, v.Outgoing.Id)
	metrics := a.snapshot().Outgoing.Metrics
	if len(metrics) != 1 || !metrics[0].Selected || metrics[0].Samples != 21 || metrics[0].Speed <= 0 || metrics[0].P95MS < metrics[0].RTTMS {
		t.Fatal("missing route telemetry")
	}
	a.action(command{Op: "close", Id: v.Outgoing.Id})
	if a.snapshot().Outgoing != nil {
		t.Fatal("retained profile after close")
	}
}

func TestScheduledBlocks(t *testing.T) {
	a, b, c := testAgent(t), testAgent(t), testAgent(t)
	first := connectWork(t, a, b, provide(t, b), "blocks", 1, 1, false)
	second := connectWork(t, a, c, provide(t, c), "blocks", 3, 2, false)
	q := query{command: command{Op: "place", Workload: "blocks", Goal: "capacity"}, Size: MiB, Providers: []string{first, second}}
	for _, bad := range [][]string{{first, first}, {first, "absent"}, nil} {
		invalid := q
		invalid.Providers = bad
		if a.handle(t.Context(), invalid, &reply{}) == nil {
			t.Fatal("invalid provider accepted")
		}
	}
	for _, s := range a.snapshot().Outgoings {
		if len(s.Metrics) > 0 {
			t.Fatal("invalid request triggered probes")
		}
	}
	q.Size = 3 * MiB
	if a.handle(t.Context(), q, &reply{}) == nil {
		t.Fatal("combined separate quotas")
	}
	q.Size = 2 * MiB
	r := invoke(t, a, q)
	if r.Provider == nil || *r.Provider != 1 || r.Block != 1 {
		t.Fatal("wrong storage choice")
	}
	q.Size = MiB
	r = invoke(t, a, q)
	if r.Provider == nil || *r.Provider != 0 || r.Block != 1 {
		t.Fatal("used quota ignored")
	}
	if a.handle(t.Context(), q, &reply{}) == nil {
		t.Fatal("no free capacity")
	}
	q.Op, q.Workload, q.Cpu, q.Model, q.Jobs = "schedule", "moe", true, true, [][]int{{1}}
	if a.handle(t.Context(), q, &reply{}) == nil {
		t.Fatal("memory permission escalated")
	}
}

func TestSchedulePredictions(t *testing.T) {
	a, b, c := testAgent(t), testAgent(t), testAgent(t)
	first := connectWork(t, a, b, provide(t, b), "moe", 16, 16, false)
	second := connectWork(t, a, c, provide(t, c), "moe", 32, 32, true)
	jobs := [][]int{{1, 2, 3}, {1}, {7, 12, 16, 2, 11}, {12, 32, 31, 43}, {22, 45, 57}, {0, 0}, {63, 1, 7, 1}}
	var expected [][]int
	machine := &inference.Machine{}
	for _, ids := range jobs {
		predictions, err := inference.Predict(machine.Eval, ids)
		if err != nil {
			t.Fatal(err)
		}
		expected = append(expected, predictions)
	}
	q := query{command: command{Op: "schedule", Goal: "capacity", Workload: "moe", Model: true, Cpu: true}, Jobs: jobs, Providers: []string{first, second}}
	for _, mutate := range []func(*query){
		func(q *query) { q.Gpu = true }, func(q *query) { q.Cpu = false }, func(q *query) { q.Model = false }, func(q *query) { q.Goal = "unexpected" },
		func(q *query) { q.Providers = nil }, func(q *query) { q.Jobs = nil }, func(q *query) { q.Jobs = [][]int{{64}} }, func(q *query) { q.Jobs = make([][]int, 65) },
	} {
		invalid := q
		mutate(&invalid)
		if a.handle(t.Context(), invalid, &reply{}) == nil {
			t.Fatal("invalid batch accepted")
		}
	}
	for _, goal := range []string{"capacity", "speed", "throughput"} {
		q.Goal = goal
		q.Local = goal != "capacity"
		report := invoke(t, a, q).Schedule
		if len(report.Jobs) != len(jobs) || string(report.Goal) != goal || report.RunNS <= 0 || report.SetupNS <= 0 || len(report.Workers) < 2 {
			t.Fatal("invalid report")
		}
		for j, job := range report.Jobs {
			if !slices.Equal(job.Tokens, expected[j]) || job.ElapsedNS < 0 {
				t.Fatal("results reordered or predictions changed")
			}
			if goal == "capacity" && report.Workers[job.Worker].Provider != 1 {
				t.Fatal("larger grant was ignored")
			}
		}
		t.Logf("%s, setup %.3f ms, run %.3f ms, workers %+v", goal, float64(report.SetupNS)/1e6, float64(report.RunNS)/1e6, report.Workers)
	}
	c.action(command{Op: "close", Id: c.snapshot().Incoming.Id})
	waitFor(t, a, func(v screen) bool { return len(v.Outgoings) == 1 })
	if a.handle(t.Context(), q, &reply{}) == nil {
		t.Fatal("revocation ignored")
	}
	q.Local = false
	q.Providers = []string{first}
	result := invoke(t, a, q).Schedule
	if len(result.Workers) != 1 || result.Workers[0].Jobs != len(jobs) || result.Workers[0].Provider != 0 {
		t.Fatal("unselected CPU used")
	}
	cmd := workload("schedule", "moe", first, 16, false)
	cmd.Goal = "throughput"
	cmd.Cpu = false
	a.action(cmd)
	if a.snapshot().Outgoing.State != "active" {
		t.Fatal("desktop omitted CPU consent")
	}
	cmd.Cpu = true
	a.action(cmd)
	v := waitFor(t, a, func(v screen) bool { return v.Outgoing == nil || v.Outgoing.State == "active" })
	if v.Outgoing == nil || !strings.Contains(v.Outgoing.Result, "on provider") || v.Outgoing.Progress != 100 {
		t.Fatal("desktop schedule failed")
	}
}

func TestLocalSchedule(t *testing.T) {
	if hardware.AvailableMiB() < 256+inference.MinMiB {
		t.Skip("insufficient measured headroom")
	}
	a := newAgent(loadRecord(generate()), "")
	q := query{command: command{Op: "schedule", Workload: "moe", Model: true, Cpu: true, Goal: "speed"}, Local: true, Jobs: [][]int{{1, 2, 3}}}
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	r := reply{}
	if err := a.handle(ctx, q, &r); err != nil || r.Schedule.Workers[0].Provider != -1 || !slices.Equal(r.Schedule.Jobs[0].Tokens, []int{26, 30, 15}) {
		t.Fatal("local prediction failed", err)
	}
	if a.snapshot().Offer || len(a.snapshot().Outgoings) > 0 {
		t.Fatal("local run started networking")
	}
}

func TestWorkerTiming(t *testing.T) {
	var measure cpuTiming
	t0 := time.Now()
	measure.observe(100, t0)
	measure.observe(200, t0.Add(time.Second))
	if measure.recent(t0.Add(2*time.Second)) != 125 || measure.recent(t0.Add(31*time.Second)) != 0 {
		t.Fatal("incorrect rolling time or expiry")
	}
	measure.observe(400, t0.Add(32*time.Second))
	if measure.recent(t0.Add(33*time.Second)) != 400 {
		t.Fatal("expired measurement retained")
	}
}
