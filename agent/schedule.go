package main

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
	"github.com/andoma93/Ramo/agent/inference"
	"github.com/andoma93/Ramo/agent/scheduler"
)

type scheduledWorker struct {
	Provider  int    `json:"provider"` // Index in the caller's explicit list. -1 is local.
	BudgetMiB int    `json:"budgetMiB"`
	UnitNS    int64  `json:"unitNs"`
	Jobs      int    `json:"jobs"`
	Route     string `json:"route"`
}

type scheduledJob struct {
	Worker    int   `json:"worker"`
	Tokens    []int `json:"tokens"`
	ElapsedNS int64 `json:"elapsedNs"`
}

type scheduleReport struct {
	Goal    scheduler.Goal    `json:"goal"`
	SetupNS int64             `json:"setupNs"`
	RunNS   int64             `json:"runNs"`
	Workers []scheduledWorker `json:"workers"`
	Jobs    []scheduledJob    `json:"jobs"`
}

// Validate every named lease before opening a single connection. The SDK
// serializes commands. A desktop demo targets only its own testing card.
func (a *agent) plan(ctx context.Context, q query, r *reply) error {
	goal := scheduler.Goal(q.Goal)
	if !goal.Valid() || len(q.Providers) > 8 || q.Id != "" || q.Adaptive || q.Gpu {
		return errWorkload
	}
	if q.Op == "place" {
		if q.Workload != "blocks" || q.Model || q.Cpu || q.Local || len(q.Providers) == 0 || len(q.Jobs) != 0 || q.Size < 1 || q.Size > maxGrantMiB*MiB {
			return errWorkload
		}
	} else {
		if !q.permits("moe", false, inference.MinMiB) || (!q.Local && len(q.Providers) == 0) || len(q.Jobs) < 1 || len(q.Jobs) > 64 {
			return errWorkload
		}
		for _, ids := range q.Jobs {
			if !validTokens(ids) {
				return errWorkload
			}
		}
	}
	a.mu.Lock()
	var peers []*session
	for _, id := range q.Providers {
		s := a.outgoingLocked(id)
		if !a.live(s) || s.State != "active" || s.Workload != q.Workload || slices.Contains(peers, s) {
			a.mu.Unlock()
			return errUnavailable
		}
		peers = append(peers, s)
	}
	a.mu.Unlock()
	if q.Op == "place" {
		return a.placeBlock(ctx, peers, goal, q.Size, r)
	}
	report, err := a.schedule(ctx, peers, goal, q.Local, q.Jobs)
	if err == nil {
		r.Schedule = report
	}
	return err
}

// Failed or unavailable routes are excluded before placement. Once a block
// is allocated, its data always belongs to that single grant.
func (a *agent) placeBlock(ctx context.Context, peers []*session, goal scheduler.Goal, size int, r *reply) error {
	stores := make([]scheduler.Store, len(peers))
	var wg sync.WaitGroup
	for i, s := range peers {
		wg.Go(func() {
			a.mu.Lock()
			fits := a.live(s) && size <= s.Mib*MiB-s.Used
			a.mu.Unlock()
			if !fits || ctx.Err() != nil {
				return
			}
			if a.ensureData(s) != nil {
				a.end(s, "Storage route unavailable.")
				return
			}
			a.mu.Lock()
			defer a.mu.Unlock()
			for _, m := range s.Metrics {
				if m.Selected {
					stores[i] = scheduler.Store{Limit: s.Mib * MiB, Used: s.Used, MiBPerSec: m.Speed, RTTMS: m.RTTMS, P95MS: m.P95MS}
				}
			}
		})
	}
	wg.Wait()
	a.mu.Lock()
	for i, s := range peers {
		if a.live(s) {
			stores[i].Remaining = time.Until(s.deadline)
		}
	}
	index, err := scheduler.Place(goal, stores, size, chunk)
	a.mu.Unlock()
	if err != nil {
		return err
	}
	if ctx.Err() != nil {
		return errUnavailable
	}
	selected := peers[index]
	if err = a.memoryOp(selected, query{command: command{Op: "allocate", Id: selected.Id}, Size: size}, r); err != nil {
		return err
	}
	r.Provider = &index
	return nil
}

// Keep only a cost estimate on this grant. Never cache job inputs or
// outputs. Each new grant pays for calibration even on the same machine.
type cpuTiming struct {
	unitNS  int64
	updated time.Time
}

func (c cpuTiming) recent(now time.Time) int64 {
	if age := now.Sub(c.updated); age < 0 || age >= 30*time.Second {
		return 0
	}
	return c.unitNS
}

func (c *cpuTiming) observe(unitNS int64, now time.Time) {
	if unitNS <= 0 {
		return
	}
	if previous := c.recent(now); previous > 0 {
		unitNS = (previous*3 + unitNS) / 4
	}
	*c = cpuTiming{unitNS: unitNS, updated: now}
}

type candidateCPU struct {
	scheduledWorker
	peer     *session
	call     inference.Call
	deadline time.Time
}

// Estimate a unit cost over the same serial path used by actual work,
// including IPC and TLS. No caller-supplied tokens enter calibration.
func calibrate(call inference.Call) (int64, error) {
	var samples [3]int64
	for i := -1; i < len(samples); i++ {
		start := time.Now()
		got, err := inference.Predict(call, []int{1, 2, 3})
		elapsed := time.Since(start)
		if err != nil || !slices.Equal(got, []int{26, 30, 15}) {
			return 0, errWorkload
		}
		if i >= 0 {
			samples[i] = max(1, elapsed.Nanoseconds()/4)
		}
	}
	slices.Sort(samples[:])
	return samples[1], nil
}

func (a *agent) schedule(ctx context.Context, peers []*session, goal scheduler.Goal, local bool, jobs [][]int) (*scheduleReport, error) {
	started := time.Now()
	var candidates []*candidateCPU
	if local {
		// This fixed operation has a 16 MiB runtime target. Never interpret
		// physical RAM as a local or remote allocation grant.
		if available := hardware.AvailableMiB(); available >= 256+inference.MinMiB {
			deadline := time.Now().Add(60 * time.Second)
			proc, err := spawnEngine(ctx, deadline, false)
			if err == nil {
				defer proc.cancel()
				candidates = append(candidates, &candidateCPU{scheduledWorker: scheduledWorker{Provider: -1, Route: "local", BudgetMiB: inference.MinMiB}, call: proc.call, deadline: deadline})
			}
		}
	}
	for i, s := range peers {
		candidates = append(candidates, &candidateCPU{scheduledWorker: scheduledWorker{Provider: i, BudgetMiB: s.Mib}, peer: s, deadline: s.deadline})
	}
	var wg sync.WaitGroup
	for _, w := range candidates {
		wg.Go(func() {
			if ctx.Err() != nil {
				return
			}
			if s := w.peer; s != nil {
				if a.ensureData(s) != nil {
					a.end(s, "CPU route unavailable.")
					return
				}
				w.call = a.remoteCall(s)
				a.mu.Lock()
				w.Route = s.Route
				w.UnitNS = s.timing.recent(time.Now())
				a.mu.Unlock()
				if w.UnitNS > 0 {
					return
				}
			}
			var err error
			w.UnitNS, err = calibrate(w.call)
			if err != nil && w.peer != nil {
				a.end(w.peer, "CPU calibration failed.")
			} else if w.peer != nil {
				a.mu.Lock()
				if a.live(w.peer) {
					w.peer.timing.observe(w.UnitNS, time.Now())
				}
				a.mu.Unlock()
			}
		})
	}
	wg.Wait()
	report := &scheduleReport{Goal: goal, Jobs: make([]scheduledJob, len(jobs))}
	var workers []*candidateCPU
	var costs []scheduler.Worker
	a.mu.Lock()
	for _, w := range candidates {
		if w.UnitNS <= 0 || (w.peer != nil && !a.live(w.peer)) {
			continue
		}
		workers = append(workers, w)
		report.Workers = append(report.Workers, w.scheduledWorker)
		costs = append(costs, scheduler.Worker{Local: w.peer == nil, BudgetMiB: w.BudgetMiB, Unit: time.Duration(w.UnitNS), Remaining: time.Until(w.deadline)})
	}
	a.mu.Unlock()
	if ctx.Err() != nil {
		return nil, errUnavailable
	}
	lengths := make([]int, len(jobs))
	for j, ids := range jobs {
		lengths[j] = len(ids)
	}
	placements, err := scheduler.Assign(goal, costs, lengths, inference.MinMiB)
	if err != nil {
		return nil, err
	}
	queues := make([][]int, len(workers))
	for j, i := range placements {
		queues[i] = append(queues[i], j)
		report.Workers[i].Jobs++
	}
	for _, queue := range queues {
		slices.SortStableFunc(queue, func(i, j int) int { return lengths[j] - lengths[i] })
	}
	start := time.Now()
	report.SetupNS = start.Sub(started).Nanoseconds()
	failures := make([]error, len(workers))
	// Exactly one serial queue per worker and no speculative replay. A
	// worker failure aborts this result and never redirects any input.
	for i, w := range workers {
		if len(queues[i]) == 0 {
			continue
		}
		wg.Go(func() {
			for _, j := range queues[i] {
				if ctx.Err() != nil || time.Until(w.deadline) <= 0 || w.peer != nil && w.peer.ctx.Err() != nil {
					failures[i] = errUnavailable
					return
				}
				begin := time.Now()
				tokens, err := inference.Predict(w.call, jobs[j])
				if err != nil {
					failures[i] = errors.New("scheduled prediction interrupted")
					if w.peer != nil {
						a.end(w.peer, "Scheduled prediction interrupted.")
					}
					return
				}
				report.Jobs[j] = scheduledJob{Worker: i, Tokens: tokens, ElapsedNS: time.Since(begin).Nanoseconds()}
			}
		})
	}
	wg.Wait()
	report.RunNS = time.Since(start).Nanoseconds()
	for _, e := range failures {
		if e != nil {
			return nil, e
		}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	for i, w := range workers {
		if report.Workers[i].Jobs > 0 && w.peer != nil {
			if !a.live(w.peer) {
				return nil, errUnavailable
			}
			var elapsed, operations int64
			for _, j := range queues[i] {
				elapsed += report.Jobs[j].ElapsedNS
				operations += int64(lengths[j] + 1)
			}
			w.peer.timing.observe(elapsed/operations, time.Now())
		}
	}
	if ctx.Err() != nil {
		return nil, errUnavailable
	}
	return report, nil
}

func (a *agent) demoSchedule(s *session, goal scheduler.Goal) {
	jobs := make([][]int, 8)
	for i := range jobs {
		jobs[i] = []int{1, 2, 3, i, 11, 45, 17, 1}
	}
	report, err := a.schedule(s.ctx, []*session{s}, goal, true, jobs)
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.live(s) {
		return
	}
	s.State = "active"
	if err != nil {
		s.Result = "Could not schedule the batch. Check available memory, connections and time left."
	} else {
		local := 0
		for _, w := range report.Workers {
			if w.Provider == -1 {
				local = w.Jobs
			}
		}
		s.Progress = 100
		s.Result = fmt.Sprintf("%s · %d local, %d on provider · %.2f ms setup · %.2f ms batch", goal, local, len(jobs)-local, float64(report.SetupNS)/1e6, float64(report.RunNS)/1e6)
	}
	a.changed()
}
