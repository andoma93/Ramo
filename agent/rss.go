package main

import (
	"os"
	"time"
)

// Called with the agent lock held. Only supervised children of the
// provider can be sampled. No process identifiers enter the protocol.
func (a *agent) grantProcessesLocked() (children [2]*os.Process) {
	s := a.in
	if !a.live(s) || s.State != "active" {
		return children
	}
	running := func(child *os.Process, exited <-chan struct{}) *os.Process {
		select {
		case <-exited:
			return nil
		default:
			return child
		}
	}
	if s.worker != nil {
		children[0] = running(s.worker.cmd.Process, s.worker.exited)
	} else if s.compute != nil {
		children[0] = running(s.compute.process, s.compute.done)
		if s.pairCompute != nil {
			children[1] = running(s.pairCompute.process, s.pairCompute.done)
		}
	}
	return children
}

// Desktop-only observation. Shared pages may appear in both resident sets.
// This value never participates in quota or admission decisions.
func (a *agent) sampleWorkerRSS() {
	a.mu.Lock()
	children := a.grantProcessesLocked()
	if children[0] == nil || time.Since(a.lastRSSSample) < time.Second {
		a.mu.Unlock()
		return
	}
	a.lastRSSSample = time.Now()
	a.mu.Unlock()

	// Release, worker replacement and revocation can proceed during OS I/O.
	rss := max(0, workerRSS(children[0]))
	if children[1] != nil {
		rss += max(0, workerRSS(children[1]))
	}
	a.mu.Lock()
	if a.grantProcessesLocked() == children {
		a.in.WorkerRSSBytes = rss
	}
	a.mu.Unlock()
}
