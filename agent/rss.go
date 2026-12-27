package main

import (
	"os"
	"time"
)

// Called with the agent lock held. Only a supervised child of the
// provider can be sampled. No process identifiers enter the protocol.
func (a *agent) grantProcessLocked() *os.Process {
	s := a.in
	if !a.live(s) || s.State != "active" {
		return nil
	}
	var child *os.Process
	var exited <-chan struct{}
	switch {
	case s.worker != nil:
		child, exited = s.worker.cmd.Process, s.worker.exited
	case s.compute != nil:
		child, exited = s.compute.process, s.compute.done
	}
	select {
	case <-exited:
		return nil
	default:
		return child
	}
}

// Desktop-only observation of the child process. The OS may count shared
// pages. This value never participates in quota or admission decisions.
func (a *agent) sampleWorkerRSS() {
	a.mu.Lock()
	child := a.grantProcessLocked()
	if child == nil || time.Since(a.lastRSSSample) < time.Second {
		a.mu.Unlock()
		return
	}
	a.lastRSSSample = time.Now()
	a.mu.Unlock()

	// Release, worker replacement and revocation can proceed during OS I/O.
	rss := workerRSS(child)
	a.mu.Lock()
	if a.grantProcessLocked() == child {
		a.in.WorkerRSSBytes = max(0, rss)
	}
	a.mu.Unlock()
}
