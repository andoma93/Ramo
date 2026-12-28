package main

import (
	"context"
	"io"
	"sync"
	"sync/atomic"
	"time"
)

const wholeIdle = 90 * time.Second

type wholeJob struct {
	group  wholeGroup
	result chan wholeResult
}

// One private helper owns at most three groups, each with fresh attention
// state. Its owner goroutine always calls Wait, including on idle revocation
// when no client is waiting for a response or calling Close.
type wholeWorker struct {
	parent            context.Context
	cancel            context.CancelCauseFunc
	jobs              chan wholeJob
	ready, stop, done chan struct{}
	once              sync.Once
	busy              atomic.Bool
	// Published by closing done, never read while the helper is running.
	stats wholeStats
	err   error
}

func openWholeWorker(parent context.Context, root, worker string) (*wholeWorker, error) {
	return openWholeChecked(parent, root, worker, wholeNormalPressure)
}

func openWholeChecked(parent context.Context, root, worker string, normal func() bool) (*wholeWorker, error) {
	return startWholeWorker(parent, func(ctx context.Context, w *wholeWorker) (wholeStats, error) {
		return w.launch(ctx, root, worker, normal)
	})
}

func startWholeWorker(parent context.Context, launch func(context.Context, *wholeWorker) (wholeStats, error)) (*wholeWorker, error) {
	ctx, cancel := context.WithCancelCause(parent)
	w := &wholeWorker{parent: parent, cancel: cancel, jobs: make(chan wholeJob),
		ready: make(chan struct{}), stop: make(chan struct{}), done: make(chan struct{})}
	go func() {
		defer close(w.done)
		defer cancel(nil)
		w.stats, w.err = launch(ctx, w)
	}()
	select {
	case <-w.ready:
		return w, nil
	case <-w.done:
		return nil, w.failure()
	}
}

func (w *wholeWorker) failure() error {
	if w.err != nil {
		return w.err
	}
	return errUnavailable
}

func (w *wholeWorker) serve(ctx context.Context, in io.Writer, out io.Reader, check func() error, idle time.Duration) error {
	deadline := time.Now().Add(idle)
	timer := time.NewTimer(idle)
	defer timer.Stop()
	for i := 0; i < 3; i++ {
		select {
		case <-ctx.Done():
			return context.Cause(ctx)
		case <-w.stop:
			return nil
		case <-timer.C:
			return context.DeadlineExceeded
		case job := <-w.jobs:
			// A timer that has already expired cannot admit another job.
			if !timer.Stop() || !time.Now().Before(deadline) {
				return context.DeadlineExceeded
			}
			if err := check(); err != nil {
				return err
			}
			if err := context.Cause(ctx); err != nil {
				return err
			}
			result, err := wholeEvaluate(in, out, job.group)
			if err != nil {
				return err
			}
			if err := check(); err != nil {
				return err
			}
			if err := context.Cause(ctx); err != nil {
				return err
			}
			// Run waits until either this handoff or final cleanup. Never
			// deliver a partial answer from a cancelled or over-budget job.
			job.result <- result
			deadline = time.Now().Add(idle)
			timer.Reset(idle)
		}
	}
	return nil
}

func (w *wholeWorker) Run(g wholeGroup) (wholeResult, error) {
	if !w.busy.CompareAndSwap(false, true) {
		return wholeResult{}, errUnavailable
	}
	defer w.busy.Store(false)
	if err := validateWholeGroups([]wholeGroup{g}); err != nil {
		w.cancel(err)
		return wholeResult{}, err
	}
	job := wholeJob{group: g, result: make(chan wholeResult)}
	select {
	case <-w.stop:
		return wholeResult{}, errUnavailable
	case <-w.done:
		return wholeResult{}, w.failure()
	case w.jobs <- job:
	}
	select {
	case <-w.done:
		return wholeResult{}, w.failure()
	case result := <-job.result:
		if err := context.Cause(w.parent); err != nil {
			return wholeResult{}, err
		}
		return result, nil
	}
}

// Closing an active exchange interrupts it. Normal close between groups
// signals EOF and waits for the child's exit and the verified handles.
func (w *wholeWorker) Close() (wholeStats, error) {
	w.once.Do(func() {
		close(w.stop)
		if w.busy.Load() {
			w.cancel(context.Canceled)
		}
	})
	<-w.done
	return w.stats, w.err
}
