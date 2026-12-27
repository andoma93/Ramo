// Package scheduler ranks only caller-approved destinations. It has no
// discovery, connection, retry or permission primitives.
package scheduler

import (
	"errors"
	"math"
	"slices"
	"time"
)

// MaxGrantMiB caps the logical payload of one approved 64-bit worker.
const MaxGrantMiB = 64 * 1024

type Goal string

const (
	Speed      Goal = "speed"
	Capacity   Goal = "capacity"
	Throughput Goal = "throughput"
)

func (g Goal) Valid() bool {
	return g == Speed || g == Capacity || g == Throughput
}

var ErrNoFit = errors.New("no approved worker has enough capacity and time")

// Worker holds measurements from this batch. Unit includes one synchronous
// operation over the actual worker channel. One setup call precedes each
// sequence of prefix evaluations. No attempt is made to infer compute speed
// from a vendor, CPU count or advertised machine RAM.
type Worker struct {
	Unit      time.Duration
	BudgetMiB int
	Remaining time.Duration
	Local     bool
}

// Assign returns a worker index per job, in original input order. Place long
// jobs first to avoid leaving a large tail on an otherwise idle pipeline.
func Assign(goal Goal, workers []Worker, lengths []int, minimumMiB int) ([]int, error) {
	if !goal.Valid() || len(workers) == 0 || len(workers) > 9 || len(lengths) == 0 || len(lengths) > 64 || minimumMiB <= 0 {
		return nil, ErrNoFit
	}
	order := make([]int, len(lengths))
	for j, n := range lengths {
		if n < 1 || n > 64 {
			return nil, ErrNoFit
		}
		order[j] = j
	}
	slices.SortStableFunc(order, func(i, j int) int { return lengths[j] - lengths[i] })
	queue := make([]time.Duration, len(workers))
	out := make([]int, len(lengths))
	for _, j := range order {
		best := -1
		var fastest time.Duration
		for i, w := range workers {
			if w.BudgetMiB < minimumMiB || w.Unit <= 0 || w.Unit > 10*time.Second {
				continue
			}
			cost := w.Unit * time.Duration(lengths[j]+1)
			finish := queue[i] + cost
			if finish+finish/10+time.Millisecond >= w.Remaining {
				continue
			}
			rank := cost
			switch goal {
			case Throughput:
				rank = finish
			case Speed:
				// Prefer local for near ties to avoid unnecessary transfers.
				if !w.Local {
					rank += rank / 20
				}
			case Capacity:
				if best >= 0 && w.BudgetMiB < workers[best].BudgetMiB {
					continue
				}
				if best >= 0 && w.BudgetMiB > workers[best].BudgetMiB {
					best = -1
				}
			}
			if best < 0 || rank < fastest || (rank == fastest && w.Local && !workers[best].Local) {
				best, fastest = i, rank
			}
		}
		if best < 0 {
			return nil, ErrNoFit
		}
		queue[best] += workers[best].Unit * time.Duration(lengths[j]+1)
		out[j] = best
	}
	return out, nil
}

// Store describes the current grant and a verified path. The available
// budget is separate from total system memory and from any GPU memory.
type Store struct {
	Limit, Used             int
	MiBPerSec, RTTMS, P95MS float64
	Remaining               time.Duration
}

// Place plans the next immutable block only. The cost estimates one write
// using the combined echo rate and a tail allowance per synchronous chunk.
// Throughput penalizes destinations with a high fraction of quota in use.
func Place(goal Goal, stores []Store, size, chunk int) (int, error) {
	if !goal.Valid() || size <= 0 || size > MaxGrantMiB<<20 || chunk < 1 || len(stores) > 8 {
		return -1, ErrNoFit
	}
	best, most := -1, -1
	fastest := math.Inf(1)
	for i, w := range stores {
		free := w.Limit - w.Used
		if w.Limit < 1 || w.Limit > MaxGrantMiB<<20 || w.Used < 0 || free < size || w.MiBPerSec <= 0 || w.RTTMS < 0 || w.P95MS < w.RTTMS {
			continue
		}
		operations := float64(1 + (size-1)/chunk)
		seconds := float64(size)/(1<<20)/w.MiBPerSec + (w.P95MS+operations*(w.P95MS-w.RTTMS))/1000
		if math.IsNaN(seconds) || math.IsInf(seconds, 0) || seconds*1.1 >= w.Remaining.Seconds() {
			continue
		}
		if goal == Throughput {
			seconds *= float64(w.Limit) / float64(free)
		}
		if goal == Capacity && free < most {
			continue
		}
		if best < 0 || (goal == Capacity && free > most) || seconds < fastest {
			best, most, fastest = i, free, seconds
		}
	}
	if best < 0 {
		return -1, ErrNoFit
	}
	return best, nil
}
