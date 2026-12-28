package inference

import (
	"fmt"
	"math/bits"
	"slices"
)

const (
	localPlan    = "local"
	independent  = "independent"
	whole        = "whole-layer"
	fixedA       = "fixed-contiguous"
	fixedB       = "fixed-striped"
	fixedProfile = "fixed-profiled"
	adaptive     = "adaptive"
	prompt       = 8
)

// The continuation is teacher-forced. No result or continuation token is
// passed to the planner before the single decision at the prompt boundary.
func prefixes() []int {
	return []int{2, 11, 45, 17, 2, 11, 22, 17, 2, 11, 44, 17, 2, 22, 11, 17, 3, 11, 45, 17, 2, 11, 22, 19}
}

// Times use one coordinator clock. Setup covers initial static placement only.
// Elapsed includes planning, any reconfiguration and all IPC on the hot path.
// Wait is exposed time waiting for remote replies (including remote compute).
// In independent mode local work can overlap part of the remote call.
type Trial struct {
	SetupNS     int64        `json:"setup_ns"`
	ElapsedNS   int64        `json:"elapsed_ns"`
	LocalNS     int64        `json:"local_ns"`
	RemoteNS    int64        `json:"remote_ns"`
	WaitNS      int64        `json:"wait_ns"`
	RemoteCalls int          `json:"remote_calls"`
	RemoteHits  [experts]int `json:"remote_hits"`
	LocalMask   uint8        `json:"local_mask"`
	ForecastNS  int64        `json:"forecast_ns,omitempty"`
	MoveNS      int64        `json:"move_ns,omitempty"`
}

type Result struct {
	Name            string `json:"name"`
	TraceCalibrated bool   `json:"trace_calibrated,omitempty"`
	// Array sizes for this model only. These exclude process overhead,
	// transient buffers and any RSS retained by the Go allocator.
	LocalWeightBytes  int     `json:"local_weight_bytes"`
	RemoteWeightBytes int     `json:"remote_weight_bytes"`
	MedianNS          int64   `json:"median_ns"`
	P95NS             int64   `json:"p95_ns"`
	MedianWaitNS      int64   `json:"median_wait_ns"`
	Trials            []Trial `json:"trials"`
}

type Report struct {
	Model            string       `json:"model"`
	Revision         string       `json:"revision"`
	Prefix           []int        `json:"prefix"`
	PromptLength     int          `json:"prompt_length"`
	Predictions      []int        `json:"predictions"`
	Hits             [experts]int `json:"hits"`
	Verified         bool         `json:"verified"`
	Results          []Result     `json:"results"`
	BestFixed        string       `json:"best_fixed,omitempty"`
	BestGenericFixed string       `json:"best_generic_fixed,omitempty"`
	// Exhaustive hindsight bound on expert RPC count alone. This is not a
	// time estimate. The adaptive planner cannot use this result.
	HindsightMinRPCs *int   `json:"hindsight_min_fixed_rpcs,omitempty"`
	Selected         string `json:"selected"`
	Decision         string `json:"decision"`
}

func (r Report) Summary() string {
	if !r.Verified || len(r.Results) == 0 {
		return "No verified model result."
	}
	// Prefixes describe one trace. Each timed repetition replays the same
	// trace, and the unmeasured warm-up is excluded from Trials.
	repetitions := len(r.Results[0].Trials)
	label := "repetitions"
	if repetitions == 1 {
		label = "repetition"
	}
	summary := fmt.Sprintf("Mini MoE CPU · %d prefixes verified · %d %s", len(r.Prefix), repetitions, label)
	local := float64(r.Results[0].MedianNS) / 1e6
	if len(r.Results) == 1 {
		return fmt.Sprintf("%s · local %.3f ms", summary, local)
	}
	var fixed, proposal int64
	for _, plan := range r.Results {
		if plan.Name == r.BestFixed {
			fixed = plan.MedianNS
		}
		if plan.Name == adaptive {
			proposal = plan.MedianNS
		}
	}
	optional := ""
	if proposal != 0 {
		optional = fmt.Sprintf(" · adaptive %.3f ms", float64(proposal)/1e6)
	}
	return fmt.Sprintf("%s · median local %.3f ms · %s %.3f ms%s · expert choice %s. %s", summary, local, r.BestFixed, float64(fixed)/1e6, optional, r.Selected, r.Decision)
}

// Local validates an unsplit run on the same prefixes used by Benchmark.
func Local(local Call) (Report, error) {
	return compare(local, nil, false, 1)
}

// Benchmark compares two directly connected, independently approved workers.
// Calls must address distinct serial machines. Use 1..20 repetitions.
// Either call failing aborts the trial and the whole report. Callers must
// end both workers on failure. Selected recommends an expert plan only.
func Benchmark(local, remote Call, allowMove bool, repetitions int) (Report, error) {
	if remote == nil {
		return Report{}, errInput
	}
	return compare(local, remote, allowMove, repetitions)
}

func compare(local, remote Call, allowMove bool, repetitions int) (Report, error) {
	if local == nil || repetitions < 1 || repetitions > 20 {
		return Report{}, errInput
	}
	r := Report{Model: Model, Revision: Revision, Prefix: prefixes(), PromptLength: prompt, Selected: localPlan}
	plans := []string{localPlan}
	if remote != nil {
		plans = append(plans, independent, whole, fixedA, fixedB, fixedProfile)
		if allowMove {
			plans = append(plans, adaptive)
		}
	}
	// Warm every mode and require exact output equality before timing trials.
	var reference []Output
	for _, name := range plans {
		_, out, err := runTrial(name, local, remote, r.Prefix)
		if err != nil {
			return Report{}, err
		}
		if name == localPlan {
			reference = out
			for _, o := range out {
				id, err := next(o)
				if err != nil {
					return Report{}, err
				}
				r.Predictions = append(r.Predictions, id)
				for _, p := range o.Picks {
					r.Hits[p.ID]++
				}
			}
		} else if !matches(reference, out) {
			return Report{}, errMismatch
		}
		r.Results = append(r.Results, Result{Name: name, TraceCalibrated: name == fixedProfile})
	}
	// Alternate the entire order to counteract warm-up and order effects.
	for rep := 0; rep < repetitions; rep++ {
		for j := range plans {
			i := j
			if rep%2 != 0 {
				i = len(plans) - 1 - j
			}
			t, out, err := runTrial(plans[i], local, remote, r.Prefix)
			if err != nil {
				return Report{}, err
			}
			if !matches(reference, out) {
				return Report{}, errMismatch
			}
			r.Results[i].Trials = append(r.Results[i].Trials, t)
		}
	}
	for i := range r.Results {
		r.Results[i].summarize()
	}
	if remote != nil {
		r.choose()
		minRPCs := len(reference)
		for mask := uint8(1); mask < all; mask++ {
			if bits.OnesCount8(mask) == 4 {
				calls := remotePairs(reference, mask)
				minRPCs = min(minRPCs, calls[0]+calls[1])
			}
		}
		r.HindsightMinRPCs = &minRPCs
	}
	r.Verified = true
	return r, nil
}

func matches(want, got []Output) bool {
	if len(want) != len(got) {
		return false
	}
	for i, o := range got {
		if !slices.Equal(o.Picks, want[i].Picks) || !slices.Equal(o.Scores, want[i].Scores) {
			return false
		}
	}
	return true
}

func median(x []int64) int64 {
	slices.Sort(x)
	return (x[(len(x)-1)/2] + x[len(x)/2]) / 2
}

func (r *Result) summarize() {
	const coreBytes = 4 * width * (2*vocab + width + experts)
	const expertBytes = 4 * 2 * width * hidden
	count := bits.OnesCount8(r.Trials[0].LocalMask)
	r.LocalWeightBytes = coreBytes + count*expertBytes
	if r.Name == independent {
		r.RemoteWeightBytes = r.LocalWeightBytes
	} else if r.Name != localPlan {
		r.RemoteWeightBytes = coreBytes + (experts-count)*expertBytes
	}
	var total, wait []int64
	for _, t := range r.Trials {
		total = append(total, t.ElapsedNS)
		wait = append(wait, t.WaitNS)
	}
	r.MedianNS = median(total)
	r.MedianWaitNS = median(wait)
	r.P95NS = total[(95*len(total)-1)/100]
}

// The fixed comparison includes both generic 4+4 baselines and a stronger
// fixed placement calibrated on the complete trace (including the suffix).
// A win here says nothing about throughput or speed relative to local CPU.
func (r *Report) choose() {
	var best, generic, alt *Result
	for i := range r.Results {
		p := &r.Results[i]
		switch p.Name {
		case fixedA, fixedB, fixedProfile:
			if p.Name != fixedProfile && (generic == nil || p.MedianNS < generic.MedianNS) {
				generic = p
			}
			if best == nil || p.MedianNS < best.MedianNS {
				best = p
			}
		case adaptive:
			alt = p
		}
	}
	r.BestGenericFixed, r.BestFixed, r.Selected = generic.Name, best.Name, best.Name
	r.Decision = "Moves disabled."
	if alt == nil {
		return
	}
	wins, moves := 0, 0
	for i, t := range alt.Trials {
		if t.ElapsedNS < best.Trials[i].ElapsedNS {
			wins++
		}
		if t.LocalMask != contiguous {
			moves++
		}
	}
	n := len(alt.Trials)
	switch {
	case moves == 0:
		r.Decision = "Forecast did not justify a move."
	case n < 10:
		r.Decision = "Fewer than ten trials."
	case moves*5 < 4*n || wins*5 < 4*n || alt.MedianNS*100 > best.MedianNS*95:
		r.Decision = "No consistent 5% median gain."
	default:
		r.Selected = adaptive
		r.Decision = "Adaptive passed the split comparison."
	}
}

// One remote call serves both experts when both reside on the peer.
func remotePairs(history []Output, mask uint8) [2]int {
	var n [2]int
	for i, o := range history {
		for _, p := range o.Picks {
			if mask&(1<<p.ID) == 0 {
				n[i*2/len(history)]++
				break
			}
		}
	}
	return n
}

// Minimize remote activations. Savings must persist in both prompt halves.
// Fresh static setup is a conservative proxy for the cost of a swap: two
// acknowledgments and regeneration of both full banks of four experts.
func proposal(history []Output, remaining int, waitNS, setupNS int64) (uint8, int64) {
	base := remotePairs(history, contiguous)
	before := base[0] + base[1]
	if before == 0 {
		return contiguous, 0
	}
	best, saved := contiguous, 0
	for mask := uint8(1); mask < all; mask++ {
		if bits.OnesCount8(mask) != 4 {
			continue
		}
		after := remotePairs(history, mask)
		gain := before - after[0] - after[1]
		if after[0] < base[0] && after[1] < base[1] && gain > saved {
			best, saved = mask, gain
		}
	}
	forecast := waitNS * int64(saved*remaining) / int64(before*len(history))
	if forecast <= setupNS+setupNS/4 {
		return contiguous, forecast
	}
	return best, forecast
}
