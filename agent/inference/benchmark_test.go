package inference

import (
	"encoding/json"
	"errors"
	"math"
	"strings"
	"testing"
)

func TestSummaryCountsTimedRepetitions(t *testing.T) {
	var a, b Machine
	one, err := Local(a.Eval)
	if err != nil || !strings.Contains(one.Summary(), "24 prefixes verified · 1 repetition · local") {
		t.Fatalf("local trace: %v, %s", err, one.Summary())
	}
	ten, err := Benchmark(a.Eval, b.Eval, false, 10)
	if err != nil || !strings.Contains(ten.Summary(), "24 prefixes verified · 10 repetitions · median local") {
		t.Fatalf("repeated trace: %v, %s", err, ten.Summary())
	}
}

func TestBenchmarkRoundTrip(t *testing.T) {
	a, b := Machine{AllowMove: true}, Machine{AllowMove: true}
	r, err := Benchmark(wire(&a), wire(&b), true, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !r.Verified || len(r.Results) != 7 || len(r.Summary()) > 300 || r.BestFixed != r.Selected {
		t.Fatal("incomplete benchmark or early adaptive claim")
	}
	if r.HindsightMinRPCs == nil || *r.HindsightMinRPCs != 1 {
		t.Fatal("wrong fixed call bound")
	}
	for _, plan := range r.Results {
		if len(plan.Trials) != 2 || plan.MedianNS <= 0 || plan.P95NS < plan.MedianNS {
			t.Fatalf("missing times: %s", plan.Name)
		}
		if plan.TraceCalibrated != (plan.Name == fixedProfile) || max(plan.LocalWeightBytes, plan.RemoteWeightBytes) > MinMiB<<20 {
			t.Fatal("invalid calibration disclosure or weight budget")
		}
		for _, x := range plan.Trials {
			hits := 0
			for i, n := range x.RemoteHits {
				if n > r.Hits[i] {
					t.Fatal("inconsistent remote hits")
				}
				hits += n
			}
			if x.WaitNS > x.ElapsedNS || x.LocalNS > x.ElapsedNS || x.RemoteNS > x.ElapsedNS {
				t.Fatal("incorrect timing scope")
			}
			switch plan.Name {
			case localPlan:
				if x.RemoteCalls != 0 || hits != 0 || x.WaitNS != 0 {
					t.Fatal("local used remote")
				}
			case independent:
				if x.RemoteCalls != 12 || hits != 24 {
					t.Fatal("independent request count")
				}
			case whole:
				if x.RemoteCalls != 24 || hits != 48 {
					t.Fatal("layer was split")
				}
			case fixedProfile:
				if x.RemoteCalls != *r.HindsightMinRPCs || x.LocalMask != profiled {
					t.Fatal("profiled placement missed its target")
				}
			case fixedA, fixedB:
				if x.RemoteCalls < 1 || hits < x.RemoteCalls || hits > 2*x.RemoteCalls {
					t.Fatal("wrong static batching")
				}
			case adaptive:
				if x.LocalMask != contiguous && x.ForecastNS <= x.SetupNS+x.SetupNS/4 {
					t.Fatal("unjustified move")
				}
			}
		}
	}
	t.Log(r.Summary())
	for _, result := range r.Results {
		t.Logf("%s %.3f ms median, %.3f ms exposed remote wait, calls in first trial %d", result.Name, float64(result.MedianNS)/1e6, float64(result.MedianWaitNS)/1e6, result.Trials[0].RemoteCalls)
	}
}

func TestNoMoveAndBoundedReport(t *testing.T) {
	var a, b Machine
	r, err := Benchmark(a.Eval, b.Eval, false, 20)
	if err != nil || !r.Verified || len(r.Results) != 6 || r.Selected != r.BestFixed {
		t.Fatalf("fixed test: %v", err)
	}
	raw, err := json.Marshal(r)
	if err != nil || len(raw) > 65536 {
		t.Fatal("oversized report")
	}
	for _, p := range r.Results {
		if p.Name == adaptive {
			t.Fatal("unapproved plan")
		}
	}
}

func TestBenchmarkAbort(t *testing.T) {
	var a, b Machine
	for _, n := range []int{-1, 0, 21} {
		if _, err := Benchmark(a.Eval, b.Eval, false, n); err == nil {
			t.Fatal("invalid repetition count")
		}
	}
	fail := errors.New("worker unavailable")
	lost := func(in Input) (Output, error) {
		if in.Op == partial {
			return Output{}, fail
		}
		return b.Eval(in)
	}
	if r, err := Benchmark(a.Eval, lost, false, 1); !errors.Is(err, fail) || r.Verified {
		t.Fatal("missing worker ignored")
	}
	badScores := func(in Input) (Output, error) {
		o, err := b.Eval(in)
		if len(o.Scores) > 0 {
			o.Scores[0] += 0.01
		}
		return o, err
	}
	if r, err := Benchmark(a.Eval, badScores, false, 1); !errors.Is(err, errMismatch) || r.Verified {
		t.Fatal("changed score accepted")
	}
	badActivation := func(in Input) (Output, error) {
		o, err := b.Eval(in)
		if in.Op == layer {
			o.X[0] = float32(math.NaN())
		}
		return o, err
	}
	if r, err := Benchmark(a.Eval, badActivation, false, 1); !errors.Is(err, errOutput) || r.Verified {
		t.Fatal("invalid activation accepted")
	}
}

func TestForecastUsesBothHalvesAndCosts(t *testing.T) {
	history := make([]Output, prompt)
	for i := range history {
		history[i].Picks = []Pick{{4, .6}, {5, .4}}
	}
	mask, gain := proposal(history, 16, 800, 100)
	if mask&(1<<4|1<<5) != 1<<4|1<<5 || gain != 1600 {
		t.Fatal("missed sustained savings")
	}
	if mask, _ := proposal(history, 16, 800, 1500); mask != contiguous {
		t.Fatal("insufficient margin")
	}
	for i := 0; i < prompt/2; i++ {
		history[i].Picks = []Pick{{1, .6}, {2, .4}}
	}
	if mask, _ := proposal(history, 16, 800, 1); mask != contiguous {
		t.Fatal("transient popularity triggered move")
	}
}

func TestSelectionUsesStrongestBaseline(t *testing.T) {
	plan := func(name string, total int64) Result {
		r := Result{Name: name, Trials: make([]Trial, 10)}
		for i := range r.Trials {
			r.Trials[i] = Trial{ElapsedNS: total, LocalMask: profiled}
		}
		r.summarize()
		return r
	}
	r := Report{Results: []Result{plan(fixedA, 200), plan(fixedB, 150), plan(fixedProfile, 100), plan(adaptive, 98)}}
	r.choose()
	if r.BestGenericFixed != fixedB || r.BestFixed != fixedProfile || r.Selected != fixedProfile {
		t.Fatal("marginal gain displaced fixed")
	}
	r.Results[3] = plan(adaptive, 90)
	r.choose()
	if r.Selected != adaptive {
		t.Fatal("consistent gain ignored")
	}
	for i := 0; i < 3; i++ {
		r.Results[3].Trials[i].ElapsedNS = 150
	}
	r.Results[3].summarize()
	r.choose()
	if r.Selected != fixedProfile {
		t.Fatal("inconsistent gain displaced fixed")
	}
}
