package inference

import (
	"slices"
	"time"
)

func runTrial(name string, local, remote Call, tokens []int) (Trial, []Output, error) {
	var t Trial
	t.LocalMask = all
	other := all
	switch name {
	case whole:
		t.LocalMask = 0
	case fixedA, adaptive:
		t.LocalMask, other = contiguous, ^contiguous
	case fixedB:
		t.LocalMask, other = striped, ^striped
	case fixedProfile:
		t.LocalMask, other = profiled, ^profiled
	}
	start := time.Now()
	if err := configure(local, begin, t.LocalMask); err != nil {
		return Trial{}, nil, err
	}
	if name != localPlan {
		if err := configure(remote, begin, other); err != nil {
			return Trial{}, nil, err
		}
	}
	t.SetupNS = time.Since(start).Nanoseconds()
	results := make([]Output, len(tokens))
	here := func(in Input) (Output, error) {
		start := time.Now()
		o, err := local(in)
		t.LocalNS += time.Since(start).Nanoseconds()
		return o, err
	}
	there := func(in Input) (Output, error) {
		start := time.Now()
		o, err := remote(in)
		elapsed := time.Since(start).Nanoseconds()
		t.RemoteNS += elapsed
		t.RemoteCalls++
		if name != independent {
			t.WaitNS += elapsed
		}
		return o, err
	}
	start = time.Now()
	for i := 0; i < len(tokens); i++ {
		prefix := tokens[:i+1]
		var err error
		switch name {
		case localPlan:
			results[i], err = here(Input{Tokens: prefix})
		case independent:
			// Two complete independent prefix evaluations, no shared state.
			// Wait for both even when the first one fails.
			done := make(chan struct{})
			var otherErr error
			go func() {
				results[i+1], otherErr = there(Input{Tokens: tokens[:i+2]})
				close(done)
			}()
			results[i], err = here(Input{Tokens: prefix})
			wait := time.Now()
			<-done
			t.WaitNS += time.Since(wait).Nanoseconds()
			if err == nil {
				err = otherErr
			}
			i++
			if err == nil {
				if !validPicks(results[i].Picks) {
					return Trial{}, nil, errOutput
				}
				for _, p := range results[i].Picks {
					t.RemoteHits[p.ID]++
				}
			}
		case whole:
			results[i], err = t.wholeLayer(here, there, prefix)
		default:
			if name == adaptive && i == prompt {
				mask, gain := proposal(results[:i], len(tokens)-i, t.WaitNS, t.SetupNS)
				t.ForecastNS = gain
				if mask != t.LocalMask {
					change := time.Now()
					if err := configure(here, move, mask); err != nil {
						return Trial{}, nil, err
					}
					if err := configure(there, move, ^mask); err != nil {
						return Trial{}, nil, err
					}
					t.LocalMask = mask
					t.MoveNS = time.Since(change).Nanoseconds()
				}
			}
			results[i], err = t.expertSplit(here, there, prefix)
		}
		if err != nil {
			return Trial{}, nil, err
		}
	}
	t.ElapsedNS = time.Since(start).Nanoseconds()
	return t, results, nil
}

func (t *Trial) wholeLayer(local, remote Call, tokens []int) (Output, error) {
	x, err := local(Input{Op: encode, Tokens: tokens})
	if err != nil {
		return Output{}, err
	}
	if !validVector(x.X, 1) {
		return Output{}, errOutput
	}
	y, err := remote(Input{Op: layer, X: x.X})
	if err != nil {
		return Output{}, err
	}
	if !validVector(y.X, 2) || !validPicks(y.Picks) {
		return Output{}, errOutput
	}
	for _, p := range y.Picks {
		t.RemoteHits[p.ID]++
	}
	o, err := local(Input{Op: head, X: y.X})
	o.Picks = y.Picks
	return o, err
}

func (t *Trial) expertSplit(local, remote Call, tokens []int) (Output, error) {
	o, err := local(Input{Op: shard, Tokens: tokens})
	if err != nil {
		return Output{}, err
	}
	if !validVector(o.X, 1) || !validPicks(o.Picks) {
		return Output{}, errOutput
	}
	needed := false
	for _, p := range o.Picks {
		if t.LocalMask&(1<<p.ID) == 0 {
			t.RemoteHits[p.ID]++
			needed = true
		}
	}
	var peer Output
	if needed {
		peer, err = remote(Input{Op: partial, X: o.X})
		if err != nil {
			return Output{}, err
		}
		if !slices.Equal(o.Picks, peer.Picks) {
			return Output{}, errMismatch
		}
	}
	for i, p := range o.Picks {
		if t.LocalMask&(1<<p.ID) == 0 {
			if o.Parts[i] != nil {
				return Output{}, errOutput
			}
			o.Parts[i] = peer.Parts[i]
		} else if peer.Parts[i] != nil {
			return Output{}, errOutput
		}
		if !validVector(o.Parts[i], 1) {
			return Output{}, errOutput
		}
	}
	scores, err := local(Input{Op: head, X: reduce(o.X, o.Picks, o.Parts)})
	scores.Picks = o.Picks
	return scores, err
}
