package main

import (
	"cmp"
	"slices"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
)

// Model work estimates are relative weights for a cold start, never a
// measured speed. Balance the cost of the active projections, including
// the dense first block and the vocabulary projection on the second stage.
func (m largeModel) localBoundary() byte {
	// The pinned 8-bit model uses 8 of 128 experts, the BF16 model 6 of 64.
	// The 8-bit affine format has 4 extra bytes per group of 64.
	row, first, head := float64(1), float64(1), float64(1)
	switch m.code {
	case 4:
		row = 59.51 + 6*16.5
		first = 154.51
		head = float64(m.vocabulary) * stageRowBytes / MiB
	case 3:
		const scale = 68.0 / 64 / MiB
		row = (2048*2048*2 + 2*2048*512 + 2048*128 + 8*3*768*2048) * scale
		first = row
		head = float64(m.vocabulary) * 2048 * scale
	}
	n := int(m.layers)
	return byte(max(1, min(n-1, int((float64(n)+(head+row-first)/row)/2+0.5))))
}

// Observations are ephemeral, bounded and scoped to the pinned model and
// current discovery instance. No prompts, addresses or tokens are retained.
type placementKey struct {
	code byte
	peer string
}
type generationCost struct {
	updated                time.Time
	setup, prefill, decode time.Duration
	failed                 bool
}
type placementHistory map[placementKey]generationCost

func (h placementHistory) recent(k placementKey, now time.Time) generationCost {
	v := h[k]
	expiry := 15 * time.Minute
	if v.failed {
		expiry = 45 * time.Second
	}
	if v.updated.IsZero() || now.Sub(v.updated) > expiry {
		return generationCost{}
	}
	return v
}
func (a *agent) observePlacement(k placementKey, c generationCost) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.placements == nil {
		a.placements = make(placementHistory)
	}
	if len(a.placements) >= 64 {
		for key, v := range a.placements {
			if key.peer != "" && (time.Since(v.updated) > 15*time.Minute || len(a.placements) >= 64) {
				delete(a.placements, key)
			}
		}
	}
	c.updated = time.Now()
	prior := a.placements.recent(k, c.updated)
	if !c.failed && !prior.failed && !prior.updated.IsZero() {
		smooth := func(old, new time.Duration) time.Duration {
			if old <= 0 {
				return new
			}
			if new <= 0 {
				return old
			}
			return (old + new) / 2
		}
		c.prefill = smooth(prior.prefill, c.prefill)
		c.decode = smooth(prior.decode, c.decode)
		c.setup = smooth(prior.setup, c.setup)
	}
	a.placements[k] = c
}

type generationAttempt struct {
	bridge *sdkBridge
	routes []route
	node   clusterRoute
	cost   generationCost
	local  bool
}

func (c generationCost) predict(prompt, answer int) time.Duration {
	return c.setup + time.Duration(prompt)*c.prefill + time.Duration(max(0, answer-1))*c.decode
}
func enoughForLocal(total, available int, pressure bool) bool {
	return !pressure && total > 0 && min(available, total) >= wholeReserveMiB(total)+2*largeBudgetMiB
}
func (a *agent) localModelLocked(id string) bool {
	if a.cluster == nil || a.cluster.invalid || !a.browse || !validExpertHelper(a.expert) || !a.settingsReadyLocked() {
		return false
	}
	for _, slot := range a.catalog.view() {
		if slot.ID == id && slot.Enabled && (slot.State == "ready" || slot.State == "idle" && slot.FilesPresent) {
			return true
		}
	}
	return false
}
func (a *agent) localHeadroom(m largeModel) bool {
	available := hardware.AvailableMiB()
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.in != nil || a.pressureSamples > 0 || !wholeNormalPressure() {
		return false
	}
	return enoughForLocal(a.hardware.TotalMiB, available, false) || a.fitsWarmStagesLocked(m, available, wholeFootprint)
}

// Rank each eligible peer against a measured local baseline. A cold,
// already-prepared peer gets a trial only if even the round trip is small
// relative to the fraction of decode work it can take over. Require a 5%
// margin for a measured switch. Re-evaluate the live link at attachment.
func orderAttempts(options []generationAttempt, m largeModel, prompt, answer int) []generationAttempt {
	var here generationCost
	hasLocal := false
	for _, p := range options {
		if p.local {
			here = p.cost
			hasLocal = true
			break
		}
	}
	baseline := here.predict(prompt, answer)
	rank := func(p generationAttempt) (int, time.Duration) {
		if p.local {
			if here.failed {
				return 3, 0
			}
			return 1, baseline
		}
		if p.cost.failed {
			return 4, 0
		}
		if !p.node.legacy && p.node.Ready&(1<<m.code) == 0 {
			return 3, 0
		}
		lag := p.node.latency
		if !hasLocal {
			if p.cost.prefill > 0 && (p.cost.decode > 0 || answer == 1) {
				return 0, p.cost.predict(prompt, answer)
			}
			return 1, lag
		}
		if here.prefill <= 0 || (here.decode <= 0 && answer > 1) || lag <= 0 {
			return 2, lag
		}
		if p.cost.prefill > 0 && (p.cost.decode > 0 || answer == 1) {
			// Include current network conditions without charging twice for
			// the time already reflected in an end-to-end observation.
			adjusted := p.cost
			adjusted.decode = max(adjusted.decode, lag)
			t := adjusted.predict(prompt, answer)
			if t < baseline*95/100 {
				return 0, t
			}
			return 2, t
		}
		perRow := here.decode
		if answer == 1 {
			perRow = here.prefill
		}
		share := perRow / 2
		if p.node.OS == "Linux" && m.code == vulkanModelCode {
			share = perRow * time.Duration(m.layers-vulkanSplit) / time.Duration(m.layers)
		}
		if lag*2 < share && !p.node.legacy {
			return 0, baseline*95/100 + lag
		}
		return 2, lag
	}
	slices.SortStableFunc(options, func(x, y generationAttempt) int {
		rx, tx := rank(x)
		ry, ty := rank(y)
		if rx != ry {
			return cmp.Compare(rx, ry)
		}
		return cmp.Compare(tx, ty)
	})
	return options
}

func (a *agent) generationPlan(options []generationAttempt, m largeModel, n, limit int) []generationAttempt {
	a.mu.Lock()
	defer a.mu.Unlock()
	now := time.Now()
	for i, p := range options {
		if !p.local && p.node.peer == "" {
			continue
		}
		options[i].cost = a.placements.recent(placementKey{m.code, p.node.peer}, now)
	}
	return orderAttempts(options, m, n, limit)
}

// Discovery latency can become stale. When a local fallback is still
// available, re-rank the connected route before sending any activations.
func (a *agent) preferLocal(m largeModel, n, limit int, remote generationAttempt, metrics []linkMetric) bool {
	for _, v := range metrics {
		if v.Selected && v.Samples > 0 && v.RTTMS > 0 {
			remote.node.latency = time.Duration(v.RTTMS * float64(time.Millisecond))
			return a.generationPlan([]generationAttempt{remote, {local: true}}, m, n, limit)[0].local
		}
	}
	return false
}
