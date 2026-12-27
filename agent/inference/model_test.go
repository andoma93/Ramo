package inference

import (
	"encoding/json"
	"errors"
	"math"
	"slices"
	"testing"
)

func TestGoldenPrefixes(t *testing.T) {
	var m Machine
	r, err := Local(m.Eval)
	if err != nil {
		t.Fatal(err)
	}
	want := []int{30, 21, 30, 50, 30, 21, 14, 50, 30, 21, 52, 13, 30, 14, 13, 13, 13, 13, 30, 50, 30, 21, 14, 43}
	if !r.Verified || !slices.Equal(r.Predictions, want) || r.Hits != [experts]int{1, 11, 16, 3, 0, 0, 17, 0} {
		t.Fatal("reference changed without a model revision")
	}
	pred, err := Predict(m.Eval, r.Prefix)
	if err != nil || !slices.Equal(pred, r.Predictions) {
		t.Fatalf("predict disagrees: %v", err)
	}
	o, err := m.Eval(Input{Tokens: r.Prefix})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(o.Picks, []Pick{{0, 0.5068649}, {1, 0.4931351}}) || math.Float32bits(o.Scores[0]) != 3192315630 {
		t.Fatal("router or reference logit changed")
	}
	if got := m.core.route(make([]float32, width)); !slices.Equal(got, []Pick{{0, .5}, {1, .5}}) {
		t.Fatal("router tie-break error")
	}
}

func TestBadInput(t *testing.T) {
	var m Machine
	for _, tokens := range [][]int{nil, {}, {-1}, {64}, {0, 1, -1}, make([]int, 65)} {
		if _, err := Predict(m.Eval, tokens); !errors.Is(err, errInput) {
			t.Fatal("bad prefix accepted")
		}
		if _, err := m.Eval(Input{Tokens: tokens}); !errors.Is(err, errInput) {
			t.Fatal("bad token accepted")
		}
	}
	if ids, err := Predict(m.Eval, make([]int, 64)); err != nil || len(ids) != 64 {
		t.Fatal("legal prefix rejected")
	}
	for _, in := range []Input{
		{Op: 255}, {Op: begin, Mask: 7}, {Op: layer, Tokens: []int{1}, X: make([]float32, width)},
		{Op: full, Tokens: []int{1}, Mask: all}, {Op: full, Tokens: []int{1}, X: make([]float32, width)},
		{Op: head, X: make([]float32, width+1)}, {Op: encode, Tokens: []int{1}},
		{Op: layer}, {Op: move, Mask: striped}, {Op: begin, Mask: 0x33},
	} {
		if _, err := m.Eval(in); err == nil {
			t.Fatal("invalid operation accepted")
		}
	}
	for _, v := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1)), 3, -3} {
		x := make([]float32, width)
		x[3] = v
		for _, op := range []uint8{head, layer} {
			if _, err := m.Eval(Input{Op: op, X: x}); err == nil {
				t.Fatal("invalid activation accepted")
			}
		}
	}
	if m.mask != all {
		t.Fatal("failed calls changed residency")
	}
}

func TestAllAssignments(t *testing.T) {
	tokens := prefixes()
	var ref Machine
	want := make([]Output, len(tokens))
	for i := range tokens {
		want[i], _ = ref.Eval(Input{Tokens: tokens[:i+1]})
	}
	plans := 0
	for mask := uint8(1); mask < all; mask++ {
		a, b := Machine{AllowMove: true}, Machine{AllowMove: true}
		if err := configure(a.Eval, begin, contiguous); err != nil {
			t.Fatal(err)
		}
		if err := configure(b.Eval, begin, ^contiguous); err != nil {
			t.Fatal(err)
		}
		if mask != contiguous {
			if err := configure(a.Eval, move, mask); err != nil {
				continue
			}
			if err := configure(b.Eval, move, ^mask); err != nil {
				t.Fatal(err)
			}
		}
		plans++
		for i := range a.bank {
			if (a.bank[i] != nil) == (b.bank[i] != nil) {
				t.Fatal("expert duplicated or lost")
			}
		}
		trial := Trial{LocalMask: mask}
		got := make([]Output, len(tokens))
		for i := range tokens {
			o, err := trial.expertSplit(a.Eval, b.Eval, tokens[:i+1])
			if err != nil {
				t.Fatal(err)
			}
			got[i] = o
		}
		if !matches(want, got) {
			t.Fatalf("mask %02x changed scores or routing", mask)
		}
	}
	if plans != 70 {
		t.Fatalf("expected 70 four-expert allocations, got %d", plans)
	}
}

func TestMovePermissionAndCapacity(t *testing.T) {
	var m Machine
	if err := configure(m.Eval, begin, contiguous); err != nil {
		t.Fatal(err)
	}
	if err := configure(m.Eval, move, 0x33); err == nil || m.mask != contiguous {
		t.Fatal("move without consent")
	}
	if _, err := m.Eval(Input{Tokens: []int{1}}); err == nil {
		t.Fatal("implicitly loaded full bank")
	}
	m.AllowMove = true
	if err := configure(m.Eval, move, 0x7f); err == nil {
		t.Fatal("excess capacity")
	}
	if err := configure(m.Eval, move, 0x33); err != nil {
		t.Fatal(err)
	}
	if err := configure(m.Eval, move, 0x3c); err == nil {
		t.Fatal("second move")
	}
	if err := configure(m.Eval, begin, striped); err != nil || m.mask != striped || m.moved {
		t.Fatal("trial reset failed")
	}
}

// Exercise the same numeric round trip as the supervisor without opening a
// socket or assuming the transport will preserve floating point bit patterns.
func wire(m *Machine) Call {
	return func(in Input) (Output, error) {
		raw, err := json.Marshal(in)
		if err != nil || len(raw) > 8192 {
			return Output{}, errInput
		}
		var decoded Input
		if err = json.Unmarshal(raw, &decoded); err != nil {
			return Output{}, err
		}
		out, err := m.Eval(decoded)
		if err != nil {
			return Output{}, err
		}
		raw, err = json.Marshal(out)
		if err != nil || len(raw) > 8192 {
			return Output{}, errOutput
		}
		var delivered Output
		err = json.Unmarshal(raw, &delivered)
		return delivered, err
	}
}
