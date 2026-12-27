package inference

import "math/bits"

// An Input is a single fixed operation of the local catalog. Token IDs are
// integers 0..63. The only payload on a split model's data path is a vector
// of 32 activations. Mask is used solely at trial boundaries and placement.
type Input struct {
	Op     uint8     `json:"op"`
	Mask   uint8     `json:"mask,omitempty"`
	Tokens []int     `json:"tokens,omitempty"`
	X      []float32 `json:"x,omitempty"`
}

type Output struct {
	Mask   uint8        `json:"mask,omitempty"`
	X      []float32    `json:"x,omitempty"`
	Picks  []Pick       `json:"picks,omitempty"`
	Parts  [2][]float32 `json:"parts,omitempty"`
	Scores []float32    `json:"scores,omitempty"`
}

type Call func(Input) (Output, error)

const (
	full uint8 = iota
	begin
	move
	encode
	layer
	shard
	partial
	head

	all        uint8 = 0xff
	contiguous uint8 = 0x0f
	striped    uint8 = 0x55
	// Deliberately calibrated on this exact trace. Experts 1, 2, 3 and 6
	// minimize remote calls over all 70 possible four-expert assignments.
	profiled uint8 = 0x4e
)

// Machine owns one serial worker. Construct a fresh one per approved lease.
// The caller checks model revision, direct connectivity, CPU consent and at
// least MinMiB before exposing Eval. AllowMove comes from that lease only.
type Machine struct {
	AllowMove bool
	core      *core
	mask      uint8
	moved     bool
	bank      [experts]*expert
}

func static(mask uint8) bool {
	switch mask {
	case 0, all, contiguous, ^contiguous, striped, ^striped, profiled, ^profiled:
		return true
	}
	return false
}

// Beginning a trial discards the old placement and regenerates only the
// requested fixed bank. A mid-trial change is a single four-for-four swap.
// Free departing slots before populating new ones, never exceeding capacity.
func (m *Machine) place(mask uint8, reset bool) (Output, error) {
	if reset {
		if !static(mask) {
			return Output{}, errInput
		}
		m.bank = [experts]*expert{}
		m.moved = false
		if m.core == nil {
			m.core = newCore()
		}
	} else {
		if !m.AllowMove || m.moved || m.mask == mask ||
			bits.OnesCount8(mask) != 4 || bits.OnesCount8(m.mask) != 4 {
			return Output{}, errInput
		}
		m.moved = true
	}
	for i := range m.bank {
		if mask&(1<<i) == 0 {
			m.bank[i] = nil
		}
	}
	for i, e := range m.bank {
		if e == nil && mask&(1<<i) != 0 {
			m.bank[i] = newExpert(i)
		}
	}
	m.mask = mask
	return Output{Mask: mask}, nil
}

func (m *Machine) run(x []float32) Output {
	o := Output{Picks: m.core.route(x)}
	for i, p := range o.Picks {
		if e := m.bank[p.ID]; e != nil {
			y := e.run(x)
			o.Parts[i] = y[:]
		}
	}
	return o
}

// Eval consumes validated typed data. A failed operation does not change
// placement. There is no forwarding primitive or peer address in the model.
func (m *Machine) Eval(in Input) (Output, error) {
	if in.Op == begin || in.Op == move {
		if in.X != nil || in.Tokens != nil {
			return Output{}, errInput
		}
		return m.place(in.Mask, in.Op == begin)
	}
	if in.Mask != 0 {
		return Output{}, errInput
	}
	switch in.Op {
	case full, encode, shard:
		if !validPrefix(in.Tokens) || in.X != nil {
			return Output{}, errInput
		}
		if m.core == nil && in.Op == full {
			if _, err := m.place(all, true); err != nil {
				return Output{}, err
			}
		}
		if m.core == nil || (in.Op == full && m.mask != all) ||
			(in.Op == encode && m.mask != 0) || (in.Op == shard && bits.OnesCount8(m.mask) != 4) {
			return Output{}, errInput
		}
		x := m.core.encode(in.Tokens)
		if in.Op == encode {
			return Output{X: x[:]}, nil
		}
		o := m.run(x[:])
		if in.Op == shard {
			o.X = x[:]
			return o, nil
		}
		return Output{Scores: m.core.classify(reduce(x[:], o.Picks, o.Parts)), Picks: o.Picks}, nil
	case layer, partial, head:
		if m.core == nil || in.Tokens != nil {
			return Output{}, errInput
		}
		if in.Op == head {
			if !validVector(in.X, 2) {
				return Output{}, errInput
			}
			return Output{Scores: m.core.classify(in.X)}, nil
		}
		if !validVector(in.X, 1) || (in.Op == layer && m.mask != all) ||
			(in.Op == partial && bits.OnesCount8(m.mask) != 4) {
			return Output{}, errInput
		}
		o := m.run(in.X)
		if in.Op == partial {
			if o.Parts[0] == nil && o.Parts[1] == nil {
				return Output{}, errInput
			}
			return o, nil
		}
		return Output{X: reduce(in.X, o.Picks, o.Parts), Picks: o.Picks}, nil
	}
	return Output{}, errInput
}

// Predict returns one next-token ID for every successive supplied prefix,
// never feeding a prediction back in. It starts a fresh, unsplit local trial.
func Predict(call Call, tokens []int) ([]int, error) {
	if call == nil || !validPrefix(tokens) {
		return nil, errInput
	}
	if err := configure(call, begin, all); err != nil {
		return nil, err
	}
	ids := make([]int, len(tokens))
	for i := range tokens {
		out, err := call(Input{Tokens: tokens[:i+1]})
		if err != nil {
			return nil, err
		}
		if ids[i], err = next(out); err != nil {
			return nil, err
		}
	}
	return ids, nil
}

func configure(call Call, op, mask uint8) error {
	out, err := call(Input{Op: op, Mask: mask})
	if err != nil {
		return err
	}
	if out.Mask != mask {
		return errOutput
	}
	return nil
}
