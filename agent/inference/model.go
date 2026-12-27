// Package inference implements a small deterministic CPU model for testing
// placement and transport. Its generated parameters are untrained. No model
// files, user-supplied weights, text tokenizer, GPU or network are involved.
package inference

import (
	"errors"
	"math"
)

const (
	Model    = "ramo-mini-moe-v1"
	Revision = "xorshift32-v1/ids64-ema-v1/row32x64/top2-linear-v1/fp32-noquant"
	MinMiB   = 16 // Grant threshold, not a limit on process RSS.

	vocab   = 64
	width   = 32
	hidden  = 64
	experts = 8
	maxLen  = 64
)

var (
	errInput    = errors.New("invalid mini MoE input or placement")
	errOutput   = errors.New("invalid mini MoE result")
	errMismatch = errors.New("inference disagreed with the reference")
)

type vector [width]float32
type expert struct {
	up   [hidden]vector
	down [width][hidden]float32
}
type core struct {
	embed  [vocab]vector
	dense  [width]vector
	router [experts]vector
	head   [vocab]vector
}

// Independent per-expert streams reproduce exactly the same weights on either
// side of a split without storing a second copy of the complete expert bank.
type stream uint32

func (s *stream) fill(row []float32, scale float32) {
	for i := range row {
		*s ^= *s << 13
		*s ^= *s >> 17
		*s ^= *s << 5
		row[i] = float32(int(*s>>24)-128) * scale
	}
}

func newCore() *core {
	c := new(core)
	s := stream(0x81231)
	for i := range c.embed {
		s.fill(c.embed[i][:], 1.0/128)
		s.fill(c.head[i][:], 1.0/512)
	}
	for i := range c.dense {
		s.fill(c.dense[i][:], 1.0/512)
	}
	for i := range c.router {
		s.fill(c.router[i][:], 1.0/512)
	}
	return c
}

func newExpert(id int) *expert {
	s := stream(0x1b691 * uint32(id+1))
	e := new(expert)
	for i := range e.up {
		s.fill(e.up[i][:], 1.0/512)
	}
	for i := range e.down {
		s.fill(e.down[i][:], 1.0/1024)
	}
	return e
}

// Explicit rounding on multiplications prevents fused multiply-add from
// changing routing and logits between CPU architectures.
func dot(row, x []float32) float32 {
	var sum float32
	for i, w := range row {
		sum += float32(w * x[i])
	}
	return sum
}

func squash(f float32) float32 {
	return f / (1 + max(f, -f))
}

func (c *core) encode(tokens []int) vector {
	var state, x vector
	for _, id := range tokens {
		for j, v := range c.embed[id] {
			state[j] = float32(0.25*state[j]) + float32(0.75*v)
		}
	}
	for i, row := range c.dense {
		x[i] = squash(state[i] + dot(row[:], state[:]))
	}
	return x
}

func (e *expert) run(x []float32) vector {
	var mid [hidden]float32
	var y vector
	for i, row := range e.up {
		mid[i] = max(float32(0), dot(row[:], x))
	}
	for i, row := range e.down {
		y[i] = squash(dot(row[:], mid[:]))
	}
	return y
}

type Pick struct {
	ID     int     `json:"id"`
	Weight float32 `json:"weight"`
}

// Rank by dense score with the smaller expert ID first on ties. Normalize
// positive gate scores over the two selected experts only.
func (c *core) route(x []float32) []Pick {
	var scores [experts]float32
	best, second := -1, -1
	for i, row := range c.router {
		scores[i] = dot(row[:], x)
		switch {
		case best < 0 || scores[i] > scores[best]:
			second, best = best, i
		case second < 0 || scores[i] > scores[second]:
			second = i
		}
	}
	a, b := 1+squash(scores[best]), 1+squash(scores[second])
	w := a / (a + b)
	return []Pick{{best, w}, {second, 1 - w}}
}

func (c *core) classify(x []float32) []float32 {
	scores := make([]float32, vocab)
	for i, row := range c.head {
		scores[i] = dot(row[:], x)
	}
	return scores
}

// Always accumulate in router order, including when a peer supplied slot zero.
func reduce(x []float32, picks []Pick, results [2][]float32) []float32 {
	var y vector
	copy(y[:], x)
	for k, p := range picks {
		for j, v := range results[k] {
			y[j] += float32(p.Weight * v)
		}
	}
	return y[:]
}

func validVector(x []float32, limit float32) bool {
	if len(x) != width {
		return false
	}
	for _, v := range x {
		if !(v >= -limit && v <= limit) {
			return false
		}
	}
	return true
}

func validPrefix(tokens []int) bool {
	if len(tokens) == 0 || len(tokens) > maxLen {
		return false
	}
	for _, id := range tokens {
		if id < 0 || id >= vocab {
			return false
		}
	}
	return true
}

func validPicks(p []Pick) bool {
	return len(p) == 2 && p[0].ID != p[1].ID && p[0].ID >= 0 && p[0].ID < experts &&
		p[1].ID >= 0 && p[1].ID < experts && p[0].Weight >= .5 && p[0].Weight < 1 &&
		p[1].Weight == 1-p[0].Weight
}

func next(out Output) (int, error) {
	if len(out.Scores) != vocab || !validPicks(out.Picks) {
		return 0, errOutput
	}
	winner := 0
	for i, v := range out.Scores {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return 0, errOutput
		}
		if v > out.Scores[winner] {
			winner = i
		}
	}
	return winner, nil
}
