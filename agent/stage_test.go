package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"testing"
	"time"
)

func stageActivation(rows, offset int) []byte {
	body := make([]byte, 4+4096*rows)
	body[0], body[1] = 6, byte(rows)
	binary.BigEndian.PutUint16(body[2:4], uint16(offset))
	return body
}

func TestStageBank(t *testing.T) {
	var empty expertBank
	reject := func(b expertBank, work string, bodies ...[]byte) {
		t.Helper()
		for _, data := range bodies {
			after, _, err := b.plan(work, data)
			if err == nil || after != b {
				t.Fatal("invalid transition accepted or changed state")
			}
		}
	}
	part := make([]byte, 1+chunk)
	part[0] = 2
	one := stageActivation(1, 0)
	reject(empty, "stage", nil, []byte{5}, []byte{5, 0}, []byte{5, 5}, []byte{5, 1, 1},
		[]byte{1, 1}, []byte{1, 2}, part, one, []byte{4})
	reject(empty, "qwen", []byte{5, 1}, one)
	reject(empty, "moe", []byte{5, 1}, one)
	qwen, _, _ := empty.plan("qwen", []byte{1, 2})
	reject(qwen, "stage", part)
	qwen.remaining = 0
	reject(qwen, "qwen", one)
	reject(qwen, "stage", []byte{4})

	// Advance both endpoints' shared state machine without allocating weights.
	a := newAgent(loadRecord(generate()), "")
	for i, quota := range []int{448, 768, 1120, 1440} {
		layers := i + 1
		s := a.newSession("peer", "test", quota-1, 120)
		defer s.cancel()
		s.State, s.Workload = "active", "stage"
		a.out = []*session{s}
		init := []byte{5, byte(layers)}
		if _, _, err := a.planExpert(s, init); !errors.Is(err, errWorkload) {
			t.Fatal("accepted weights without the KV margin")
		}
		s.Mib++
		bank, n, err := a.planExpert(s, init)
		if err != nil || n != 1 || bank.layers != layers || bank.size != layers*350511616 ||
			bank.remaining != bank.size || bank.minimumMiB() != quota {
			t.Fatal("wrong stage reservation")
		}
		reject(bank, "stage", part[:chunk], init, one, []byte{4})
		reject(bank, "qwen", part)
		for bank.remaining > 0 {
			count := min(chunk, bank.remaining)
			if count < chunk {
				reject(bank, "stage", part[:count], part[:count+2])
			}
			want := bank.remaining - count
			bank, n, err = bank.plan("stage", part[:1+count])
			if err != nil || n != 1 || bank.remaining != want {
				t.Fatal("stage upload did not consume the exact next chunk")
			}
		}
		reject(bank, "stage", part, init, []byte{3, 1}, []byte{4, 1}, []byte{6, 1, 0}, one[:len(one)-1],
			append(one, 0), stageActivation(0, 0), stageActivation(33, 0), stageActivation(1, 1))
		reject(bank, "qwen", []byte{4}, one)
		full := stageActivation(32, 0)
		for pos := 0; pos < 4096; pos += 32 {
			binary.BigEndian.PutUint16(full[2:4], uint16(pos))
			bank, n, err = bank.plan("stage", full)
			if err != nil || bank.nextOffset != pos+32 || n != 1+32*4096 {
				t.Fatal("wrong stage position or activation shape")
			}
		}
		reject(bank, "stage", stageActivation(1, 4096), stageActivation(1, 65535))
		bank, n, err = bank.plan("stage", one)
		if err != nil || n != 4097 || bank.nextOffset != 1 {
			t.Fatal("offset zero did not reset the stage")
		}
		reject(bank, "stage", stageActivation(1, 2))
		bank, n, err = bank.plan("stage", []byte{4})
		if err != nil || n != 1 || bank != empty {
			t.Fatal("release retained a stage or KV position")
		}
	}
}

func TestStageConsent(t *testing.T) {
	c := expertCommand("allow", "")
	c.Workload, c.Mib = "stage", 448
	if !c.permits("stage", false, 448) || c.permits("stage", true, 448) ||
		c.permits("stage", false, 447) || c.permits("qwen", false, 448) {
		t.Fatal("stage consent did not restrict purpose or quota")
	}
	s := session{sessionView: sessionView{Workload: "stage", Mib: 448, Seconds: 120}}
	p := s.terms("request")
	if !p.validWorkload() || p.Revision != "qwen3-stage-q4-v1" {
		t.Fatal("incorrect stage revision")
	}
	for i := range 3 {
		req, allow := p, c
		*[]*bool{&req.Model, &req.Cpu, &req.Gpu}[i] = false
		*[]*bool{&allow.Model, &allow.Cpu, &allow.Gpu}[i] = false
		if req.validWorkload() || allow.permits("stage", false, 448) {
			t.Fatal("missing explicit permission")
		}
	}
	p.Revision = revision("qwen")
	if p.validWorkload() {
		t.Fatal("accepted an expert-only revision")
	}
	for _, work := range []string{"qwen", "stage"} {
		c.Workload = work
		owner, pin := policyWithGrant(t, c)
		a := newAgent(owner, "")
		a.offer, a.enabled["test"] = true, true
		req := a.newSession(pin, "test", 448, 120)
		defer req.cancel()
		for _, target := range []string{"qwen", "stage"} {
			req.Workload = target
			grant, ok := a.savedApprovalLocked(req)
			if ok != (work == target) || ok && !grant.permits(target, false, 448) {
				t.Fatal("saved access crossed a workload boundary")
			}
		}
	}
}

func TestStageUploadGuard(t *testing.T) {
	part := make([]byte, 1+chunk)
	part[0] = 2
	for _, reason := range []string{"init", "interval", "bytes", "last", "blocked"} {
		t.Run(reason, func(t *testing.T) {
			a := newAgent(loadRecord(generate()), "")
			a.offer, a.enabled["test"], a.limit = true, true, 448
			s := a.newSession("peer", "test", 448, 120)
			s.State, s.Workload, a.in = "active", "stage", s
			s.uploadCheck = time.Now().Add(time.Second)
			s.bank = expertBank{size: stageLayerBytes, layers: 1, remaining: stageLayerBytes - 32*MiB}
			data := part
			a.pressureSamples = 1
			switch reason {
			case "init":
				s.bank, data = expertBank{}, []byte{5, 1}
			case "interval":
				s.bank.remaining, s.uploadCheck = stageLayerBytes-chunk, time.Time{}
			case "last":
				s.bank.remaining = stageLayerBytes % chunk
				data = part[:1+s.bank.remaining]
			case "blocked":
				a.pressureSamples, a.known[s.Fingerprint] = 0, true
			}
			if _, _, err := a.planExpert(s, data); !errors.Is(err, errUnavailable) || a.in != nil || s.ctx.Err() == nil {
				t.Fatal("provider continued a disallowed upload")
			}
		})
	}
}

func TestStageSDK(t *testing.T) {
	a, b, id := mlxGrant(t, "normal", "stage", 448)
	if !expertSupported {
		return
	}
	probe := query{command: command{Op: "probeStage", Id: id}}
	if len(a.snapshot().Outgoing.Metrics) != 0 {
		t.Fatal("measured the data channel before the SDK opted in")
	}
	invalid := probe
	invalid.Data = []byte{5, 1}
	if !errors.Is(a.handle(t.Context(), invalid, &reply{}), errWorkload) || len(a.snapshot().Outgoing.Metrics) != 0 {
		t.Fatal("probe accepted a stage packet")
	}
	var selected linkMetric
	for i := range 2 {
		if len(invoke(t, a, probe).Data) != 0 {
			t.Fatal("probe exposed payload bytes")
		}
		out := a.snapshot().Outgoing
		if out.Used != 0 || b.snapshot().Incoming.Used != 0 || len(out.Metrics) != 1 {
			t.Fatal("probe reserved or transferred a stage")
		}
		m := out.Metrics[0]
		if !m.Selected || m.Link != out.Route || m.RTTMS <= 0 || m.P95MS < m.RTTMS || m.Speed <= 0 ||
			m.Samples != 21 || i == 1 && m != selected {
			t.Fatal("expected one stable measured route")
		}
		selected = m
	}
	q := query{command: command{Op: "expert", Id: id}}
	send := func(body []byte) []byte {
		t.Helper()
		q.Data = body
		return invoke(t, a, q).Data
	}
	if !bytes.Equal(send([]byte{5, 1}), []byte{1}) || a.snapshot().Outgoing.Used != stageLayerBytes ||
		b.snapshot().Incoming.Used != stageLayerBytes {
		t.Fatal("wrong reserved bytes on the active lease")
	}
	if !errors.Is(a.handle(t.Context(), probe, &reply{}), errWorkload) {
		t.Fatal("probe ran during a stage upload")
	}
	for _, op := range []string{"allocate", "predict", "benchmark"} {
		if err := a.handle(t.Context(), query{command: command{Op: op, Id: id}}, &reply{}); !errors.Is(err, errWorkload) {
			t.Fatal("stage exposed another workload")
		}
	}
	// Exercise all chunks over TLS and the supervised fixture pipes. The
	// fixture discards synthetic weight data and echoes activation payloads.
	part := make([]byte, chunk+1)
	part[0] = 2
	for left := stageLayerBytes; left > 0; left -= chunk {
		if !bytes.Equal(send(part[:min(left, chunk)+1]), []byte{1}) {
			t.Fatal("upload was not acknowledged")
		}
	}
	for _, frame := range [][]byte{stageActivation(32, 0), stageActivation(1, 32), stageActivation(2, 0)} {
		frame[4], frame[len(frame)-1] = 1, 3
		reply := send(frame)
		if len(reply) != len(frame)-3 || reply[0] != 1 || !bytes.Equal(reply[1:], frame[4:]) {
			t.Fatal("stage returned incorrect BF16 tensor")
		}
	}
	if !bytes.Equal(send([]byte{4}), []byte{1}) || a.snapshot().Outgoing.Used != 0 || b.snapshot().Incoming.Used != 0 {
		t.Fatal("stage release mismatch")
	}
	q.Data = []byte{1, 2}
	if err := a.handle(t.Context(), q, &reply{}); !errors.Is(err, errUnavailable) {
		t.Fatal("a stage lease accepted an expert-only bank")
	}
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
}

func TestStageProbeScope(t *testing.T) {
	a := newAgent(loadRecord(generate()), "")
	s := a.newSession("peer", "test", 448, 120)
	defer s.cancel()
	a.out = []*session{s}
	q := query{command: command{Op: "probeStage", Id: s.Id}}
	s.Workload, s.State = "stage", "waiting"
	if !errors.Is(a.handle(t.Context(), q, &reply{}), errUnavailable) {
		t.Fatal("probe preceded approval")
	}
	s.State = "active"
	for _, work := range []string{"", "blocks", "moe", "qwen"} {
		s.Workload = work
		if !errors.Is(a.handle(t.Context(), q, &reply{}), errWorkload) || s.attached {
			t.Fatal("another workload opened a stage connection")
		}
	}
	s.Workload = "stage"
	if !errors.Is(a.handle(t.Context(), q, &reply{}), errUnavailable) || len(a.out) != 0 || s.ctx.Err() == nil {
		t.Fatal("failed probe left a usable lease")
	}
}
