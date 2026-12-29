package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net"
	"strings"
	"testing"
)

func TestWholePrefixes(t *testing.T) {
	orders, err := wholePrefixes(wholePrefixData)
	if err != nil {
		t.Fatal("Missing or invalid public prefix table.")
	}
	for i, order := range orders {
		for j, group := range order {
			for k, lane := range group {
				if len(lane) != 31 {
					t.Fatalf("Incomplete public prefixes at %d/%d/%d", i, j, k)
				}
			}
		}
	}
	for _, mutate := range []func([][][][]string){
		func(o [][][][]string) { o[0] = o[0][:2] },
		func(o [][][][]string) { o[0][0] = append(o[0][0], o[0][0][0]) },
		func(o [][][][]string) { o[0][0][0] = o[0][0][0][:30] },
		func(o [][][][]string) { o[1][2][3][30] = strings.Repeat("x", 64) },
		func(o [][][][]string) { o[1][2][3][30] = "" },
	} {
		table, _ := wholePrefixes(wholePrefixData)
		mutate(table)
		raw, err := json.Marshal(table)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := wholePrefixes(raw); err == nil {
			t.Fatal("Accepted invalid public prefixes.")
		}
	}
}

func TestWholeFirstMismatch(t *testing.T) {
	ids := make([]uint32, 32)
	var digests []string
	for i := range ids {
		ids[i] = uint32(i + 1)
		raw, err := json.Marshal(ids[:i+1])
		if err != nil {
			t.Fatal(err)
		}
		digests = append(digests, fmt.Sprintf("%x", sha256.Sum256(raw)))
	}
	check := func(row []uint32, expected wholePosition) {
		t.Helper()
		if at := firstWholeMismatch(row, digests[:31], digests[31]); at != expected {
			t.Fatalf("Expected position %d, received %d", expected, at)
		}
	}
	check(ids, 0)
	check(ids[:31], 0)
	for i := range ids {
		bad := append([]uint32(nil), ids...)
		bad[i], bad[31] = 0, 0
		check(bad, wholePosition(i+1))
	}
}

func TestWholeMismatchWire(t *testing.T) {
	for _, raw := range []string{"0", "-1", "null", "1.5", "33", "300", `"1"`} {
		p := packet{}
		if strictJSON([]byte(`{"op":"closed","qwenFailure":1,"qwenMismatchAt":`+raw+`}`), &p) == nil {
			t.Fatal("Accepted an invalid position", raw)
		}
	}
	for _, trial := range []struct {
		packet packet
		valid  bool
	}{
		{packet{Op: "closed"}, true},
		{packet{Op: "closed", QwenFailure: 1}, true},
		{packet{Op: "closed", QwenFailure: 1, QwenMismatchAt: 1}, true},
		{packet{Op: "closed", QwenFailure: 34, QwenMismatchAt: 32}, true},
		{packet{Op: "closed", QwenFailure: 35, QwenMismatchAt: 1}, false},
		{packet{Op: "closed", QwenFailure: 6, QwenMismatchAt: 1}, false},
		{packet{Op: "closed", QwenMismatchAt: 2}, false},
		{packet{Op: "closed", QwenFailure: 37, QwenMismatchAt: 1}, false},
		{packet{Op: "ping", QwenFailure: 1, QwenMismatchAt: 1}, false},
	} {
		body, err := json.Marshal(trial.packet)
		if err != nil {
			t.Fatal(err)
		}
		if trial.packet.QwenMismatchAt == 0 && strings.Contains(string(body), "qwenMismatchAt") {
			t.Fatal("Extended a legacy close.")
		}
		c, d := net.Pipe()
		go func() {
			defer d.Close()
			d.Write(append(binary.BigEndian.AppendUint16(nil, uint16(len(body))), body...))
		}()
		p, err := receive(c)
		c.Close()
		if (err == nil) != trial.valid || trial.valid && p != trial.packet {
			t.Fatal("Unexpected failure frame result", trial.packet)
		}
	}
}

func TestWholeMismatchScope(t *testing.T) {
	a, s, _, _ := wholeControlPair(t)
	s.wholePending = 2
	p := packet{Op: "closed", Id: s.wire, QwenFailure: 27, QwenMismatchAt: 32}
	if notice := a.wholeCloseNoticeLocked(s, p); !strings.Contains(notice, "(A10) differed from the public reference at token 32") || len(notice) > 155 {
		t.Fatal("Missing public position.", notice)
	}
	for _, mutate := range []func(*packet){
		func(p *packet) { p.QwenFailure = 29 },
		func(p *packet) { p.QwenFailure = 30 },
		func(p *packet) { p.QwenMismatchAt = 33 },
		func(p *packet) { p.QwenFailure = 21 },
		func(p *packet) { p.Id = randomID() },
		func(p *packet) { p.Run = "unexpected" },
	} {
		bad := p
		mutate(&bad)
		if a.wholeCloseNoticeLocked(s, bad) != "" {
			t.Fatal("Accepted a position outside this grant or group.")
		}
	}
}
