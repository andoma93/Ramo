package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"testing"
	"time"
)

// Only the provider generates. The requester verifies the bytes that actually
// crossed the loopback TLS connection against the bundled public answers.
func TestWholePairNativeRoundTrip(t *testing.T) {
	if os.Getenv("RAMO_TEST_WHOLE_ROUNDTRIP") != "1" {
		t.Skip("Set RAMO_TEST_WHOLE_ROUNDTRIP=1 to run the public Qwen loopback orders.")
	}
	selected := os.Getenv("RAMO_TEST_WHOLE_ORDER")
	if selected != "" && selected != "0" && selected != "1" {
		t.Fatal("Select RAMO_TEST_WHOLE_ORDER=0 or 1, or leave it unset for both.")
	}
	orders, err := wholeFixtures()
	if err != nil {
		t.Fatal("Invalid public fixtures.")
	}
	prefixes, err := wholePrefixes(wholePrefixData)
	if err != nil {
		t.Fatal("Invalid public prefix table.")
	}
	for order, fixtures := range orders {
		if selected != "" && selected != strconv.Itoa(order) {
			continue
		}
		t.Run(strconv.Itoa(order), func(t *testing.T) {
			a, b, id := loopbackCatalogGrant(t, shapes[1], true)
			var report struct {
				wholeOrder
				PhaseNs [5]int64   `json:"phase_ns"`
				Metric  linkMetric `json:"metric"`
				Matched int        `json:"matched"`
			}
			report.Order = order
			checkUsage := func(used int) *sessionView {
				t.Helper()
				out, in := a.snapshot().Outgoing, b.snapshot().Incoming
				if out == nil || in == nil || out.Id != id || out.State != "active" || in.State != "active" ||
					out.Mib != wholeBudgetMiB || in.Mib != wholeBudgetMiB || out.Used != used || in.Used != used {
					t.Fatal("Unexpected whole request reservation.")
				}
				return out
			}
			checkUsage(0)
			start := time.Now()
			for phase, size := range [...]int{1, 545, 545, 545, 57} {
				q := query{command: command{Op: "expert", Id: id}, Data: wholeRequest(t, byte(order), byte(phase))}
				before := time.Now()
				body := invoke(t, a, q).Data
				report.PhaseNs[phase] = time.Since(before).Nanoseconds()
				if len(body) != size || body[0] != 1 {
					t.Fatalf("Invalid reply at phase %d.", phase)
				}
				used := wholeBudgetMiB * MiB
				if phase == 4 {
					used = 0
				}
				out := checkUsage(used)
				if len(out.Metrics) != 1 {
					t.Fatal("Expected a single measured loopback route.")
				}
				m := out.Metrics[0]
				if !m.Selected || m.Link != "test" || m.Link != out.Route || m.RTTMS <= 0 ||
					m.P95MS < m.RTTMS || m.Speed <= 0 || m.Samples != 21 || phase > 0 && m != report.Metric {
					t.Fatal("Invalid loopback route measurements.")
				}
				report.Metric = m
				u64 := binary.BigEndian.Uint64
				switch phase {
				case 0:
					if in := b.snapshot().Incoming; in == nil || !in.WholeJob || !in.Automatic || !in.Trusted {
						t.Fatal("Missing automatic trusted benchmark on the provider.")
					}
				case 4:
					report.wholeStats = wholeStats{
						VerifyNs: int64(u64(body[1:])), SetupNs: int64(u64(body[9:])), CloseNs: int64(u64(body[17:])),
						ReserveMiB: int(u64(body[25:])), HeadroomMiB: int(u64(body[33:])),
						MinHeadroomMiB: int(u64(body[41:])), ObservedPeakBytes: u64(body[49:]),
					}
					if report.VerifyNs <= 0 || report.SetupNs <= 0 || report.CloseNs <= 0 ||
						report.VerifyNs > report.PhaseNs[0]-report.SetupNs || report.ReserveMiB < 2048 ||
						report.HeadroomMiB < wholeBudgetMiB || report.MinHeadroomMiB < 0 ||
						report.MinHeadroomMiB > report.HeadroomMiB || report.ObservedPeakBytes == 0 ||
						report.ObservedPeakBytes > wholeBudgetMiB*MiB {
						t.Fatal("Invalid provider session metrics.")
					}
				default:
					f := fixtures[phase-1]
					r := wholeResult{FirstTokenNs: u64(body[1:]), ElapsedNs: u64(body[9:]),
						KVBytes: u64(body[17:]), PeakBytes: u64(body[25:])}
					body = body[33:]
					var kv uint64
					for _, prompt := range f.Prompts {
						kv += uint64(len(prompt)+f.Output-1) * wholeKVPerToken
						row := make([]uint32, f.Output)
						for i := range row {
							row[i] = binary.BigEndian.Uint32(body)
							body = body[4:]
						}
						r.Tokens = append(r.Tokens, row)
					}
					if !wholeMatches(f, r) || r.KVBytes != kv || r.PeakBytes < kv || r.PeakBytes > wholeBudgetMiB*MiB ||
						r.FirstTokenNs == 0 || r.FirstTokenNs > r.ElapsedNs || r.ElapsedNs > uint64(report.PhaseNs[phase]) {
						t.Fatalf("Invalid public answers or metrics at phase %d.", phase)
					}
					// The native worker's verified answers independently
					// check each diagnostic prefix against the original model.
					for lane, ids := range r.Tokens {
						for i, digest := range prefixes[order][phase-1][lane] {
							if !wholeLaneMatches(ids[:i+1], i+1, digest) {
								t.Fatalf("Invalid prefix at group %d, lane %d, position %d.", phase, lane+1, i+1)
							}
						}
					}
					report.Matched += len(r.Tokens)
					r.Tokens = nil
					report.Groups = append(report.Groups, r)
				}
			}
			invoke(t, a, query{command: command{Op: "close", Id: id}})
			waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
			report.SessionNs = time.Since(start).Nanoseconds()
			if a.snapshot().Outgoing != nil || report.Matched != 12 {
				t.Fatal("Incomplete loopback order or grant release.")
			}
			if v := b.snapshot(); len(v.Known) != 1 || v.Known[0].Access == nil || !v.Known[0].Access.Trusted {
				t.Fatal("Releasing a benchmark lost the saved trust decision.")
			}
			report.Released = true
			data, err := json.Marshal(report)
			if err != nil {
				t.Fatal("Invalid loopback report.")
			}
			fmt.Println(string(data))
		})
	}
}
