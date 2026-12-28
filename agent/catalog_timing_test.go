package main

import (
	"bytes"
	"encoding/binary"
	"io"
	"net"
	"testing"
	"time"
)

func TestCatalogTimedFrames(t *testing.T) {
	for _, m := range shapes {
		load := append(catalogHeader(t, cacheLoad, m), byte(m.first), 0, byte(m.first), 1)
		bank, _, err := (expertBank{}).plan("catalog", load)
		if err != nil {
			t.Fatal(err)
		}
		frame := append([]byte{cacheTimedRows, 2, 1, 0}, make([]byte, 4096)...)
		if next, n, err := bank.plan("catalog", frame); err != nil || n != 1+expertTimingBytes+8192 || next != bank {
			t.Fatal("timing changed the selection or expected output shape")
		}
		for _, bad := range [][]byte{frame[:len(frame)-1], append(bytes.Clone(frame), 1),
			append([]byte{cacheTimedRows, 2, 1, 1}, frame[4:]...), append([]byte{cacheTimedRows, 2, 1, 2}, frame[4:]...)} {
			if next, n, err := bank.plan("catalog", bad); err == nil || n != 0 || next != bank {
				t.Fatal("accepted a malformed timed evaluation")
			}
		}
		for _, work := range []string{"catalog", "stage", "qwen"} {
			if _, _, err := (expertBank{}).plan(work, frame); err == nil {
				t.Fatal("accepted a timed evaluation without a catalog load")
			}
		}
	}
}

// Use memory pipes for both exchanges. The helper sees the same frame and
// sends the same rows regardless of whether the SDK requested durations.
func TestCatalogTimedExchange(t *testing.T) {
	for _, m := range shapes {
		a := &agent{}
		s := a.newSession("fixture", "test", expertMinMiB, 60)
		t.Cleanup(s.cancel)
		s.State, s.Workload, s.Trusted, s.Unlimited = "active", "catalog", true, true
		s.bank = expertBank{catalog: m.code, slots: 2, size: 2 * m.rowBytes(), width: 2048, top: m.top}
		a.out = []*session{s}
		request := append([]byte{cacheRows, 2, 1, 0}, make([]byte, 4096)...)
		reply := append([]byte{1}, bytes.Repeat([]byte{0, 0x3c}, 4096)...)
		for _, op := range []byte{cacheRows, cacheTimedRows, cacheRows} {
			frame := bytes.Clone(request)
			frame[0] = op
			_, expected, err := s.bank.plan("catalog", frame)
			if err != nil {
				t.Fatal(err)
			}
			client, server := net.Pipe()
			s.data = client
			in, out := &bytes.Buffer{}, &bytes.Buffer{}
			if err := writeExpert(out, reply); err != nil {
				t.Fatal(err)
			}
			worker := &engine{in: catalogSink{in}, out: io.NopCloser(timedFixtureReader{out}), cancel: func() {}}
			done := make(chan error, 1)
			go func() {
				defer server.Close()
				body, err := readExpert(server, 0)
				if err == nil {
					var result []byte
					result, err = a.catalogReply(&session{compute: worker}, body, expected)
					if err == nil {
						err = writeExpert(server, result)
					}
				}
				done <- err
			}()
			start := time.Now()
			result, err := a.expertCall(s, frame)
			elapsed := time.Since(start)
			client.Close()
			if e := <-done; e != nil || err != nil {
				t.Fatalf("provider error %v, requester error %v", e, err)
			}
			if raw, err := readExpert(in, 0); err != nil || !bytes.Equal(raw, request) {
				t.Fatal("timing reached the helper or changed the selected slots")
			}
			if op == cacheTimedRows {
				if len(result) != len(reply)+16 || result[0] != 1 {
					t.Fatal("missing timing envelope")
				}
				provider, socket := binary.BigEndian.Uint64(result[1:]), binary.BigEndian.Uint64(result[9:])
				if provider == 0 || provider > socket || socket > uint64(elapsed) {
					t.Fatal("invalid nested timing intervals")
				}
				result = append([]byte{1}, result[17:]...)
			}
			if !bytes.Equal(result, reply) || s.Used != 2*m.rowBytes() {
				t.Fatal("timing changed result rows or reservation")
			}
		}
	}
}

type catalogSink struct{ io.Writer }

func (catalogSink) Close() error { return nil }

// An in-memory worker can return in the same clock tick on Windows. Real
// inference takes time. Keep the positive and nested duration checks intact.
type timedFixtureReader struct{ io.Reader }

func (r timedFixtureReader) Read(p []byte) (int, error) {
	start := time.Now()
	n, err := r.Reader.Read(p)
	for n > 0 && time.Since(start) == 0 {
		time.Sleep(time.Millisecond)
	}
	return n, err
}
