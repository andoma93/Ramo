package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"reflect"
	"testing"
	"time"
)

func TestWholeQwenOptIn(t *testing.T) {
	for _, args := range [][]string{nil, {"--unknown"}, {"--allow-public-prompts", "extra"}} {
		var output bytes.Buffer
		if wholeCommand("", args, &output, io.Discard) != 2 || output.Len() != 0 {
			t.Fatal("expected an exact opt-in before opening the benchmark")
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if got, err := runWholeQwen(ctx, "", "", []wholeGroup{{Prompts: [][]uint32{{1}}, Output: 1}}); got != nil || !errors.Is(err, context.Canceled) {
		t.Fatal("pre-cancelled work must not start")
	}
}

func TestWholeQwenBounds(t *testing.T) {
	maximum := wholeGroup{Output: 32}
	for range 4 {
		prompt := make([]uint32, 64)
		prompt[63] = wholeVocab - 1
		maximum.Prompts = append(maximum.Prompts, prompt)
	}
	if validateWholeGroups([]wholeGroup{maximum, maximum, maximum}) != nil {
		t.Fatal("rejected maximum public frame")
	}
	for _, groups := range [][]wholeGroup{
		nil, {maximum, maximum, maximum, maximum}, {{}},
		{{Prompts: [][]uint32{{1}}}}, {{Prompts: [][]uint32{{1}}, Output: 33}},
		{{Prompts: make([][]uint32, 5), Output: 1}}, {{Prompts: [][]uint32{{}}, Output: 1}},
		{{Prompts: [][]uint32{make([]uint32, 65)}, Output: 1}}, {{Prompts: [][]uint32{{wholeVocab}}, Output: 1}},
	} {
		if validateWholeGroups(groups) == nil {
			t.Fatal("accepted out-of-range group")
		}
	}
}

func TestWholeQwenExchange(t *testing.T) {
	g := wholeGroup{Prompts: [][]uint32{{1, 257}, {0}}, Output: 2}
	want := []byte{16, 0, 0, 0, 2, 2, 2, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0}
	reply := []byte{41, 0, 0, 0, 1}
	for _, n := range []uint64{5 * wholeKVPerToken, 3000 * MiB, 1} {
		reply = binary.LittleEndian.AppendUint64(reply, n)
	}
	for _, id := range []uint32{5, 6, 7, 8} {
		reply = binary.LittleEndian.AppendUint32(reply, id)
	}
	var sent bytes.Buffer
	ready := make(chan struct{})
	results, _, err := wholeExchange(&sent, timedFixtureReader{bytes.NewReader(append([]byte{1}, reply...))},
		[]wholeGroup{g}, time.Now(), ready)
	if err != nil || !bytes.Equal(sent.Bytes(), want) || len(results) != 1 ||
		!reflect.DeepEqual(results[0].Tokens, [][]uint32{{5, 6}, {7, 8}}) {
		t.Fatal("incorrect private worker framing or lane order")
	}
	select {
	case <-ready:
	default:
		t.Fatal("missing startup acknowledgement")
	}
	// No partial groups may escape if a later frame fails.
	for _, mutate := range []func([]byte){
		func(b []byte) { b[0]++ },
		func(b []byte) { b[4] = 0 },
		func(b []byte) { b[5]++ },
		func(b []byte) { binary.LittleEndian.PutUint64(b[13:], wholeBudgetMiB*MiB+1) },
		func(b []byte) { binary.LittleEndian.PutUint64(b[13:], 0) },
		func(b []byte) { binary.LittleEndian.PutUint64(b[21:], 0) },
		func(b []byte) { binary.LittleEndian.PutUint64(b[21:], ^uint64(0)) },
		func(b []byte) { binary.LittleEndian.PutUint32(b[len(b)-4:], wholeVocab) },
	} {
		bad := bytes.Clone(reply)
		mutate(bad)
		all := append(append([]byte{1}, reply...), bad...)
		results, _, err := wholeExchange(io.Discard, timedFixtureReader{bytes.NewReader(all)}, []wholeGroup{g, g}, time.Now(), make(chan struct{}))
		if err == nil || results != nil {
			t.Fatal("accepted a partial or malformed generation")
		}
	}
	for _, body := range [][]byte{nil, {2}, {1, 4}, append([]byte{1}, reply[:len(reply)-1]...)} {
		if _, _, err := wholeExchange(io.Discard, bytes.NewReader(body), []wholeGroup{g}, time.Now(), make(chan struct{})); err == nil {
			t.Fatal("accepted invalid worker startup or incomplete frame")
		}
	}
}

func TestWholeQwenCapacity(t *testing.T) {
	s := wholeStats{ReserveMiB: 2048}
	if s.check(6144, true, 0, true) != nil || s.check(3072, true, wholeBudgetMiB*MiB, false) != nil ||
		s.MinHeadroomMiB != 1024 || s.HeadroomMiB != 4096 || s.ObservedPeakBytes != wholeBudgetMiB*MiB {
		t.Fatal("incorrect reserve, headroom or observed footprint")
	}
	if s.check(6143, true, 0, true) == nil || s.check(2047, true, 100, false) == nil ||
		s.check(7000, false, 0, true) == nil || s.check(7000, false, 100, false) == nil ||
		s.check(7000, true, wholeBudgetMiB*MiB+1, false) == nil {
		t.Fatal("accepted a pressure change or an over-budget worker")
	}
}

func TestWholeQwenFixturesAndPrivacy(t *testing.T) {
	orders, err := wholeFixtures()
	if err != nil || len(orders) != 2 || len(orders[0]) != 3 || len(orders[1]) != 3 {
		t.Fatal("expected two complete public orders")
	}
	sum := sha256.Sum256([]byte("[111111,2]"))
	fixture := wholeFixture{wholeGroup: wholeGroup{Prompts: [][]uint32{{1}}, Output: 2}, Hashes: []string{hex.EncodeToString(sum[:])}}
	r := wholeResult{Tokens: [][]uint32{{111111, 2}}, KVBytes: 13}
	if !wholeMatches(fixture, r) {
		t.Fatal("compact token digest mismatch")
	}
	r.Tokens[0][1]++
	if wholeMatches(fixture, r) {
		t.Fatal("accepted different tokens")
	}
	data, err := json.Marshal(wholeOrder{Groups: []wholeResult{r}, wholeStats: wholeStats{HeadroomMiB: 4096}})
	if err != nil || bytes.Contains(data, []byte("111111")) || !bytes.Contains(data, []byte(`"headroom_mib":4096`)) ||
		!bytes.Contains(data, []byte(`"kv_bytes":13`)) {
		t.Fatal("the report must contain only aggregate measurements")
	}
}

func wholeNativeInputs(t *testing.T) (string, string) {
	t.Helper()
	if os.Getenv("RAMO_TEST_WHOLE") != "1" {
		t.Skip("Set RAMO_TEST_WHOLE=1 to run the public Qwen fixture on Apple silicon.")
	}
	root, worker := os.Getenv("RAMO_TEST_CLUSTER_ROOT"), os.Getenv("RAMO_TEST_EXPERT")
	if root == "" || !validExpertHelper(worker) || exec.CommandContext(t.Context(), "/usr/bin/codesign", "--verify", "--strict", worker).Run() != nil {
		t.Fatal("Select the private RAMO_TEST_CLUSTER_ROOT and signed RAMO_TEST_EXPERT.")
	}
	return root, worker
}

func TestWholeQwenNative(t *testing.T) {
	root, worker := wholeNativeInputs(t)
	report, err := wholeBenchmark(t.Context(), root, worker)
	if err != nil {
		if errors.Is(err, errWholeMismatch) || errors.Is(err, errWholeCapacity) {
			t.Fatal(err)
		}
		t.Fatal("Native Qwen benchmark failed. Check the private model and packaged helper.")
	}
	if len(report.Orders) != 2 || report.Matched != 24 {
		t.Fatal("missing completions")
	}
	for _, order := range report.Orders {
		if !order.Released || order.ObservedPeakBytes == 0 || order.ObservedPeakBytes > wholeBudgetMiB*MiB ||
			order.HeadroomMiB < wholeBudgetMiB || order.MinHeadroomMiB < 0 || len(order.Groups) != 3 {
			t.Fatal("missing release or memory evidence")
		}
	}
	b, err := json.Marshal(report)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Println(string(b))
}

func TestWholeQwenNativeCancellation(t *testing.T) {
	root, worker := wholeNativeInputs(t)
	orders, err := wholeFixtures()
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	ready := make(chan struct{})
	done := make(chan bool, 1)
	go func() {
		select {
		case <-ctx.Done():
			done <- false
		case <-ready:
			// Give the first four-lane frame time to reach the helper.
			time.Sleep(250 * time.Millisecond)
			cancel()
			done <- true
		}
	}()
	results, stats, err := runWholeSession(ctx, root, worker, []wholeGroup{orders[0][0].wholeGroup}, ready)
	cancel()
	if !<-done || !errors.Is(err, context.Canceled) || results != nil || stats.SetupNs <= 0 || stats.CloseNs <= 0 {
		t.Fatal("expected the active worker to exit without returning a partial answer")
	}
}
