package main

import (
	"errors"
	"github.com/zalando/go-keyring"
	"os"
	"testing"
	"time"
)

func TestBudgetHeadroom(t *testing.T) {
	b := budgetFor(16384, 8192, false)
	if b.LowMiB != 2457 || b.RecommendedMiB != 4300 || b.MaximumMiB != 6144 || b.ReserveMiB != 2048 {
		t.Fatal(b)
	}
	for _, b := range []memoryBudget{budgetFor(0, 0, false), budgetFor(8192, -1, false), budgetFor(8192, 900, false), budgetFor(8192, 8192, true)} {
		if b.MaximumMiB != 0 || b.LowMiB != 0 || b.RecommendedMiB != 0 {
			t.Fatal("unavailable headroom", b)
		}
	}
	if b := budgetFor(131072, 131072, false); b.MaximumMiB != maxGrantMiB {
		t.Fatal(b)
	}
	if b := budgetFor(4096, 99999, false); b.MaximumMiB != 3584 || b.AvailableMiB != 4096 {
		t.Fatal(b)
	}
	if !validTerms(maxGrantMiB, 600) || validTerms(maxGrantMiB+1, 60) {
		t.Fatal("invalid grant bound")
	}
}

func TestBudgetPauseReasons(t *testing.T) {
	for _, sample := range []struct {
		available int
		pressure  bool
		reason    string
		maximum   int
	}{
		{0, true, "unavailable", 0},
		{2048, true, "reserve", 0},
		{6144, true, "pressure", 0},
		{2049, false, "", 1},
		{6144, false, "", 4096},
	} {
		b := budgetFor(16384, sample.available, sample.pressure)
		if b.PauseReason != sample.reason || b.MaximumMiB != sample.maximum {
			t.Fatalf("unexpected budget %+v for %+v", b, sample)
		}
	}
}

func TestReservePressure(t *testing.T) {
	a := newAgent(loadRecord(generate()), "")
	a.hardware.TotalMiB = 16384
	active := a.newSession(randomID()+randomID(), "test", 2048, 60)
	a.in = active
	active.State = "active"
	for i := 0; i < 2; i++ {
		a.applyPressureLocked(2000)
	}
	if a.in == nil || a.currentBudgetLocked().MaximumMiB != 0 {
		t.Fatal("pressure grace failed")
	}
	a.applyPressureLocked(2000)
	if a.in != nil || active.ctx.Err() == nil {
		t.Fatal("did not end under pressure")
	}
	a.in = a.newSession(randomID()+randomID(), "test", 2048, 60)
	a.in.State = "active"
	a.pressureSamples = 0
	a.applyPressureLocked(500)
	if a.in != nil {
		t.Fatal("did not stop under severe pressure")
	}
}

func TestSDKIdentityIsolation(t *testing.T) {
	var saved string
	puts := 0
	read := func(serviceName, account string) (string, error) {
		if serviceName != service || account != "sdk-caller-v1" {
			t.Fatal("wrong identity slot")
		}
		if saved == "" {
			return "", keyring.ErrNotFound
		}
		return saved, nil
	}
	write := func(serviceName, account, value string) error {
		if serviceName != service || account != "sdk-caller-v1" {
			t.Fatal("wrong identity slot")
		}
		saved = value
		puts++
		return nil
	}
	first, again := sdkIdentity(read, write), sdkIdentity(read, write)
	if first == nil || again == nil || first.fingerprint != again.fingerprint || first.path != "" || puts != 1 {
		t.Fatal("identity did not persist independently")
	}
	saved = "invalid"
	if sdkIdentity(read, write) != nil || puts != 1 {
		t.Fatal("replaced unreadable credential")
	}
	if sdkIdentity(func(string, string) (string, error) { return "", errors.New("locked") }, write) != nil || puts != 1 {
		t.Fatal("ignored locked key store")
	}
}

func TestLargeGrantRoundTrip(t *testing.T) {
	if os.Getenv("RAMO_TEST_LARGE") != "1" {
		t.Skip("Set RAMO_TEST_LARGE=1 to allocate 1280 MiB on loopback.")
	}
	a, b := testAgent(t), testAgent(t)
	b.limit = 1280
	if !b.canReserveLocked(1280, "") {
		t.Fatal("not enough headroom")
	}
	id := grant(t, a, b, provide(t, b), 1280)
	a.action(command{Op: "test", Id: id})
	until := time.Now().Add(150 * time.Second)
	for time.Now().Before(until) {
		v := a.snapshot()
		if v.Outgoing == nil {
			t.Fatal("transfer ended", v.Notice)
		}
		if v.Outgoing.State == "active" {
			provider := b.snapshot().Incoming
			if v.Outgoing.Used != 0 || v.Outgoing.Progress != 100 || provider == nil || provider.Used != 0 {
				t.Fatal("release or verification failed")
			}
			t.Log(v.Outgoing.Result)
			a.action(command{Op: "close", Id: id})
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("transfer timeout")
}
