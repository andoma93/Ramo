package scheduler

import (
	"math"
	"slices"
	"testing"
	"time"
)

func TestPlacement(t *testing.T) {
	workers := []Worker{{time.Millisecond, 16, time.Minute, true}, {2 * time.Millisecond, 128, time.Minute, false}}
	for goal, want := range map[Goal][]int{Speed: {0, 0, 0, 0}, Capacity: {1, 1, 1, 1}, Throughput: {0, 0, 1, 0}} {
		got, err := Assign(goal, workers, []int{2, 2, 2, 2}, 16)
		if err != nil || !slices.Equal(got, want) {
			t.Fatalf("%s %v %v", goal, got, err)
		}
	}
	workers[1].Unit = 990 * time.Microsecond
	for goal, want := range map[Goal]int{Speed: 0, Throughput: 1} {
		ids, err := Assign(goal, workers, []int{1}, 16)
		if err != nil || ids[0] != want {
			t.Fatal("unexpected near tie", goal, ids)
		}
	}
	workers[0].Remaining = time.Millisecond
	if got, err := Assign(Speed, workers, []int{4}, 16); err != nil || got[0] != 1 {
		t.Fatal("expired worker used")
	}
	workers[1].BudgetMiB = 15
	if _, err := Assign(Speed, workers, []int{2}, 16); err == nil {
		t.Fatal("quota ignored")
	}
	workers = []Worker{{time.Millisecond, 16, 6 * time.Millisecond, true}}
	if _, err := Assign(Throughput, workers, []int{2, 2}, 16); err == nil {
		t.Fatal("queue time ignored")
	}
	if _, err := Assign("guess", workers, []int{1}, 16); err == nil {
		t.Fatal("unknown goal accepted")
	}
}

func TestStorage(t *testing.T) {
	const mib = 1 << 20
	a := Store{100 * mib, 80 * mib, 100, 1, 2, time.Minute}
	b := Store{64 * mib, 0, 55, 2, 3, time.Minute}
	for goal, want := range map[Goal]int{Speed: 0, Capacity: 1, Throughput: 1} {
		i, err := Place(goal, []Store{a, b}, mib, mib/4)
		if err != nil || i != want {
			t.Fatal(goal, i, err)
		}
	}
	if i, err := Place(Speed, []Store{a, b}, 21*mib, mib/4); err != nil || i != 1 {
		t.Fatal("overfilled grant")
	}
	if _, err := Place(Speed, []Store{a, b}, 70*mib, mib/4); err == nil {
		t.Fatal("split block across grants")
	}
	a.MiBPerSec = math.NaN()
	b.Remaining = time.Millisecond
	if _, err := Place(Capacity, []Store{a, b}, mib, mib/4); err == nil {
		t.Fatal("stale or invalid route")
	}
}

func TestMultiGiBPlacement(t *testing.T) {
	stores := []Store{{Limit: 2 << 30, MiBPerSec: 100, Remaining: time.Minute}, {Limit: 8 << 30, Used: 1 << 30, MiBPerSec: 100, Remaining: time.Minute}}
	i, err := Place(Capacity, stores, 3<<30, 256<<10)
	if err != nil || i != 1 {
		t.Fatal("could not select large storage", i, err)
	}
	if _, err := Place(Capacity, stores, (MaxGrantMiB<<20)+1, 256<<10); err == nil {
		t.Fatal("over-limit placement")
	}
}
