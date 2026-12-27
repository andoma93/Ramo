//go:build darwin && cgo

package hardware

import "testing"

func TestOlderKernelMemoryPrefix(t *testing.T) {
	// Revision 1 returns 38 words. The macOS 27 SDK has 104.
	for _, words := range []uint32{35, 38} {
		got := vmHeadroom(words, 16384, 15000, 380000, 419000)
		if mib(got) != 6171 {
			t.Fatalf("valid %d-word response yielded %d MiB", words, mib(got))
		}
	}
	if got := vmHeadroom(38, 4096, 8, 24, 16); got != 24*4096 {
		t.Fatal("inactive pages were not bounded by the file cache")
	}
	for _, words := range []uint32{0, 34, ^uint32(0)} {
		if vmHeadroom(words, 16384, 4096, 16384, 65536) != 0 {
			t.Fatalf("accepted invalid %d-word response", words)
		}
	}
}
