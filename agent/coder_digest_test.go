package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync/atomic"
	"testing"
	"time"
)

// Independent, sequential reference for small fixtures and reproducible pins.
func coderReference(t *testing.T, f io.ReaderAt, size int64, parts int) []string {
	t.Helper()
	if size%int64(parts) != 0 {
		t.Fatal("Uneven manifest")
	}
	step := size / int64(parts)
	out := make([]string, parts)
	for i := range out {
		h := sha256.New()
		if n, err := io.Copy(h, io.NewSectionReader(f, int64(i)*step, step)); err != nil || n != step {
			t.Fatal("Incomplete part")
		}
		out[i] = hex.EncodeToString(h.Sum(nil))
	}
	return out
}

func TestCoderInstalledDigest(t *testing.T) {
	path := os.Getenv("RAMO_TEST_CODER_MODEL")
	if path == "" {
		t.Skip("Set RAMO_TEST_CODER_MODEL to verify the installed GGUF without inference")
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal("Model unavailable")
	}
	defer f.Close()
	start := time.Now()
	h := sha256.New()
	weights := coderWeightsFor(path)
	if n, err := io.CopyBuffer(h, f, make([]byte, 1<<20)); err != nil || n != weights.size ||
		hex.EncodeToString(h.Sum(nil)) != weights.sha256 {
		t.Fatal("Whole-file digest mismatch")
	}
	t.Log("Whole file", time.Since(start))
	start = time.Now()
	ok := verifyCoderModel(t.Context(), path)
	t.Log("Parallel ranges", time.Since(start))
	if os.Getenv("RAMO_PRINT_CODER_DIGESTS") == "1" {
		for _, digest := range coderReference(t, f, weights.size, len(coderChunkDigests)) {
			t.Logf("%q,", digest)
		}
	}
	if !ok {
		t.Fatal("Pinned ranges did not verify")
	}
}

func TestCoderDigestOrderAndCoverage(t *testing.T) {
	data := make([]byte, len(coderChunkDigests)*5)
	for i := range data {
		data[i] = byte(i)
	}
	size := int64(len(data))
	pins := coderReference(t, bytes.NewReader(data), size, len(coderChunkDigests))
	verify := func(b []byte, expected []string) bool {
		return verifyCoderRanges(t.Context(), bytes.NewReader(b), size, expected)
	}
	if !verify(data, pins) || verify(data, nil) || verify(data, pins[:len(pins)-1]) || verify(data[:len(data)-1], pins) {
		t.Fatal("Wrong range boundaries")
	}
	for i := range data {
		data[i] ^= 1
		if verify(data, pins) {
			t.Fatalf("Accepted corruption at byte %d", i)
		}
		data[i] ^= 1
	}
	wrong := slices.Clone(pins)
	wrong[0], wrong[1] = wrong[1], wrong[0]
	if verify(data, wrong) {
		t.Fatal("Accepted reordered chunks")
	}
	large := make([]byte, 1<<20+1)
	boundary := coderReference(t, bytes.NewReader(large), int64(len(large)), 1)
	if !verifyCoderRanges(t.Context(), bytes.NewReader(large), int64(len(large)), boundary) {
		t.Fatal("Rejected a short final block")
	}
	large[len(large)-1]++
	if verifyCoderRanges(t.Context(), bytes.NewReader(large), int64(len(large)), boundary) {
		t.Fatal("Skipped a short final block")
	}
}

type coderReadAt func([]byte, int64) (int, error)

func (read coderReadAt) ReadAt(buf []byte, offset int64) (int, error) {
	return read(buf, offset)
}

func TestCoderDigestCancellation(t *testing.T) {
	const n = 16
	data := make([]byte, n)
	pins := coderReference(t, bytes.NewReader(data), n, n)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var reads atomic.Int32
	reader := coderReadAt(func(buf []byte, _ int64) (int, error) {
		reads.Add(1)
		cancel()
		return len(buf), nil
	})
	if verifyCoderRanges(ctx, reader, n, pins) || reads.Load() < 1 || reads.Load() > 4 {
		t.Fatal("Canceled reads must stop all workers")
	}
	reads.Store(0)
	if verifyCoderRanges(ctx, reader, n, pins) || reads.Load() != 0 {
		t.Fatal("Read after cancellation")
	}
	if verifyCoderRanges(t.Context(), coderReadAt(func([]byte, int64) (int, error) { return 0, nil }), n, pins) {
		t.Fatal("Accepted a short read")
	}
}

func TestCoderDigestMetadata(t *testing.T) {
	if runtime.GOOS != "linux" && runtime.GOOS != "darwin" {
		t.Skip("Runtime platforms only")
	}
	root := t.TempDir()
	path := filepath.Join(root, "checkpoint")
	save := func() {
		t.Helper()
		if err := os.WriteFile(path, []byte("ABCD"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	save()
	pins := coderReference(t, bytes.NewReader([]byte("ABCD")), 4, 2)
	if !verifyCoderDigest(t.Context(), path, 4, pins) || verifyCoderDigest(t.Context(), path, 2, pins) {
		t.Fatal("Incorrect file size handling")
	}
	link := filepath.Join(root, "link")
	if err := os.Symlink(path, link); err != nil {
		t.Fatal(err)
	}
	if verifyCoderDigest(t.Context(), link, 4, pins) {
		t.Fatal("Accepted a symlink")
	}
	if err := os.Chmod(path, 0660); err != nil {
		t.Fatal(err)
	}
	if verifyCoderDigest(t.Context(), path, 4, pins) {
		t.Fatal("Accepted shared write access")
	}
	if err := os.Chmod(path, 0600); err != nil {
		t.Fatal(err)
	}
	if checkCoderFile(path, 4, func(io.ReaderAt) bool {
		if err := os.Rename(path, path+".old"); err != nil {
			t.Fatal(err)
		}
		save()
		return true
	}) {
		t.Fatal("Accepted replacement during verification")
	}
	if checkCoderFile(path, 4, func(io.ReaderAt) bool {
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		time.Sleep(10 * time.Millisecond)
		if err := os.WriteFile(path, []byte("BAD!"), 0600); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(path, info.ModTime(), info.ModTime()); err != nil {
			t.Fatal(err)
		}
		return true
	}) {
		t.Fatal("Missed in-place modification with restored mtime")
	}
}
