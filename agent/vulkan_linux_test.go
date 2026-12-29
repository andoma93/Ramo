package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/modelstore"
)

// Optional real hardware regression. Use the directory containing the Linux
// release executables, a locally installed model and a private reference
// transcript (little-endian length-prefixed helper input and reply files).
// No discovery, downloads or installed identity are used.
func TestVulkanOfflineSuffix(t *testing.T) {
	dir, root := os.Getenv("RAMO_TEST_VULKAN_DIR"), os.Getenv("RAMO_TEST_CLUSTER_ROOT")
	trace, expected := os.Getenv("RAMO_TEST_VULKAN_TRACE"), os.Getenv("RAMO_TEST_VULKAN_EXPECTED")
	if dir == "" || root == "" || trace == "" || expected == "" {
		t.Skip("Select the local Vulkan release, model and reference files.")
	}
	for _, path := range []string{dir, root, trace, expected} {
		if !filepath.IsAbs(path) {
			t.Fatal("Expected absolute paths for local test inputs.")
		}
	}
	open := func(path string) *os.File {
		file, err := os.Open(path)
		if err != nil {
			t.Fatal("Could not open reference transcript.")
		}
		t.Cleanup(func() { file.Close() })
		return file
	}
	input, output := open(trace), open(expected)
	frame := func(f *os.File, n uint32) []byte {
		t.Helper()
		var size uint32
		if binary.Read(f, binary.LittleEndian, &size) != nil || size != n {
			t.Fatal("Incorrect reference frame size.")
		}
		value := make([]byte, n)
		if _, err := io.ReadFull(f, value); err != nil {
			t.Fatal("Truncated reference transcript.")
		}
		return value
	}
	m := largeModels[vulkanModelCode]
	init := frame(input, 7)
	skip := binary.LittleEndian.Uint16(init[5:])
	if !bytes.Equal(init[:5], []byte{vulkanModelCode, vulkanSplit, m.layers, 0, 2}) || skip == 0 || skip >= maxPrompt || frame(output, 1)[0] != 1 {
		t.Fatal("Expected one DeepSeek suffix with an explicit prompt length.")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 12*time.Minute)
	defer cancel()
	files := offlineCatalogStore{modelstore.New(root)}
	start := time.Now()
	if _, err := files.Prepare(ctx, m.id, false, nil); err != nil {
		t.Fatal("Offline model verification failed.")
	}
	t.Logf("Verified checkpoint in %s", time.Since(start))
	a, b, r := newVulkanPair(t, filepath.Join(dir, "ramo-agent"), files)
	s, problem := a.largeSession(ctx, []route{r})
	if s == nil {
		t.Fatal(problem)
	}
	check := func(request, expected []byte) {
		t.Helper()
		got, err := a.expertCall(s, request)
		if err != nil || !bytes.Equal(got, expected) {
			t.Fatal("Vulkan operation failed or returned an unexpected reply.")
		}
	}
	check(m.header(0, 0, 0), []byte{1, 1})
	awaitCatalog(t, b, m.id, "ready")
	check(m.header(0, 0, 0), []byte{1, vulkanReadyStatus})
	check(m.header(1, vulkanSplit, skip), []byte{1})
	start = time.Now()
	info, err := input.Stat()
	if err != nil || info.Size() <= 11 || (info.Size()-11)%(stageRowBytes+4) != 0 {
		t.Fatal("Incorrect transcript length.")
	}
	rows := (info.Size() - 11) / (stageRowBytes + 4)
	if rows <= int64(skip) || rows > int64(skip)+maxAnswer {
		t.Fatal("Incorrect transcript row count.")
	}
	for index := uint16(0); index < uint16(rows); index++ {
		check(append(m.header(2, vulkanSplit, index), frame(input, stageRowBytes)...), frame(output, 5))
		t.Logf("Matched position %d on loopback", index)
	}
	if n, err := output.Read(make([]byte, 1)); n != 0 || err != io.EOF {
		t.Fatal("Extra replies in reference transcript.")
	}
	t.Logf("Matched %d suffix rows in %s", rows, time.Since(start))
	b.action(catalogToggle(b.me, m.id, false))
	waitFor(t, a, func(v screen) bool { return len(v.Outgoings) == 0 })
}
