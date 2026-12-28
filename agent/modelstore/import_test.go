package modelstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func offlineImport(t *testing.T) (*Store, string) {
	t.Helper()
	source := t.TempDir()
	s, _ := fixture(t, filepath.Join(t.TempDir(), "cache"))
	s.client.Transport = roundTrip(func(*http.Request) (*http.Response, error) {
		t.Fatal("offline import attempted a network request")
		return nil, errTransfer
	})
	for _, f := range s.models[0].Files {
		path := filepath.Join(source, f.Name)
		if err := os.WriteFile(path, []byte(f.Name), 0644); err != nil {
			t.Fatal(err)
		}
		if runtime.GOOS != "windows" {
			if err := os.Chmod(path, 0644); err != nil {
				t.Fatal(err)
			}
		}
	}
	return s, source
}

func TestImportPrivateIndependentCopy(t *testing.T) {
	s, source := offlineImport(t)
	ctx := t.Context()
	if err := os.WriteFile(filepath.Join(source, "unrelated.py"), []byte("ignored"), 0644); err != nil {
		t.Fatal(err)
	}
	var last int64
	path, err := s.Import(ctx, fixtureID, source, func(done, total int64) {
		if done < last || done > total || total != s.models[0].size() {
			t.Fatal("unexpected progress")
		}
		last = done
	})
	if err != nil || path != filepath.Join(s.root, fixtureID) || last != s.models[0].size() {
		t.Fatal("model import", err)
	}
	if _, err := os.Lstat(filepath.Join(path, "unrelated.py")); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("extra file imported")
	}
	for _, file := range s.models[0].Files {
		src, err := os.Lstat(filepath.Join(source, file.Name))
		if err != nil {
			t.Fatal(err)
		}
		dst, err := os.Lstat(filepath.Join(path, file.Name))
		if err != nil || !private(dst) || os.SameFile(src, dst) {
			t.Fatal("expected a separate private copy", err)
		}
		if runtime.GOOS != "windows" && src.Mode().Perm() != 0644 {
			t.Fatal("source permissions changed")
		}
		f, err := s.OpenVerified(ctx, fixtureID, file.Name)
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(f)
		f.Close()
		if err != nil || string(data) != file.Name {
			t.Fatal("wrong asset", err)
		}
	}
	// A second import reuses verified files, so only missing bytes need space.
	if err := os.Remove(filepath.Join(source, "config.json")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(path, "model.safetensors"), []byte("bad"), 0600); err != nil {
		t.Fatal(err)
	}
	s.free = func(string) (int64, error) { return reserve + s.models[0].Files[1].Size, nil }
	if got, err := s.Import(ctx, fixtureID, source, nil); err != nil || got != path {
		t.Fatal("cache reuse", err)
	}
	if err := s.Remove(fixtureID); err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(filepath.Join(source, "model.safetensors")); err != nil || string(data) != "model.safetensors" {
		t.Fatal("source changed", err)
	}
}

func TestImportRejectsDamagedOrUnavailableFiles(t *testing.T) {
	s, source := offlineImport(t)
	ctx := t.Context()
	dest := filepath.Join(s.root, fixtureID)
	input := filepath.Join(source, "model.safetensors")
	fail := func(want error) {
		t.Helper()
		if path, err := s.Import(ctx, fixtureID, source, nil); path != "" || !errors.Is(err, want) {
			t.Fatalf("expected %v, got %v", want, err)
		}
		if f, err := s.OpenVerified(ctx, fixtureID, "config.json"); f != nil || err == nil {
			t.Fatal("partial model published")
		}
		for _, name := range []string{"model.safetensors", partial} {
			if _, err := os.Lstat(filepath.Join(dest, name)); !errors.Is(err, os.ErrNotExist) {
				t.Fatal("unexpected partial file", name)
			}
		}
	}
	s.free = func(string) (int64, error) { return reserve + s.models[0].size() - 1, nil }
	fail(errSpace)
	s.free = availableForTest
	for _, data := range []string{"short", "model.safetensors!", "model.safetensorX"} {
		if err := os.WriteFile(input, []byte(data), 0644); err != nil {
			t.Fatal(err)
		}
		fail(errInvalid)
		if got, err := os.ReadFile(input); err != nil || string(got) != data {
			t.Fatal("invalid source modified", err)
		}
	}
	if err := os.Remove(input); err != nil {
		t.Fatal(err)
	}
	fail(os.ErrNotExist)
}

func availableForTest(string) (int64, error) { return reserve + (32 << 20), nil }

func TestImportCancelledMidShard(t *testing.T) {
	s, source := offlineImport(t)
	contents := bytes.Repeat([]byte{7}, 9<<20)
	shard := &s.models[0].Files[1]
	digest := sha256.Sum256(contents)
	shard.Size, shard.SHA256 = int64(len(contents)), hex.EncodeToString(digest[:])
	if err := os.WriteFile(filepath.Join(source, shard.Name), contents, 0644); err != nil {
		t.Fatal(err)
	}
	s.free = availableForTest
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	path, err := s.Import(ctx, fixtureID, source, func(done, total int64) {
		if done > 8<<20 && done < total {
			cancel()
		}
	})
	if path != "" || !errors.Is(err, context.Canceled) {
		t.Fatal("cancelled copy published", err)
	}
	entries, err := os.ReadDir(filepath.Join(s.root, fixtureID))
	if err != nil || len(entries) != 1 || entries[0].Name() != "config.json" {
		t.Fatal("expected only the first verified file", err)
	}
	if _, err := s.Import(t.Context(), fixtureID, source, nil); err != nil {
		t.Fatal("offline retry", err)
	}
}

func TestImportRejectsLinksAndOverlappingFolders(t *testing.T) {
	s, source := offlineImport(t)
	reject := func(folder string) {
		t.Helper()
		if path, err := s.Import(t.Context(), fixtureID, folder, nil); err == nil || path != "" {
			t.Fatal("unsafe import accepted")
		}
	}
	reject(".")
	reject(filepath.Dir(s.root))
	link := filepath.Join(source, "model.safetensors")
	other := filepath.Join(t.TempDir(), "outside")
	if err := os.Rename(link, other); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(other, link); err != nil {
		t.Skip("Hard links unavailable")
	}
	reject(source)
	if err := os.Remove(link); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(other, link); err != nil {
		t.Skip("Symlinks unavailable")
	}
	reject(source)
	if err := os.Remove(link); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(other, link); err != nil {
		t.Fatal(err)
	}
	alias := filepath.Join(t.TempDir(), "alias")
	if err := os.Symlink(filepath.Dir(source), alias); err != nil {
		t.Fatal(err)
	}
	reject(filepath.Join(alias, filepath.Base(source)))
	if path, err := s.Import(t.Context(), fixtureID, source, nil); err != nil {
		t.Fatal(err)
	} else {
		reject(path)
	}
}
