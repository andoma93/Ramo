package modelstore

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

// Use a local test key without changing the production pin or allocating model weights.
const q4Sample = "routed weights"

func q4Fixture(t *testing.T) (*Store, assetKey, string) {
	t.Helper()
	root := filepath.Join(t.TempDir(), "derived")
	if err := makePrivate(root); err != nil {
		t.Fatal(err)
	}
	key := routedQ4
	sum := sha256.Sum256([]byte(q4Sample))
	key.file.Size = int64(len(q4Sample))
	key.file.SHA256 = hex.EncodeToString(sum[:])
	path := filepath.Join(root, key.file.Name)
	if err := os.WriteFile(path, []byte(q4Sample), 0600); err != nil {
		t.Fatal(err)
	}
	return New(root), key, path
}

func TestRoutedQ4PinnedReadOnlyFile(t *testing.T) {
	s, key, _ := q4Fixture(t)
	if routedQ4.file.Size != 26*64*3*1408*2048/32*20 || !digest.MatchString(routedQ4.file.SHA256) {
		t.Fatal("missing or inconsistent routed Q4 pin")
	}
	if f, err := s.OpenRoutedQ4(t.Context()); f != nil || !errors.Is(err, errInvalid) {
		t.Fatal("production pin accepted a short file", err)
	}
	for i := 0; i < 2; i++ {
		f, err := s.openDerived(t.Context(), key)
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(f)
		_, writeErr := f.WriteAt([]byte("X"), 0)
		f.Close()
		if err != nil || string(data) != q4Sample || writeErr == nil {
			t.Fatal("expected a fresh read-only descriptor", err, writeErr)
		}
	}
	bad := key
	bad.file.SHA256 = routedQ4.file.SHA256
	if f, err := s.openDerived(t.Context(), bad); f != nil || !errors.Is(err, errInvalid) {
		t.Fatal("reused a digest from another key", err)
	}
}

func TestRoutedQ4RechecksReplacement(t *testing.T) {
	s, key, path := q4Fixture(t)
	f, err := s.openDerived(t.Context(), key)
	if err != nil {
		t.Fatal(err)
	}
	info, err := f.Stat()
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	// Replace the inode while preserving size and modification time.
	next := path + ".new"
	for _, data := range []string{"X" + q4Sample[1:], q4Sample} {
		if err := os.WriteFile(next, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(next, info.ModTime(), info.ModTime()); err != nil {
			t.Fatal(err)
		}
		if err := os.Rename(next, path); err != nil {
			t.Fatal(err)
		}
		f, err := s.openDerived(t.Context(), key)
		if data != q4Sample {
			if f != nil || !errors.Is(err, errInvalid) {
				t.Fatal("stale verified identity accepted", err)
			}
		} else if err != nil {
			t.Fatal("valid replacement unavailable", err)
		} else {
			f.Close()
		}
	}
}

func TestRoutedQ4RejectsUnsafePaths(t *testing.T) {
	if runtime.GOOS != "windows" {
		for _, name := range []string{"file", "directory"} {
			t.Run(name, func(t *testing.T) {
				s, key, path := q4Fixture(t)
				mode := os.FileMode(0644)
				if name == "directory" {
					path, mode = s.root, 0755
				}
				if err := os.Chmod(path, mode); err != nil {
					t.Fatal(err)
				}
				if f, err := s.openDerived(t.Context(), key); f != nil || !errors.Is(err, errUnsafe) {
					t.Fatal("public weights accepted", err)
				}
			})
		}
	}
	t.Run("symlink", func(t *testing.T) {
		s, key, path := q4Fixture(t)
		if err := os.Rename(path, path+".real"); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(path+".real", path); err != nil {
			t.Skip("Symlinks unavailable")
		}
		if f, err := s.openDerived(t.Context(), key); f != nil || !errors.Is(err, errUnsafe) {
			t.Fatal("linked sidecar accepted", err)
		}
	})
}

func TestRoutedQ4CancelledWait(t *testing.T) {
	s, _, _ := q4Fixture(t)
	s.gate <- struct{}{}
	defer func() { <-s.gate }()
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if f, err := s.OpenRoutedQ4(ctx); f != nil || !errors.Is(err, context.Canceled) {
		t.Fatal("cancelled waiter reached verification", err)
	}
}
