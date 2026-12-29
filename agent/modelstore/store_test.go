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
	"strings"
	"testing"
	"time"
)

type roundTrip func(*http.Request) (*http.Response, error)

func (fn roundTrip) RoundTrip(req *http.Request) (*http.Response, error) { return fn(req) }

const fixtureID = "tiny-test"

func fixture(t *testing.T, root string) (*Store, *int) {
	t.Helper()
	s := New(root)
	s.free = func(string) (int64, error) { return reserve + 100, nil }
	m := Model{ID: fixtureID, Repo: "example/Model", Revision: strings.Repeat("a", 40)}
	for _, name := range []string{"config.json", "model.safetensors"} {
		sum := sha256.Sum256([]byte(name))
		m.Files = append(m.Files, File{name, int64(len(name)), hex.EncodeToString(sum[:])})
	}
	s.models = []Model{m}
	requests := 0
	s.client.Transport = roundTrip(func(req *http.Request) (*http.Response, error) {
		requests++
		name := filepath.Base(req.URL.Path)
		if req.Method != "GET" || req.URL.String() != "https://huggingface.co/example/Model/resolve/"+m.Revision+"/"+name {
			t.Fatalf("unapproved request")
		}
		return response([]byte(name)), nil
	})
	return s, &requests
}

func response(body []byte) *http.Response {
	return &http.Response{StatusCode: 200, ContentLength: -1, Header: http.Header{}, Body: io.NopCloser(bytes.NewReader(body))}
}

func TestCatalogIsolated(t *testing.T) {
	one := Catalog()
	if len(one) < 2 {
		t.Fatal("missing or invalid catalog")
	}
	one[0].Files[0].Name = "changed"
	if Catalog()[0].Files[0].Name == "changed" {
		t.Fatal("shared manifest")
	}
	for _, bad := range []string{"../bad.json", "weights.py", "installer.exe", "a/b.json", "x.json:stream"} {
		m := Catalog()[0]
		m.Files[0].Name = bad
		if m.size() != 0 {
			t.Fatal("accepted unsafe asset", bad)
		}
	}
}

func TestPreparePersistsRevalidatesAndRemovesSelectively(t *testing.T) {
	ctx := context.Background()
	root := filepath.Join(t.TempDir(), "models")
	s, requests := fixture(t, root)
	if path, err := s.Prepare(ctx, fixtureID, false, nil); err == nil || path != "" || *requests != 0 {
		t.Fatal("verification downloaded")
	}
	if _, err := os.Stat(root); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("created a directory during verification")
	}
	previous := int64(-1)
	path, err := s.Prepare(ctx, fixtureID, true, func(done, total int64) {
		if done < previous || done > total {
			t.Fatal("invalid progress")
		}
		previous = done
	})
	if err != nil || path != filepath.Join(root, fixtureID) || *requests != 2 || previous != s.models[0].size() || len(s.verified) != 2 {
		t.Fatal(path, err, *requests)
	}
	restarted, count := fixture(t, root)
	if _, err := restarted.Prepare(ctx, fixtureID, false, nil); err != nil || *count != 0 {
		t.Fatal("offline restart", err)
	}
	file := filepath.Join(path, "config.json")
	info, err := os.Stat(file)
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(10 * time.Millisecond)
	if err := os.WriteFile(file, bytes.Repeat([]byte{1}, int(info.Size())), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(file, info.ModTime(), info.ModTime()); err != nil {
		t.Fatal(err)
	}
	if path, err := s.Prepare(ctx, fixtureID, false, nil); !errors.Is(err, errInvalid) || path != "" {
		t.Fatal("changed file trusted", err)
	}
	if _, err := s.Prepare(ctx, fixtureID, true, nil); err != nil || *requests != 3 {
		t.Fatal("selective repair", err)
	}
	foreign := filepath.Join(path, "notes.md")
	if err := os.WriteFile(foreign, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Prepare(ctx, fixtureID, false, nil); !errors.Is(err, errUnsafe) {
		t.Fatal("unexpected file accepted", err)
	}
	if err := s.Remove(fixtureID); err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(foreign); err != nil || string(data) != "keep" {
		t.Fatal("unmanaged file removed")
	}
	if _, err := os.Stat(file); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("managed file remained")
	}
}

func TestFolderReadOnlyAndFinalRecheck(t *testing.T) {
	ctx := context.Background()
	s, _ := fixture(t, filepath.Join(t.TempDir(), "models"))
	path, err := s.Prepare(ctx, fixtureID, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(path, "README.md"), []byte("ok"), 0644); err != nil {
		t.Fatal(err)
	}
	dir, err := directory(path, false, false)
	if err != nil {
		t.Fatal(err)
	}
	defer dir.Close()
	other, requests := fixture(t, "")
	if err := other.prepare(ctx, dir, s.models[0], nil, false, nil); err != nil || *requests != 0 {
		t.Fatal(err)
	}
	err = other.prepare(ctx, dir, s.models[0], nil, false, func(done, total int64) {
		if done == total {
			if err := os.WriteFile(filepath.Join(path, "config.json"), []byte("corrupt"), 0600); err != nil {
				t.Fatal(err)
			}
		}
	})
	if !errors.Is(err, errInvalid) {
		t.Fatal("concurrent change accepted", err)
	}
}

func TestRejectUnsafePathsAndPermissions(t *testing.T) {
	ctx := context.Background()
	parent := t.TempDir()
	root := filepath.Join(parent, "models")
	s, requests := fixture(t, root)
	if _, err := s.Prepare(ctx, "../escape", true, nil); err == nil || *requests != 0 {
		t.Fatal("unsafe model id")
	}
	if err := os.Symlink(parent, root); err != nil {
		t.Skip("Symlinks unavailable")
	}
	if _, err := s.Prepare(ctx, fixtureID, true, nil); err == nil || *requests != 0 {
		t.Fatal("root link accepted")
	}
	if err := os.Remove(root); err != nil {
		t.Fatal(err)
	}
	path, err := s.Prepare(ctx, fixtureID, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(path, "config.json")
	if err := os.Remove(file); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(path, "model.safetensors"), file); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Prepare(ctx, fixtureID, true, nil); err == nil {
		t.Fatal("file link accepted")
	}
	if err := s.Remove(fixtureID); err == nil {
		t.Fatal("removed unsafe file")
	}
	if runtime.GOOS != "windows" {
		if err := os.Chmod(root, 0755); err != nil {
			t.Fatal(err)
		}
		if _, err := s.Prepare(ctx, fixtureID, false, nil); !errors.Is(err, errUnsafe) {
			t.Fatal("public root accepted")
		}
	}
}

func TestBodyValidationCancellationAndReserve(t *testing.T) {
	ctx := context.Background()
	root := filepath.Join(t.TempDir(), "models")
	s, requests := fixture(t, root)
	fetch := s.client.Transport
	s.free = func(string) (int64, error) { return reserve + s.models[0].size() - 1, nil }
	if _, err := s.Prepare(ctx, fixtureID, true, nil); !errors.Is(err, errSpace) || *requests != 0 {
		t.Fatal("transfer before checking reserve", err)
	}
	s.free = func(string) (int64, error) { return reserve + 100, nil }
	for _, data := range []string{"short", "config.jsonX", "config.jsom"} {
		s.client.Transport = roundTrip(func(*http.Request) (*http.Response, error) { return response([]byte(data)), nil })
		if path, err := s.Prepare(ctx, fixtureID, true, nil); err == nil || path != "" {
			t.Fatal("bad body accepted")
		}
		list, err := os.ReadDir(filepath.Join(root, fixtureID))
		if err != nil || len(list) != 0 {
			t.Fatal("partial file remaining", err)
		}
	}
	cancelled, cancel := context.WithCancel(ctx)
	defer cancel()
	s.client.Transport = roundTrip(func(req *http.Request) (*http.Response, error) {
		cancel()
		return fetch.RoundTrip(req)
	})
	if path, err := s.Prepare(cancelled, fixtureID, true, nil); !errors.Is(err, context.Canceled) || path != "" {
		t.Fatal("cancelled download accepted", err)
	}
	s.client.Transport = fetch
	if _, err := s.Prepare(ctx, fixtureID, true, nil); err != nil {
		t.Fatal("could not resume", err)
	}
	if err := s.Remove(fixtureID); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(root, fixtureID)); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("empty model folder remains")
	}
}

func TestRedirectAndConcurrentAccess(t *testing.T) {
	s, _ := fixture(t, filepath.Join(t.TempDir(), "models"))
	for _, url := range []string{"http://huggingface.co/model", "https://huggingface.co.other.test/model", "https://x@huggingface.co/model", "https://huggingface.co:443/model"} {
		req, _ := http.NewRequest(http.MethodGet, url, nil)
		if s.client.CheckRedirect(req, nil) == nil {
			t.Fatal("allowed", url)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var checked bool
	_, err := s.Prepare(ctx, fixtureID, true, func(done, total int64) {
		if checked {
			return
		}
		checked = true
		other, _ := fixture(t, s.root)
		if _, err := other.Prepare(ctx, fixtureID, true, nil); err == nil {
			t.Fatal("concurrent store accepted")
		}
		cancel()
		if _, err := s.Prepare(ctx, fixtureID, true, nil); !errors.Is(err, context.Canceled) {
			t.Fatal("cancelled waiter did not return", err)
		}
	})
	if !checked || !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestOpenVerifiedOnlyLendsCurrentPreparedFiles(t *testing.T) {
	s, requests := fixture(t, filepath.Join(t.TempDir(), "models"))
	ctx := context.Background()
	const file = "model.safetensors"
	if f, err := s.OpenVerified(ctx, fixtureID, file); f != nil || err == nil {
		t.Fatal("unprepared access")
	}
	root, err := s.Prepare(ctx, fixtureID, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	if f, err := s.OpenVerified(ctx, fixtureID, "../"+file); f != nil || err == nil {
		t.Fatal("unexpected asset")
	}
	f, err := s.OpenVerified(ctx, fixtureID, file)
	if err != nil {
		t.Fatal(err)
	}
	data, err := io.ReadAll(f)
	f.Close()
	if err != nil || string(data) != file {
		t.Fatal("wrong file", err)
	}
	if err := os.WriteFile(filepath.Join(root, file), []byte("altered"), 0600); err != nil {
		t.Fatal(err)
	}
	if f, err := s.OpenVerified(ctx, fixtureID, file); f != nil || err == nil {
		t.Fatal("stale descriptor")
	}
	if f, err := s.OpenVerified(ctx, fixtureID, "config.json"); f != nil || err == nil {
		t.Fatal("damaged model remained available")
	}
	if *requests != 2 {
		t.Fatal("opened over the network")
	}
	s.gate <- struct{}{}
	defer func() { <-s.gate }()
	wait, cancel := context.WithTimeout(ctx, 10*time.Millisecond)
	defer cancel()
	if _, err := s.OpenVerified(wait, fixtureID, file); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal("wait escaped deadline")
	}
}

func TestSharedFilesKeepPerModelIdentities(t *testing.T) {
	s, _ := fixture(t, filepath.Join(t.TempDir(), "models"))
	second := s.models[0]
	second.ID = "second"
	s.models = append(s.models, second)
	ctx := context.Background()
	for _, m := range s.models {
		if _, err := s.Prepare(ctx, m.ID, true, nil); err != nil {
			t.Fatal(err)
		}
	}
	for _, m := range s.models {
		f, err := s.OpenVerified(ctx, m.ID, "config.json")
		if err != nil {
			t.Fatal("cache collision", err)
		}
		f.Close()
	}
}

func TestFilesPresentNeverVerifiesOrDownloads(t *testing.T) {
	root := filepath.Join(t.TempDir(), "models")
	store, requests := fixture(t, root)
	if store.FilesPresent(fixtureID) || store.FilesPresent("other") || *requests != 0 {
		t.Fatal("empty store reported files or initiated a download")
	}
	if _, err := os.Stat(root); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("listing created a folder")
	}
	path, err := store.Prepare(t.Context(), fixtureID, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	restarted, count := fixture(t, root)
	if !restarted.FilesPresent(fixtureID) || len(restarted.prepared) != 0 || len(restarted.verified) != 0 {
		t.Fatal("local files must appear without being accepted")
	}
	name := "config.json"
	file := filepath.Join(path, name)
	if err := os.WriteFile(file, bytes.Repeat([]byte{0}, len(name)), 0600); err != nil {
		t.Fatal(err)
	}
	if !restarted.FilesPresent(fixtureID) {
		t.Fatal("wrong hint for equal file sizes")
	}
	if f, err := restarted.OpenVerified(t.Context(), fixtureID, name); err == nil {
		f.Close()
		t.Fatal("unverified file opened")
	}
	if _, err := restarted.Prepare(t.Context(), fixtureID, false, nil); !errors.Is(err, errInvalid) {
		t.Fatal("size hint bypassed verification")
	}
	if err := os.Truncate(file, 1); err != nil {
		t.Fatal(err)
	}
	if restarted.FilesPresent(fixtureID) {
		t.Fatal("truncated file counted")
	}
	if err := os.Remove(file); err != nil {
		t.Fatal(err)
	}
	if restarted.FilesPresent(fixtureID) || *count != 0 {
		t.Fatal("absent file counted or downloaded")
	}
}
