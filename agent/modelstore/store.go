package modelstore

import (
	"context"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
)

var (
	errUnsafe  = errors.New("unsafe model directory or file")
	errInvalid = errors.New("model file does not match the pinned size and SHA-256")
	errUnknown = errors.New("model is not in the built-in catalog")
)

// A change timestamp catches in-place changes even if the modification time
// is restored. Never trust a digest sidecar in the model directory.
type metadata struct {
	device, inode           uint64
	size, modified, changed int64
}

// Shared tokenizer assets can carry identical names and digests across models,
// but each physical copy must still match its own verified file identity.
type assetKey struct {
	model string
	file  File
}

type Store struct {
	root     string
	models   []Model
	verified map[assetKey]metadata
	prepared map[string]bool
	gate     chan struct{}
	free     func(string) (int64, error)
	client   *http.Client
}

// New uses an absolute, private directory. No files or connections are opened.
func New(root string) *Store {
	return &Store{root: root, models: Catalog(), verified: make(map[assetKey]metadata),
		prepared: make(map[string]bool), gate: make(chan struct{}, 1), free: available, client: newClient()}
}

func (s *Store) selectModel(id string) (Model, error) {
	for _, m := range s.models {
		if m.ID == id && m.size() > 0 {
			return m, nil
		}
	}
	return Model{}, errUnknown
}

// Check both the directory entry and the opened object. All model and file
// names used below are single path components from the embedded manifest.
func directory(path string, create, managed bool) (*os.Root, error) {
	if !filepath.IsAbs(path) || filepath.Clean(path) != path {
		return nil, errUnsafe
	}
	if create {
		if err := makePrivate(path); err != nil && !errors.Is(err, os.ErrExist) {
			return nil, err
		}
	}
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() || managed && !private(info) {
		return nil, errUnsafe
	}
	dir, err := os.OpenRoot(path)
	if err != nil {
		return nil, err
	}
	if !matching(dir, info) {
		dir.Close()
		return nil, errUnsafe
	}
	return dir, nil
}

func modelDirectory(root *os.Root, id string) (*os.Root, error) {
	info, err := root.Lstat(id)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() || !private(info) {
		return nil, errUnsafe
	}
	dir, err := root.OpenRoot(id)
	if err != nil {
		return nil, err
	}
	if !matching(dir, info) {
		dir.Close()
		return nil, errUnsafe
	}
	return dir, nil
}

func matching(dir *os.Root, info os.FileInfo) bool {
	actual, err := dir.Stat(".")
	return err == nil && info.IsDir() && os.SameFile(info, actual)
}

func regular(dir *os.Root, name string, managed bool) (os.FileInfo, error) {
	info, err := dir.Lstat(name)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || !ordinaryFile(info) || managed && !private(info) {
		return nil, errUnsafe
	}
	return info, nil
}

func inspect(dir *os.Root, name string, managed bool) (*os.File, metadata, error) {
	info, err := regular(dir, name, managed)
	if err != nil {
		return nil, metadata{}, err
	}
	f, err := dir.Open(name)
	if err != nil {
		return nil, metadata{}, err
	}
	opened, err := f.Stat()
	if err != nil || !os.SameFile(info, opened) {
		f.Close()
		return nil, metadata{}, errUnsafe
	}
	meta, err := stamp(f)
	if err != nil {
		f.Close()
		return nil, metadata{}, err
	}
	return f, meta, nil
}

func allowed(dir *os.Root, m Model, managed bool) error {
	names := map[string]bool{"README.md": true, ".gitattributes": true}
	for _, f := range m.Files {
		names[f.Name] = true
	}
	list, err := dir.Open(".")
	if err != nil {
		return err
	}
	defer list.Close()
	entries, err := list.ReadDir(len(names) + 1)
	if err != nil && !errors.Is(err, io.EOF) {
		return err
	}
	for _, entry := range entries {
		if !names[entry.Name()] {
			return errUnsafe
		}
		if _, err := regular(dir, entry.Name(), managed && entry.Name() != "README.md" && entry.Name() != ".gitattributes"); err != nil {
			return err
		}
	}
	return nil
}

// FilesPresent is a local setup hint only. Check the names and sizes once
// without creating directories, reading weights, authorizing a request or
// populating either verification cache. Prepare still checks each digest.
func (s *Store) FilesPresent(id string) bool {
	m, err := s.selectModel(id)
	if err != nil {
		return false
	}
	root, err := directory(s.root, false, true)
	if err != nil {
		return false
	}
	defer root.Close()
	dir, err := modelDirectory(root, id)
	if err != nil {
		return false
	}
	defer dir.Close()
	if allowed(dir, m, true) != nil {
		return false
	}
	for _, file := range m.Files {
		info, err := regular(dir, file.Name, true)
		if err != nil || info.Size() != file.Size {
			return false
		}
	}
	return true
}

// Only internal sources can provide bytes. A nil source always means
// verification only, even when the destination is missing or damaged.
type assetSource func(context.Context, Model, File) (io.ReadCloser, error)

// Prepare verifies every asset before returning root/id. A failed transfer
// preserves earlier complete shards for retry. Verification never downloads.
func (s *Store) Prepare(ctx context.Context, id string, download bool, progress func(done, total int64)) (string, error) {
	var source assetSource
	if download {
		source = s.download
	}
	return s.prepareManaged(ctx, id, source, progress)
}

func (s *Store) prepareManaged(ctx context.Context, id string, source assetSource, progress func(int64, int64)) (string, error) {
	m, err := s.selectModel(id)
	if err != nil {
		return "", err
	}
	select {
	case s.gate <- struct{}{}:
		defer func() { <-s.gate }()
	case <-ctx.Done():
		return "", ctx.Err()
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	delete(s.prepared, id)
	root, err := directory(s.root, source != nil, true)
	if err != nil {
		return "", err
	}
	defer root.Close()
	guard, err := lock(root)
	if err != nil {
		return "", err
	}
	defer guard.Close()
	if source != nil {
		if err := root.Mkdir(id, 0700); err != nil && !errors.Is(err, os.ErrExist) {
			return "", err
		}
	}
	path := filepath.Join(s.root, id)
	dir, err := modelDirectory(root, id)
	if err != nil {
		return "", err
	}
	defer dir.Close()
	if source != nil {
		if err := removeRegular(dir, partial); err != nil {
			return "", err
		}
	}
	if err := s.prepare(ctx, dir, m, source, true, progress); err != nil {
		return "", err
	}
	info, err := os.Lstat(s.root)
	if err != nil || !matching(root, info) || !private(info) {
		return "", errUnsafe
	}
	s.prepared[id] = true
	return path, nil
}

// OpenVerified lends the same descriptor whose metadata matched the last
// successful Prepare. The caller owns the descriptor. This path never
// downloads, hashes a shard or opens a file chosen outside the catalog.
func (s *Store) OpenVerified(ctx context.Context, id, filename string) (*os.File, error) {
	m, err := s.selectModel(id)
	if err != nil {
		return nil, err
	}
	var asset File
	for _, file := range m.Files {
		if file.Name == filename {
			asset = file
			break
		}
	}
	if asset.Name == "" {
		return nil, errUnknown
	}
	select {
	case s.gate <- struct{}{}:
		defer func() { <-s.gate }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	expected, ok := s.verified[assetKey{id, asset}]
	if !ok || !s.prepared[id] {
		return nil, errInvalid
	}
	root, err := directory(s.root, false, true)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	guard, err := lock(root)
	if err != nil {
		return nil, err
	}
	defer guard.Close()
	dir, err := modelDirectory(root, id)
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	f, actual, err := inspect(dir, filename, true)
	if err != nil {
		return nil, err
	}
	if actual != expected {
		f.Close()
		delete(s.prepared, id)
		return nil, errInvalid
	}
	if err := ctx.Err(); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}

// VerifyFolder is for a locally selected existing directory only. It never
// modifies files, creates locks, uses cached hashes or contacts a provider.
func VerifyFolder(ctx context.Context, id, dir string, progress func(done, total int64)) error {
	s := New("")
	m, err := s.selectModel(id)
	if err != nil {
		return err
	}
	store, err := directory(dir, false, false)
	if err != nil {
		return err
	}
	defer store.Close()
	return s.prepare(ctx, store, m, nil, false, progress)
}

func (s *Store) prepare(ctx context.Context, dir *os.Root, m Model, source assetSource, managed bool, progress func(int64, int64)) error {
	if err := allowed(dir, m, managed); err != nil {
		return err
	}
	var pending []File
	var done int64
	last := int64(-1)
	total := m.size()
	report := func(n int64) {
		if progress != nil && done+n > last {
			last = done + n
			progress(last, total)
		}
	}
	report(0)
	for _, file := range m.Files {
		if err := ctx.Err(); err != nil {
			return err
		}
		err := s.verify(ctx, dir, assetKey{m.ID, file}, managed, report)
		if source != nil && (errors.Is(err, os.ErrNotExist) || errors.Is(err, errInvalid)) {
			pending = append(pending, file)
			continue
		}
		if err != nil {
			return err
		}
		done += file.Size
		report(0)
	}
	for _, file := range pending {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := s.install(ctx, dir, m, file, total-done, report, source); err != nil {
			return err
		}
		done += file.Size
		report(0)
	}
	// Recheck earlier shards after all potentially lengthy I/O and callbacks.
	if err := allowed(dir, m, managed); err != nil {
		return err
	}
	for _, file := range m.Files {
		f, current, err := inspect(dir, file.Name, managed)
		if err != nil {
			return err
		}
		f.Close()
		if s.verified[assetKey{m.ID, file}] != current {
			return errInvalid
		}
	}
	info, err := os.Lstat(dir.Name())
	if err != nil || !matching(dir, info) || managed && !private(info) {
		return errUnsafe
	}
	return ctx.Err()
}

func (s *Store) verify(ctx context.Context, dir *os.Root, key assetKey, managed bool, progress func(int64)) error {
	file := key.file
	f, before, err := inspect(dir, file.Name, managed)
	if err != nil {
		return err
	}
	defer f.Close()
	if before.size != file.Size {
		return errInvalid
	}
	if s.verified[key] == before {
		return nil
	}
	if err := transfer(ctx, file, f, io.Discard, progress, nil); err != nil {
		return err
	}
	after, err := stamp(f)
	if err != nil || before != after {
		return errUnsafe
	}
	s.verified[key] = after
	return nil
}

func removeRegular(dir *os.Root, name string) error {
	if _, err := regular(dir, name, true); errors.Is(err, os.ErrNotExist) {
		return nil
	} else if err != nil {
		return err
	}
	return dir.Remove(name)
}

// Remove never recursively deletes a directory or touches unknown entries.
func (s *Store) Remove(id string) error {
	m, err := s.selectModel(id)
	if err != nil {
		return err
	}
	s.gate <- struct{}{}
	defer func() { <-s.gate }()
	delete(s.prepared, id)
	root, err := directory(s.root, false, true)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	defer root.Close()
	guard, err := lock(root)
	if err != nil {
		return err
	}
	defer guard.Close()
	dir, err := modelDirectory(root, id)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	defer dir.Close()
	for _, file := range m.Files {
		if err := removeRegular(dir, file.Name); err != nil {
			return err
		}
		delete(s.verified, assetKey{id, file})
	}
	if err := removeRegular(dir, partial); err != nil {
		return err
	}
	entries, err := dir.Open(".")
	if err != nil {
		return err
	}
	defer entries.Close()
	_, err = entries.Readdirnames(1)
	if errors.Is(err, io.EOF) {
		entries.Close()
		dir.Close()
		return root.Remove(id)
	}
	return err
}
