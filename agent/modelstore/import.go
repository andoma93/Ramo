package modelstore

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

// Import fills missing or damaged assets from a user-selected folder. Only
// pinned filenames are opened. The source remains read-only, extra files
// stay there, and an unavailable asset never triggers a network request.
func (s *Store) Import(ctx context.Context, id, source string, progress func(done, total int64)) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	model, err := s.selectModel(id)
	if err != nil {
		return "", err
	}
	from, err := importDirectory(source)
	if err != nil {
		return "", err
	}
	parent, err := importDirectory(filepath.Dir(s.root))
	if err != nil {
		return "", err
	}
	to := filepath.Join(parent, filepath.Base(s.root))
	// A selection encompassing the cache would modify the source. Account
	// for case-insensitive volumes as well as the usual macOS temp aliases.
	if containsPath(from, to) || containsPath(to, from) {
		return "", errUnsafe
	}
	dir, err := directory(from, false, false)
	if err != nil {
		return "", err
	}
	defer dir.Close()
	for _, file := range model.Files {
		if _, err := regular(dir, file.Name, false); err != nil && !errors.Is(err, os.ErrNotExist) {
			return "", err
		}
	}
	open := func(ctx context.Context, _ Model, file File) (io.ReadCloser, error) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		f, meta, err := inspect(dir, file.Name, false)
		if err != nil {
			return nil, err
		}
		if meta.size != file.Size {
			f.Close()
			return nil, errInvalid
		}
		return f, nil
	}
	return s.prepareManaged(ctx, id, open, progress)
}

func containsPath(parent, child string) bool {
	parent, child = strings.ToLower(parent), strings.ToLower(child)
	for {
		if parent == child {
			return true
		}
		next := filepath.Dir(child)
		if next == child {
			return false
		}
		child = next
	}
}

// Reject link components before opening any selected file. Windows UNC or
// device paths are not local folder selections.
func importDirectory(path string) (string, error) {
	volume := filepath.VolumeName(path)
	if !filepath.IsAbs(path) || filepath.Clean(path) != path || len(volume) > 2 {
		return "", errUnsafe
	}
	if runtime.GOOS == "darwin" && (path == "/var" || path == "/tmp" ||
		strings.HasPrefix(path, "/tmp/") || strings.HasPrefix(path, "/var/")) {
		path = "/private" + path
	}
	sep := string(filepath.Separator)
	current := volume + sep
	for _, component := range strings.Split(strings.TrimPrefix(path, current), sep) {
		current = filepath.Join(current, component)
		info, err := os.Lstat(current)
		if err != nil {
			return "", err
		}
		if !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
			return "", errUnsafe
		}
	}
	return current, nil
}
