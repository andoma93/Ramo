package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
)

const maxPairingFile = 1 << 20

// Keep the legacy map until there is an access rule. Older agents reject
// the versioned object, so a downgrade cannot silently change pairings
// while leaving a separate automatic approval behind.
type pairingFile struct {
	Version int                   `json:"version"`
	Owner   string                `json:"owner"`
	Known   map[string]bool       `json:"known"`
	Access  map[string]accessRule `json:"access"`
}

func privateFile(path string, limit int) ([]byte, error) {
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() > int64(limit) {
		return nil, errIdentity
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, int64(limit)+1))
	if len(raw) > limit {
		return nil, errIdentity
	}
	return raw, err
}

// Restoring the peer file alone cannot reactivate a revoked approval.
// Both files are local user data. Anyone controlling the account can
// replace both, as can restoring an entire backup.
func (d *identity) committed() bool {
	info, err := os.Lstat(d.path)
	if err != nil || runtime.GOOS != "windows" && info.Mode().Perm()&0077 != 0 {
		return false
	}
	marker, err := privateFile(d.path+".access", sha256.Size)
	return err == nil && bytes.Equal(marker, d.snapshot[:])
}

func (d *identity) current() bool {
	raw, err := privateFile(d.path, maxPairingFile)
	if errors.Is(err, os.ErrNotExist) {
		return d.snapshot == [sha256.Size]byte{}
	}
	return err == nil && sha256.Sum256(raw) == d.snapshot && (!d.protected || d.committed())
}

func (d *identity) peers() map[string]bool {
	d.access = make(map[string]accessRule)
	d.snapshot, d.protected = [sha256.Size]byte{}, false
	if d.path == "" {
		return make(map[string]bool)
	}
	raw, err := privateFile(d.path, maxPairingFile)
	if errors.Is(err, os.ErrNotExist) {
		return make(map[string]bool)
	}
	if err != nil {
		return nil
	}
	d.snapshot = sha256.Sum256(raw)
	var file pairingFile
	if strictJSON(raw, &file) == nil && file.Version == 1 && file.Owner == d.fingerprint &&
		file.Known != nil && file.Access != nil {
		// Only the writer's exact encoding is accepted. Missing booleans,
		// duplicate keys and nulls cannot acquire implicit permissions.
		canonical, err := json.Marshal(file)
		if err != nil || !bytes.Equal(canonical, raw) {
			return nil
		}
		for pin, rule := range file.Access {
			blocked, paired := file.Known[pin]
			if !paired || blocked || pin == d.fingerprint || !rule.valid() {
				return nil
			}
			// Retire only old Python approvals. Preserve the pairing, blocks
			// and all unrelated grants. The next save drops obsolete paths.
			if rule.legacyExpert() {
				delete(file.Access, pin)
			}
		}
		if d.committed() {
			d.access, d.protected = file.Access, true
		}
	} else {
		// Legacy entries pair or block a certificate. No entry grants access.
		var old map[string]*bool
		if json.Unmarshal(raw, &old) != nil || old == nil {
			return nil
		}
		file.Known = make(map[string]bool, len(old))
		for pin, blocked := range old {
			if blocked == nil {
				return nil
			}
			file.Known[pin] = *blocked
		}
	}
	for pin := range file.Known {
		if !validID(pin, 64) {
			clear(d.access)
			return nil
		}
	}
	return file.Known
}

func replacePrivate(path string, raw []byte) bool {
	f, err := os.CreateTemp(filepath.Dir(path), ".pair-*")
	if err != nil {
		return false
	}
	defer os.Remove(f.Name())
	if _, err = f.Write(raw); err == nil {
		err = f.Sync()
	}
	closed := f.Close()
	return err == nil && closed == nil && os.Rename(f.Name(), path) == nil
}

func (d *identity) save(db map[string]bool) bool {
	if d.path == "" {
		return len(d.access) == 0
	}
	// A stale agent cannot overwrite another agent's newer revocation.
	lock, err := lockDecisions(d.path + ".lock")
	if err != nil {
		return false
	}
	defer lock.Close()
	if !d.current() {
		return false
	}
	var value any = db
	if len(d.access) > 0 {
		value = pairingFile{Version: 1, Owner: d.fingerprint, Known: db, Access: d.access}
	}
	raw, err := json.Marshal(value)
	// Invalidate older grants first. If a later write fails, future
	// requests still need manual approval.
	if e := os.Remove(d.path + ".access"); e != nil && !errors.Is(e, os.ErrNotExist) {
		return false
	}
	d.protected = false
	if err != nil || len(raw) > maxPairingFile || !replacePrivate(d.path, raw) {
		return false
	}
	d.snapshot = sha256.Sum256(raw)
	if len(d.access) > 0 {
		d.protected = replacePrivate(d.path+".access", d.snapshot[:])
		return d.protected
	}
	return true
}
