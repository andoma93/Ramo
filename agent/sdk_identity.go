package main

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"

	"github.com/zalando/go-keyring"
)

// The SDK remembers only public, verified provider pins under its own
// outbound identity. These records are never read as desktop access rules.
func (a *agent) hasProviderPin(pin string) bool {
	if !a.sdkPersistent || a.sdkPins == "" || !validID(pin, 64) {
		return false
	}
	raw, err := privateFile(filepath.Join(a.sdkPins, pin+".peer"), 129)
	return err == nil && string(raw) == a.me.fingerprint+" "+pin
}

func (a *agent) saveProviderPin(pin string) bool {
	if !a.sdkPersistent || a.sdkPins == "" || !validID(pin, 64) || os.MkdirAll(a.sdkPins, 0700) != nil {
		return false
	}
	return a.hasProviderPin(pin) || replacePrivate(filepath.Join(a.sdkPins, pin+".peer"), []byte(a.me.fingerprint+" "+pin))
}

// An SDK process cannot use the desktop's identity or lend memory.
// A durable caller is an explicit opt-in shared by local SDK programs
// running under the same OS account. Never silently change identity.
func sdkDevice() *identity {
	return sdkIdentity(keyring.Get, keyring.Set)
}

func sdkIdentity(get func(string, string) (string, error), put func(string, string, string) error) *identity {
	const account = "sdk-caller-v1"
	data, err := get(service, account)
	if errors.Is(err, keyring.ErrNotFound) {
		raw, marshalErr := json.Marshal(generate())
		if marshalErr != nil || put(service, account, string(raw)) != nil {
			return nil
		}
		data, err = get(service, account)
	}
	var r record
	if err != nil || json.Unmarshal([]byte(data), &r) != nil {
		return nil
	}
	return loadRecord(r)
}
