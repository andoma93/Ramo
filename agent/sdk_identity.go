package main

import (
	"encoding/json"
	"errors"

	"github.com/zalando/go-keyring"
)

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
