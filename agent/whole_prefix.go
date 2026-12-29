package main

import (
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"strings"
)

// These are the first 31 prefix hashes of each 32-token public reply.
// The existing full-answer hashes are the sole acceptance criterion.
// Only diagnose a rejected answer, never supply reference data to the worker.
//
//go:embed whole_prefixes.json
var wholePrefixData []byte

type wholePosition byte // One-based. Zero means the optional field is absent.

func (pos *wholePosition) UnmarshalJSON(data []byte) error {
	var n byte
	if json.Unmarshal(data, &n) != nil || n == 0 || n > 32 {
		return errProtocol
	}
	*pos = wholePosition(n)
	return nil
}

// Reject missing or extra entries. Decoding directly into fixed Go arrays
// would silently drop extra elements.
func wholePrefixes(data []byte) ([][][][]string, error) {
	var orders [][][][]string
	if strictJSON(data, &orders) != nil || len(orders) != 2 {
		return nil, errProtocol
	}
	for _, order := range orders {
		if len(order) != 3 {
			return nil, errProtocol
		}
		for _, group := range order {
			if len(group) != 4 {
				return nil, errProtocol
			}
			for _, lane := range group {
				if len(lane) != 31 {
					return nil, errProtocol
				}
				for _, digest := range lane {
					if b, err := hex.DecodeString(digest); err != nil || len(b) != sha256.Size || strings.ToLower(digest) != digest {
						return nil, errProtocol
					}
				}
			}
		}
	}
	return orders, nil
}

func firstWholeMismatch(ids []uint32, prefixes []string, digest string) wholePosition {
	if len(ids) != 32 || len(prefixes) != 31 || wholeLaneMatches(ids, 32, digest) {
		return 0
	}
	for i, prefix := range prefixes {
		if !wholeLaneMatches(ids[:i+1], i+1, prefix) {
			return wholePosition(i + 1)
		}
	}
	return 32
}

// A missing diagnostic must never turn a failed group into a success.
func wholeMismatchAt(order byte, phase, lane int, f wholeFixture, r wholeResult) wholePosition {
	if order > 1 || phase < 1 || phase > 3 || lane < 1 || lane > 4 ||
		len(r.Tokens) != 4 || len(f.Hashes) != 4 || f.Output != 32 {
		return 0
	}
	prefixes, err := wholePrefixes(wholePrefixData)
	if err != nil {
		return 0
	}
	return firstWholeMismatch(r.Tokens[lane-1], prefixes[order][phase-1][lane-1], f.Hashes[lane-1])
}
