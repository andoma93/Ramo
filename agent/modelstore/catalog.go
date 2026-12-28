// Package modelstore manages the agent's explicitly selected, pinned model data.
package modelstore

import (
	_ "embed"
	"encoding/json"
	"path/filepath"
	"regexp"
	"strings"
)

//go:embed manifest.json
var manifest []byte

type Model struct {
	ID       string `json:"id"`
	Repo     string `json:"repo"`
	Revision string `json:"revision"`
	Files    []File `json:"files"`
}

type File struct {
	Name   string `json:"name"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

var (
	modelID    = regexp.MustCompile(`^[a-z0-9][a-z0-9-]{0,95}$`)
	repository = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9_-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*$`)
	revision   = regexp.MustCompile(`^[a-f0-9]{40}$`)
	digest     = regexp.MustCompile(`^[a-f0-9]{64}$`)
	asset      = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{0,127}\.(json|safetensors)$`)
)

func (m Model) size() int64 {
	if !modelID.MatchString(m.ID) || !filepath.IsLocal(m.ID) || !repository.MatchString(m.Repo) ||
		!revision.MatchString(m.Revision) {
		return 0
	}
	var total int64
	seen := map[string]bool{}
	weights := false
	for _, f := range m.Files {
		if (!asset.MatchString(f.Name) && f.Name != "merges.txt") || !filepath.IsLocal(f.Name) ||
			seen[f.Name] || !digest.MatchString(f.SHA256) || f.Size <= 0 || f.Size > (1<<40)-total {
			return 0
		}
		weights = weights || strings.HasSuffix(f.Name, ".safetensors")
		seen[f.Name] = true
		total += f.Size
	}
	if !weights {
		return 0
	}
	return total
}

// Catalog returns an independent copy. Only the embedded catalog can select
// files, repository names or revisions used for transfers.
func Catalog() []Model {
	var catalog struct {
		Models []Model `json:"models"`
	}
	if json.Unmarshal(manifest, &catalog) != nil {
		return nil
	}
	seen := map[string]bool{}
	for _, m := range catalog.Models {
		if m.size() == 0 || seen[m.ID] {
			return nil
		}
		seen[m.ID] = true
	}
	return catalog.Models
}
