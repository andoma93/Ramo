package modelstore

import (
	"context"
	"os"
)

// An optional, locally converted artifact lives outside the managed BF16
// checkpoint. No URL, model metadata or digest comes from a peer.
var routedQ4 = assetKey{"deepseek-v2-lite-chat-bf16", File{
	Name: "deepseek.q4", Size: 8996782080,
	SHA256: "36a2fd3d964804a14a72f9e01619e21afd745fe75c07bd876041bb0e69311f4f",
}}

// OpenRoutedQ4 uses the same change-time cache and directory restrictions
// as model shards. Only a verified read-only descriptor reaches the helper.
func (s *Store) OpenRoutedQ4(ctx context.Context) (*os.File, error) {
	return s.openDerived(ctx, routedQ4)
}

func (s *Store) openDerived(ctx context.Context, key assetKey) (*os.File, error) {
	select {
	case s.gate <- struct{}{}:
		defer func() { <-s.gate }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	dir, err := directory(s.root, false, true)
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	if err = s.verify(ctx, dir, key, true, func(int64) {}); err != nil {
		return nil, err
	}
	f, info, err := inspect(dir, key.file.Name, true)
	if err != nil {
		return nil, err
	}
	if ctx.Err() != nil || info != s.verified[key] {
		f.Close()
		return nil, errUnsafe
	}
	return f, nil
}
