package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sync"
)

// Ordered SHA-256 values of sixteen equal byte ranges in the pinned Q4_K_M
// file. Set RAMO_TEST_CODER_MODEL to the official GGUF, then reproduce with
// RAMO_PRINT_CODER_DIGESTS=1 and
// go test -v -count=1 -run '^TestCoderInstalledDigest$' from this directory.
// Installation and that test verify the original whole-file SHA-256 first.
// Never accept a manifest from the model directory or the network.
var coderChunkDigests = [...]string{
	"ae791c967ccbcb12182768527c7b963e7570357bfa53258e52174d3f3102907d",
	"28df0bfc09a4ace755caac6ac5243ed1cc5eb0d47784e86c71f21f02266def1f",
	"f0589d3110c065ec499b121c81b807683d182c9234fa5e5503bfbadec5216c56",
	"217abdbb01b63628b16408a3854e5310aa41a893304b1a81808d4508fee06fa7",
	"4878e39fba442d424347b119e9b48efc7376c8915174e293ea7fce66273a980d",
	"9cc0e45a7abc3480b73e23a882a1a915b24058b725595ded65e1b0563e3823d2",
	"8a3421bbdfc77877f00337e808c066b06d6c7835493a4465a8744bdf84d124be",
	"096e34855366fd29ee7651cd09101ff463303c5b995d9b42040f44f765f9a844",
	"f2cd3337d059b14036def3503cec4039e253eed13997f89696578909225dfe2b",
	"283c1c74f4b512356900e48e64c7a615210bd17d40e4a10505178128d55c824f",
	"0d7614378684166e6b2951fb3179f8fab9e15a60cc643e48a446131d0b7dec62",
	"362342a9737d77a79b91ee88d4cae30c658c02989a7dc44890cd231e7a759291",
	"639a566e2e85498f3e58f144cdbc3dd2fa00d17dc8cd69bfb63d769a84de4910",
	"5c322802d9e450d178ab474ee714e599ed137ccaae3c5a78c3c81abc605b2e26",
	"366f91f443ff17bf3de8c0ea69fb2d924ebee412cfead9da40df8b0dc135dc27",
	"7f946222307fc2d92f55affc7c6fb07a4a1f77cea65f62ea25a6bac85c545127",
}

func verifyCoderDigest(ctx context.Context, path string, size int64, digests []string) bool {
	return ctx.Err() == nil && checkCoderFile(path, size, func(f io.ReaderAt) bool {
		return verifyCoderRanges(ctx, f, size, digests)
	}) && ctx.Err() == nil
}

func checkCoderFile(path string, size int64, check func(io.ReaderAt) bool) bool {
	if !filepath.IsAbs(path) || filepath.Clean(path) != path {
		return false
	}
	initial, err := os.Lstat(path)
	if err != nil || !initial.Mode().IsRegular() || initial.Size() != size || initial.Mode().Perm()&0022 != 0 {
		return false
	}
	f, err := os.OpenFile(path, os.O_RDONLY|coderDigestFlags, 0)
	if err != nil {
		return false
	}
	defer f.Close()
	same := func(info os.FileInfo, err error) bool {
		return err == nil && os.SameFile(initial, info) && initial.Mode() == info.Mode() &&
			initial.Size() == info.Size() && initial.ModTime().Equal(info.ModTime()) && coderUnchanged(initial, info)
	}
	// Check the opened descriptor and its directory entry again after all
	// reads. A rename, truncation or in-place write invalidates this launch.
	return same(f.Stat()) && check(f) && same(f.Stat()) && same(os.Lstat(path))
}

func verifyCoderRanges(parent context.Context, f io.ReaderAt, size int64, digests []string) bool {
	if parent.Err() != nil || size <= 0 || len(digests) == 0 || size%int64(len(digests)) != 0 {
		return false
	}
	ctx, cancel := context.WithCancel(parent)
	defer cancel()
	width := size / int64(len(digests))
	workers := min(4, runtime.GOMAXPROCS(0), len(digests))
	var group sync.WaitGroup
	for worker := range workers {
		// Give each reader adjacent ranges for sequential SSD readahead.
		group.Go(func() {
			h := sha256.New()
			buf := make([]byte, min(width, 1<<20))
			first, end := worker*len(digests)/workers, (worker+1)*len(digests)/workers
			for i := first; i < end; i++ {
				h.Reset()
				for off := int64(i) * width; off < int64(i+1)*width; {
					if ctx.Err() != nil {
						return
					}
					block := buf[:min(int64(len(buf)), int64(i+1)*width-off)]
					if n, err := f.ReadAt(block, off); err != nil || n != len(block) {
						cancel()
						return
					}
					h.Write(block)
					off += int64(len(block))
				}
				if hex.EncodeToString(h.Sum(nil)) != digests[i] {
					cancel()
					return
				}
			}
		})
	}
	group.Wait()
	return ctx.Err() == nil
}
