package modelstore

import (
	"context"
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"errors"
	"io"
	"net"
	"net/http"
	"os"
	"time"
)

const (
	partial = ".ramo-download.part"
	reserve = 5 << 30
)

var (
	errTransfer = errors.New("model download failed")
	errSpace    = errors.New("insufficient free disk space to keep a 5 GiB reserve")
)

func newClient() *http.Client {
	return &http.Client{
		Timeout: 6 * time.Hour,
		Transport: &http.Transport{
			TLSClientConfig:    &tls.Config{MinVersion: tls.VersionTLS12},
			DialContext:        (&net.Dialer{Timeout: 15 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
			DisableCompression: true, TLSHandshakeTimeout: 15 * time.Second, ResponseHeaderTimeout: 45 * time.Second,
			IdleConnTimeout: 90 * time.Second, MaxResponseHeaderBytes: 1 << 20,
		},
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) > 5 || req.URL.Scheme != "https" || req.URL.User != nil {
				return errTransfer
			}
			// HF resolves public assets to a signed CDN URL. Never forward a
			// signed URL in a Referer header or include it in returned errors.
			req.Header.Del("Referer")
			switch req.URL.Host {
			case "huggingface.co", "cas-bridge.xethub.hf.co", "cdn-lfs.huggingface.co",
				"cdn-lfs.hf.co", "cdn-lfs-us-1.hf.co", "cdn-lfs-eu-1.hf.co",
				"us.aws.cdn.hf.co", "eu.aws.cdn.hf.co":
				return nil
			}
			return errTransfer
		},
	}
}

// transfer is bounded by the manifest, including for chunked responses. The
// extra byte detects oversized bodies without writing it to disk.
func transfer(ctx context.Context, file File, src io.Reader, dst io.Writer, progress func(int64), check func(int64) error) error {
	sum := sha256.New()
	buf := make([]byte, 512<<10)
	var done int64
	for done < file.Size {
		if err := ctx.Err(); err != nil {
			return err
		}
		if check != nil && done%(64<<20) == 0 {
			if err := check(done); err != nil {
				return err
			}
		}
		part := buf[:min(int64(len(buf)), file.Size-done)]
		if _, err := io.ReadFull(src, part); err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
				return errInvalid
			}
			return errTransfer
		}
		if _, err := dst.Write(part); err != nil {
			return err
		}
		sum.Write(part)
		done += int64(len(part))
		if done%(8<<20) == 0 && done < file.Size {
			progress(done)
		}
	}
	if _, err := io.ReadFull(src, buf[:1]); err != io.EOF || hex.EncodeToString(sum.Sum(nil)) != file.SHA256 {
		return errInvalid
	}
	return ctx.Err()
}

func (s *Store) download(ctx context.Context, m Model, file File) (io.ReadCloser, error) {
	url := "https://huggingface.co/" + m.Repo + "/resolve/" + m.Revision + "/" + file.Name
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, errTransfer
	}
	req.Header.Set("Accept-Encoding", "identity")
	resp, err := s.client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, errTransfer
	}
	if resp.StatusCode != http.StatusOK || resp.ContentLength >= 0 && resp.ContentLength != file.Size ||
		resp.Header.Get("Content-Encoding") != "" && resp.Header.Get("Content-Encoding") != "identity" {
		resp.Body.Close()
		return nil, errTransfer
	}
	return resp.Body, nil
}

// Network and offline sources use the same free-space, size, digest and
// publication checks. There is no fallback between them.
func (s *Store) install(ctx context.Context, dir *os.Root, m Model, file File, remaining int64, progress func(int64), source assetSource) error {
	check := func(done int64) error {
		free, err := s.free(dir.Name())
		if err != nil || free < reserve+remaining-done {
			return errSpace
		}
		return nil
	}
	if err := check(0); err != nil {
		return err
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	body, err := source(ctx, m, file)
	if err != nil {
		return err
	}
	defer body.Close()
	tmp, err := dir.OpenFile(partial, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	published := false
	defer func() {
		tmp.Close()
		if !published {
			dir.Remove(partial)
		}
	}()
	// A stalled response must not hold the download slot for six hours.
	timer := time.AfterFunc(90*time.Second, cancel)
	defer timer.Stop()
	err = transfer(ctx, file, body, tmp, func(n int64) { timer.Reset(90 * time.Second); progress(n) }, check)
	timer.Stop()
	if err != nil {
		return err
	}
	if err := tmp.Sync(); err != nil {
		return err
	}
	before, err := stamp(tmp)
	if err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if _, err := regular(dir, file.Name, true); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	staged, closed, err := inspect(dir, partial, true)
	if err != nil {
		return err
	}
	staged.Close()
	// Windows finalizes last-write timestamps on closing the writing handle.
	if before.device != closed.device || before.inode != closed.inode || before.size != closed.size {
		return errUnsafe
	}
	if err := dir.Rename(partial, file.Name); err != nil {
		return err
	}
	published = true
	f, after, err := inspect(dir, file.Name, true)
	if err != nil {
		return err
	}
	f.Close()
	// Rename updates change time. All other file metadata must match.
	closed.changed = after.changed
	if closed != after || after.size != file.Size {
		return errUnsafe
	}
	s.verified[assetKey{m.ID, file}] = after
	return nil
}
