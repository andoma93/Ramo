package modelstore

import (
	"io"
	"net/http"
	"os"
	"strings"
	"testing"
	"time"
)

func TestAssetRedirects(t *testing.T) {
	for _, host := range []string{"us.aws.cdn.hf.co", "eu.aws.cdn.hf.co", "us.aws.cdn.hf.co.example.org"} {
		req, err := http.NewRequest("GET", "https://"+host+"/model", nil)
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Referer", "https://huggingface.co/")
		err = newClient().CheckRedirect(req, nil)
		if (err == nil) != strings.HasSuffix(host, ".hf.co") || req.Header.Get("Referer") != "" {
			t.Fatal("unexpected redirect policy")
		}
	}
}

// Explicit opt-in checks the HTTPS path used by the desktop. Download the
// small config only. Never fetch shard bodies in this test.
func TestPinnedMetadata(t *testing.T) {
	if os.Getenv("RAMO_TEST_CATALOG_METADATA") != "1" {
		t.Skip("Requires access to the public model repositories.")
	}
	s := New("")
	s.client.Timeout = 30 * time.Second
	for _, m := range Catalog() {
		for _, asset := range m.Files {
			switch {
			case asset.Name == "config.json":
				r, err := s.download(t.Context(), m, asset)
				if err != nil {
					t.Fatalf("%s configuration unavailable", m.ID)
				}
				err = transfer(t.Context(), asset, r, io.Discard, func(int64) {}, nil)
				r.Close()
				if err != nil {
					t.Fatalf("%s configuration mismatch", m.ID)
				}
			case strings.HasSuffix(asset.Name, ".safetensors"):
				url := "https://huggingface.co/" + m.Repo + "/resolve/" + m.Revision + "/" + asset.Name
				req, err := http.NewRequestWithContext(t.Context(), http.MethodHead, url, nil)
				if err != nil {
					t.Fatal("invalid asset")
				}
				r, err := s.client.Do(req)
				if err != nil {
					t.Fatalf("%s shard metadata unavailable", m.ID)
				}
				r.Body.Close()
				if r.StatusCode != 200 || r.ContentLength >= 0 && r.ContentLength != asset.Size {
					t.Fatalf("%s shard metadata differs, HTTP %d", m.ID, r.StatusCode)
				}
			}
		}
		t.Logf("%s config and shard metadata verified", m.ID)
	}
}

// Import an existing local checkpoint into a private disposable directory.
// The test requires the model size plus 5 GiB free on the temp volume.
func TestOfflineQwenImport(t *testing.T) {
	source := os.Getenv("RAMO_TEST_QWEN_FOLDER")
	if source == "" {
		t.Skip("Select an existing, complete Qwen3 checkpoint to test offline import.")
	}
	root := t.TempDir()
	if err := os.Chmod(root, 0700); err != nil {
		t.Fatal("private storage unavailable")
	}
	const model = "qwen3-30b-a3b-4bit"
	store := New(root)
	start := time.Now()
	path, err := store.Import(t.Context(), model, source, nil)
	if err != nil || path == "" {
		t.Fatal("Unable to import the selected checkpoint. Check the revision, folder permissions and free space.")
	}
	t.Logf("verified private copy %s", time.Since(start))
	for _, test := range []struct {
		name  string
		store *Store
	}{{"same process", store}, {"fresh verifier", New(root)}} {
		start = time.Now()
		verified, err := test.store.Prepare(t.Context(), model, false, nil)
		if err != nil || verified != path {
			t.Fatal("offline verification failed")
		}
		t.Logf("%s verification %s", test.name, time.Since(start))
	}
}
