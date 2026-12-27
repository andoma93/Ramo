package main

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math/big"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/zalando/go-keyring"
)

const service = "org.ramo.local.peer"
const protocol = "ramo/3"

var errIdentity = errors.New("unverified peer identity")

type identity struct {
	cert        tls.Certificate
	fingerprint string
	path        string
}
type record struct{ Seed, Certificate []byte }

func randomID() string {
	var b [16]byte
	rand.Read(b[:])
	return fmt.Sprintf("%X", b)
}
func validID(s string, n int) bool {
	if len(s) != n || strings.ToUpper(s) != s {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}
func fingerprint(cert []byte) string { return fmt.Sprintf("%X", sha256.Sum256(cert)) }

func generate() record {
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		panic("identity generation failed")
	}
	now := time.Now()
	template := &x509.Certificate{
		SerialNumber: new(big.Int).SetBytes(pub[:16]), Subject: pkix.Name{CommonName: "Ramo peer"},
		NotBefore: now.Add(-time.Hour), NotAfter: now.AddDate(5, 0, 0), KeyUsage: x509.KeyUsageDigitalSignature,
		ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth, x509.ExtKeyUsageServerAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, template, template, pub, priv)
	if err != nil {
		panic("certificate generation failed")
	}
	return record{priv.Seed(), der}
}

func validCert(c *x509.Certificate) bool {
	now := time.Now()
	return c.PublicKeyAlgorithm == x509.Ed25519 && c.SignatureAlgorithm == x509.PureEd25519 &&
		!now.Before(c.NotBefore) && now.Before(c.NotAfter) && !c.IsCA &&
		c.KeyUsage == x509.KeyUsageDigitalSignature && len(c.UnhandledCriticalExtensions) == 0 &&
		c.CheckSignature(c.SignatureAlgorithm, c.RawTBSCertificate, c.Signature) == nil
}
func loadRecord(r record) *identity {
	c, err := x509.ParseCertificate(r.Certificate)
	if err != nil || !validCert(c) || len(r.Seed) != ed25519.SeedSize {
		return nil
	}
	key := ed25519.NewKeyFromSeed(r.Seed)
	if !key.Public().(ed25519.PublicKey).Equal(c.PublicKey) {
		return nil
	}
	return &identity{cert: tls.Certificate{Certificate: [][]byte{r.Certificate}, PrivateKey: key, Leaf: c}, fingerprint: fingerprint(r.Certificate)}
}

func device() *identity {
	const account = "device-v2"
	data, err := keyring.Get(service, account)
	if errors.Is(err, keyring.ErrNotFound) {
		raw, _ := json.Marshal(generate())
		if keyring.Set(service, account, string(raw)) == nil {
			data, err = keyring.Get(service, account)
		}
	}
	var r record
	if err == nil && json.Unmarshal([]byte(data), &r) == nil {
		if d := loadRecord(r); d != nil {
			if p, err := os.UserConfigDir(); err == nil {
				dir := filepath.Join(p, "Ramo")
				if os.MkdirAll(dir, 0700) == nil {
					d.path = filepath.Join(dir, d.fingerprint+".json")
				}
			}
			return d
		}
	}
	// Never put private credentials on the filesystem or overwrite a locked item.
	return loadRecord(generate())
}

// Only public fingerprints and block decisions go into this per-identity file.
func (d *identity) peers() map[string]bool {
	db := make(map[string]bool)
	if d.path != "" {
		if raw, err := os.ReadFile(d.path); err == nil {
			if len(raw) > 1<<20 || json.Unmarshal(raw, &db) != nil || db == nil {
				return nil
			}
			for key := range db {
				if !validID(key, 64) {
					return nil
				}
			}
		} else if !os.IsNotExist(err) {
			return nil
		}
	}
	return db
}
func (d *identity) save(db map[string]bool) bool {
	if d.path == "" {
		return true
	}
	raw, err := json.Marshal(db)
	if err != nil || len(raw) > 1<<20 {
		return false
	}
	f, err := os.CreateTemp(filepath.Dir(d.path), ".pair-*")
	if err != nil {
		return false
	}
	defer os.Remove(f.Name())
	_, err = f.Write(raw)
	closed := f.Close()
	return err == nil && closed == nil && os.Rename(f.Name(), d.path) == nil
}

// Self-issued certificates have no DNS names or public CA. TLS verifies proof
// of possession. First contact can only enter review. All follow-up connections
// require the exact certificate approved on the control connection.
func (d *identity) config(server bool, pin string) *tls.Config {
	cfg := &tls.Config{Certificates: []tls.Certificate{d.cert}, MinVersion: tls.VersionTLS13,
		NextProtos: []string{protocol}, SessionTicketsDisabled: true,
		VerifyConnection: func(cs tls.ConnectionState) error {
			if cs.NegotiatedProtocol != protocol || len(cs.PeerCertificates) != 1 {
				return errIdentity
			}
			c := cs.PeerCertificates[0]
			if !validCert(c) || bytes.Equal(c.Raw, d.cert.Leaf.Raw) || (pin != "" && pin != fingerprint(c.Raw)) {
				return errIdentity
			}
			return nil
		}}
	if server {
		cfg.ClientAuth = tls.RequireAnyClientCert
	} else {
		cfg.InsecureSkipVerify = true // Custom verification above replaces public Web PKI.
	}
	return cfg
}
