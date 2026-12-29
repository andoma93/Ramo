package main

import (
	"bytes"
	"crypto/tls"
	"io"
	"net"
	"testing"
	"time"
)

// BenchmarkActivationRoundTrip measures one synchronous stage exchange on a
// warm loopback connection. The plain TCP control uses synthetic bytes only.
// Neither variant opens a model, touches device storage or runs inference.
func BenchmarkActivationRoundTrip(b *testing.B) {
	b.Run("TCP", func(b *testing.B) { benchmarkActivation(b, false) })
	b.Run("RamoTLS", func(b *testing.B) { benchmarkActivation(b, true) })
}

func benchmarkActivation(b *testing.B, secure bool) {
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		b.Fatal(err)
	}
	defer listener.Close()
	client, err := net.DialTimeout("tcp4", listener.Addr().String(), 5*time.Second)
	if err != nil {
		b.Fatal(err)
	}
	defer client.Close()
	server, err := listener.Accept()
	if err != nil {
		b.Fatal(err)
	}
	defer server.Close()
	listener.Close()
	if server.RemoteAddr().String() != client.LocalAddr().String() {
		b.Fatal("unexpected loopback client")
	}
	if secure {
		requester, provider := loadRecord(generate()), loadRecord(generate())
		client = tls.Client(client, requester.config(false, provider.fingerprint))
		server = tls.Server(server, provider.config(true, requester.fingerprint))
	}

	// A real phase-2 header, 2048 BF16 ones and a successful token reply.
	request := append(largeModels[4].header(2, 16, 0), bytes.Repeat([]byte{0x80, 0x3f}, stageRowBytes/2)...)
	response := []byte{1, 4, 0, 0, 0}
	done := make(chan error, 1)
	go func() {
		defer server.Close()
		for {
			body, err := readExpert(server, 0)
			if err != nil {
				done <- err
				return
			}
			if !bytes.Equal(body, request) {
				done <- errProtocol
				return
			}
			if err := writeExpert(server, response); err != nil {
				done <- err
				return
			}
		}
	}()
	defer func() {
		client.Close()
		if err := <-done; err != io.EOF {
			b.Error(err)
		}
	}()

	exchange := func() {
		if err := writeExpert(client, request); err != nil {
			b.Fatal(err)
		}
		reply, err := readExpert(client, len(response))
		if err != nil {
			b.Fatal(err)
		}
		if !bytes.Equal(reply, response) {
			b.Fatal("unexpected token reply")
		}
	}
	// Include record handling in the measurement, excluding TLS setup and
	// the initial small records. Throughput counts activation bytes only.
	for range 64 {
		exchange()
	}
	b.SetBytes(stageRowBytes)
	b.ReportAllocs()
	for b.Loop() {
		exchange()
	}
}
