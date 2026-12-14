// A TLS 1.3 client on Go's crypto/tls, the peer for tests/std/test_tls_server.py.
//
// It connects to -addr, checks the server's certificate against -roots for -name, sends -send bytes, reads the same
// number back, and prints one line: "OK <suite> <alpn> <echoed>" or "ERR <message>".
package main

import (
	"bytes"
	"crypto/tls"
	"crypto/x509"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"
)

var curveNames = map[string]tls.CurveID{
	"X25519MLKEM768": tls.X25519MLKEM768,
	"x25519":         tls.X25519,
	"P256":           tls.CurveP256,
}

func main() {
	addr := flag.String("addr", "", "host:port")
	name := flag.String("name", "localhost", "the server name to check")
	roots := flag.String("roots", "", "trusted roots, PEM")
	curves := flag.String("curves", "", "comma-separated key exchange groups, best first (empty: Go's default)")
	alpn := flag.String("alpn", "", "comma-separated application protocols")
	send := flag.Int("send", 0, "bytes to send and read back")
	keyUpdate := flag.Bool("max-version-12", false, "offer TLS 1.2 only")
	flag.Parse()

	pool := x509.NewCertPool()
	pemData, err := os.ReadFile(*roots)
	if err != nil || !pool.AppendCertsFromPEM(pemData) {
		fmt.Println("ERR cannot read the roots")
		return
	}
	cfg := &tls.Config{RootCAs: pool, ServerName: *name, MinVersion: tls.VersionTLS12}
	if *keyUpdate {
		cfg.MaxVersion = tls.VersionTLS12
	}
	if *curves != "" {
		for _, c := range strings.Split(*curves, ",") {
			cfg.CurvePreferences = append(cfg.CurvePreferences, curveNames[c])
		}
	}
	if *alpn != "" {
		cfg.NextProtos = strings.Split(*alpn, ",")
	}
	c, err := tls.Dial("tcp", *addr, cfg)
	if err != nil {
		fmt.Println("ERR", err)
		return
	}
	defer c.Close()
	c.SetDeadline(time.Now().Add(20 * time.Second))
	st := c.ConnectionState()
	proto := st.NegotiatedProtocol
	if proto == "" {
		proto = "-"
	}
	sent := make([]byte, *send)
	for i := range sent {
		sent[i] = byte(i*13 + i/97)
	}
	echoed := true
	if *send > 0 {
		go c.Write(sent)
		got := make([]byte, *send)
		if _, err := io.ReadFull(c, got); err != nil {
			fmt.Println("ERR", err)
			return
		}
		echoed = bytes.Equal(got, sent)
	}
	fmt.Println("OK", tls.CipherSuiteName(st.CipherSuite), proto, echoed)
}
