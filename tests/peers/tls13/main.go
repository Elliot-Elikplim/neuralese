// A TLS 1.3 server on Go's crypto/tls, the peer for tests/std/test_tls_interop.py.
//
// It listens on 127.0.0.1, prints its port, and for each connection prints one line: "OK <suite> <alpn> <peer
// certs>" after a handshake, or "ERR <message>". Then it echoes exactly -echo bytes back and closes the connection
// with close_notify.
package main

import (
	"bufio"
	"crypto/tls"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"strings"
)

var curveNames = map[string]tls.CurveID{
	"X25519MLKEM768": tls.X25519MLKEM768,
	"x25519":         tls.X25519,
	"P256":           tls.CurveP256,
}

func main() {
	certFile := flag.String("cert", "", "certificate chain, PEM")
	keyFile := flag.String("key", "", "private key, PEM")
	curves := flag.String("curves", "", "comma-separated key exchange groups, best first (empty: Go's default)")
	alpn := flag.String("alpn", "", "comma-separated application protocols")
	echo := flag.Int64("echo", 0, "bytes to echo back")
	clientAuth := flag.Bool("request-client-cert", false, "send a CertificateRequest")
	flag.Parse()

	cert, err := tls.LoadX509KeyPair(*certFile, *keyFile)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	cfg := &tls.Config{Certificates: []tls.Certificate{cert}, MinVersion: tls.VersionTLS13}
	if *curves != "" {
		for _, c := range strings.Split(*curves, ",") {
			id, ok := curveNames[c]
			if !ok {
				fmt.Fprintln(os.Stderr, "unknown curve", c)
				os.Exit(1)
			}
			cfg.CurvePreferences = append(cfg.CurvePreferences, id)
		}
	}
	if *alpn != "" {
		cfg.NextProtos = strings.Split(*alpn, ",")
	}
	if *clientAuth {
		cfg.ClientAuth = tls.RequestClientCert
	}
	ln, err := tls.Listen("tcp", "127.0.0.1:0", cfg)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	out := bufio.NewWriter(os.Stdout)
	fmt.Fprintln(out, ln.Addr().(*net.TCPAddr).Port)
	out.Flush()
	for {
		c, err := ln.Accept()
		if err != nil {
			return
		}
		tc := c.(*tls.Conn)
		if err := tc.Handshake(); err != nil {
			fmt.Fprintln(out, "ERR", err)
			out.Flush()
			c.Close()
			continue
		}
		st := tc.ConnectionState()
		proto := st.NegotiatedProtocol
		if proto == "" {
			proto = "-"
		}
		fmt.Fprintln(out, "OK", tls.CipherSuiteName(st.CipherSuite), proto, len(st.PeerCertificates))
		out.Flush()
		if *echo > 0 {
			if _, err := io.CopyN(tc, tc, *echo); err != nil {
				fmt.Fprintln(out, "ECHO", err)
				out.Flush()
			}
		}
		tc.Close()
	}
}
