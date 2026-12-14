// Load for bench/http: `conns` connections each send GET requests one after another (keep-alive) for `secs`
// seconds and count the answers. With -close, each request opens a new connection (connections per second).
// With -idle N, N more connections are opened first and left idle for the whole run. Prints one line:
// "requests <n> errors <e> seconds <s>".
package main

import (
	"bufio"
	"bytes"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

func readResponse(r *bufio.Reader) error {
	n := -1
	for {
		line, err := r.ReadSlice('\n')
		if err != nil {
			return err
		}
		if len(line) <= 2 {
			break
		}
		if len(line) > 16 && bytes.EqualFold(line[:15], []byte("content-length:")) {
			v, err := strconv.Atoi(string(bytes.TrimSpace(line[15:])))
			if err != nil {
				return err
			}
			n = v
		}
	}
	if n < 0 {
		return fmt.Errorf("no content-length")
	}
	_, err := r.Discard(n)
	return err
}

func main() {
	addr := flag.String("addr", "127.0.0.1:8080", "server")
	conns := flag.Int("conns", 64, "connections")
	secs := flag.Float64("secs", 5, "seconds")
	closeEach := flag.Bool("close", false, "a new connection for every request")
	idle := flag.Int("idle", 0, "idle connections held open")
	path := flag.String("path", "/hello", "the path to request")
	flag.Parse()

	var held []net.Conn
	for i := 0; i < *idle; i++ {
		c, err := net.Dial("tcp", *addr)
		if err != nil {
			fmt.Fprintln(os.Stderr, "idle connection:", err)
			os.Exit(1)
		}
		held = append(held, c)
	}
	if *idle > 0 {
		time.Sleep(200 * time.Millisecond)
	}
	keep := []byte("GET " + *path + " HTTP/1.1\r\nhost: bench\r\n\r\n")
	once := []byte("GET " + *path + " HTTP/1.1\r\nhost: bench\r\nconnection: close\r\n\r\n")
	var total, errs atomic.Int64
	stop := time.Now().Add(time.Duration(*secs * float64(time.Second)))
	var wg sync.WaitGroup
	start := time.Now()
	for i := 0; i < *conns; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if *closeEach {
				for time.Now().Before(stop) {
					c, err := net.Dial("tcp", *addr)
					if err != nil {
						errs.Add(1)
						continue
					}
					c.Write(once)
					if err := readResponse(bufio.NewReader(c)); err != nil {
						errs.Add(1)
					} else {
						total.Add(1)
					}
					io.Copy(io.Discard, c)
					c.Close()
				}
				return
			}
			c, err := net.Dial("tcp", *addr)
			if err != nil {
				errs.Add(1)
				return
			}
			defer c.Close()
			r := bufio.NewReaderSize(c, 65536)
			for time.Now().Before(stop) {
				if _, err := c.Write(keep); err != nil {
					errs.Add(1)
					return
				}
				if err := readResponse(r); err != nil {
					errs.Add(1)
					return
				}
				total.Add(1)
			}
		}()
	}
	wg.Wait()
	el := time.Since(start).Seconds()
	for _, c := range held {
		c.Close()
	}
	fmt.Printf("requests %d errors %d seconds %.3f\n", total.Load(), errs.Load(), el)
}
