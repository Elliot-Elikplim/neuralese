// The Go side of bench/http: net/http answering GET /hello with "hello\n" (text/plain).
package main

import (
	"net/http"
	"os"
)

func main() {
	http.HandleFunc("/hello", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("content-type", "text/plain; charset=utf-8")
		w.Write([]byte("hello\n"))
	})
	http.ListenAndServe(":"+os.Args[1], nil)
}
