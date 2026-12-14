package main

import (
	"fmt"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

func main() {
	n, _ := strconv.Atoi(os.Args[1])
	var done int64
	var wg sync.WaitGroup
	wg.Add(n)
	for i := 0; i < n; i++ {
		go func(i int) {
			for k := 0; k < 3; k++ {
				time.Sleep(time.Duration(1+(i*7+k)%20) * time.Millisecond)
			}
			atomic.AddInt64(&done, 1)
			wg.Done()
		}(i)
	}
	wg.Wait()
	fmt.Println(done)
}
