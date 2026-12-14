package main

import (
	"fmt"
	"os"
	"strconv"
	"sync"
)

func main() {
	n, _ := strconv.Atoi(os.Args[1])
	c := make(chan int, 64)
	var senders sync.WaitGroup
	for w := 0; w < 4; w++ {
		senders.Add(1)
		go func() {
			for i := 0; i < n/4; i++ {
				c <- i
			}
			senders.Done()
		}()
	}
	sums := make(chan int, 100)
	for k := 0; k < 100; k++ {
		go func() {
			s := 0
			for v := range c {
				s += v
			}
			sums <- s
		}()
	}
	senders.Wait()
	close(c)
	s := 0
	for k := 0; k < 100; k++ {
		s += <-sums
	}
	fmt.Println(s)
}
