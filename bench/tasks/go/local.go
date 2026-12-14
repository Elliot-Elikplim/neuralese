package main

import (
	"fmt"
	"os"
	"strconv"
)

func main() {
	n, _ := strconv.Atoi(os.Args[1])
	c := make(chan int, 64)
	res := make(chan int)
	go func() {
		s := 0
		for v := range c {
			s += v
		}
		res <- s
	}()
	go func() {
		for i := 0; i < n; i++ {
			c <- i
		}
		close(c)
	}()
	fmt.Println(<-res)
}
