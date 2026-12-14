package main

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"sync"
)

func main() {
	n, _ := strconv.Atoi(os.Args[1])
	res := make([]int, n)
	var wg sync.WaitGroup
	wg.Add(n)
	for i := 0; i < n; i++ {
		go func(i int) { runtime.Gosched(); res[i] = i % 7; wg.Done() }(i)
	}
	wg.Wait()
	s := 0
	for _, v := range res {
		s += v
	}
	fmt.Println(s)
}
