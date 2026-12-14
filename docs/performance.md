# Performance

Measured on 12 December 2026 in a cloud container: Intel Xeon with AVX-512, 4 threads, gcc 13.3, Python 3.13.
Numbers are wall-clock times including process start, best of 3 runs. Rerun them with the commands below; results
on other machines will differ.

## Programs

`bin/neuralese run bench/programs/run.nls` (or `make bench`) builds each program in `bench/programs/` and runs it next to the same algorithm in
Python and, where one exists, in C.

| Program | Neuralese | C, gcc -O2 | Python 3.13 |
|---|---|---|---|
| Recursive fib(32) | 9 ms | 4 ms | 192 ms |
| Prime sieve to 5 million (a list of 5M bools) | 23 ms | 16 ms | 722 ms |
| 300k structs with strings and lists, 200k splits | 97 ms | | 339 ms |
| 1M string-keyed counts, 1M int inserts, 500k removes, 1M lookups | 177 ms | | 469 ms |
| map, filter and fold over 2M ints with closures; sort 200k by a key | 50 ms | | 341 ms |

Neuralese is 21 to 31 times faster than Python on arithmetic and loops, and about 3 times faster on work dominated by
strings and maps, where Python spends its time in its own C code. It is 1.4 to 2.3 times slower than plain C while
checking every integer operation for overflow and every index for range.

## JSON

`bin/neuralese run bench/json/run.nls` writes and reads the same documents with `std.json`, Python's `json` module (its encoder
and decoder are written in C), Node 22's `JSON` (V8, written in C++) and Rust's `serde_json` 1.0.157 (rustc 1.97,
release build with LTO), the last both as an untyped `serde_json::Value` tree and as a typed struct that serde derives
code for. Each record is an object with an int, a string, a float, a bool and a three-element array; every program
writes text of exactly the same size. Times are for writing and reading only, best of five in one process, measured
on 13 December 2026 on the machine above. Repeated runs vary by 10 to 20 percent.

| Records (text size) | Neuralese | Python json | Node JSON | Rust serde Value | Rust serde struct |
|---|---|---|---|---|---|
| 1,000 (0.1 MB) | 0.7 / 0.9 ms | 1.4 / 1.1 ms | 0.4 / 0.7 ms | 0.1 / 0.6 ms | 0.1 / 0.2 ms |
| 50,000 (4.6 MB) | 28 / 35 ms | 40 / 44 ms | 17 / 26 ms | 12 / 38 ms | 4.5 / 11 ms |
| 500,000 (47.5 MB) | 351 / 361 ms | 480 / 550 ms | 229 / 366 ms | 119 / 362 ms | 56 / 162 ms |

Each cell is write / read. Writing builds a list of pieces and joins them once; compact output builds no padding
strings, each distinct key is quoted once, and strings with nothing to escape are copied in one step. The `cargo` step runs only where Rust is installed and downloads `serde` and `serde_json`
from crates.io the first time.

## Memory allocation

Strings, closures and map headers of up to 256 bytes come from per-thread free lists in 16 size classes, refilled
64 KB at a time (`nls_alloc` in `src/neuralese/runtime/nls_core.h`); larger objects, list headers and the element
arrays of lists and maps use malloc. List headers stay on malloc because gcc then knows that a list's header and its
elements never overlap, so a loop that writes elements keeps the length and data pointer in registers. Sanitized
builds, and builds with `-DNLS_NO_POOL`, use malloc for everything.

Instructions counted with `valgrind --tool=callgrind` on the programs in `bench/programs/`, with the pool and with
`-DNLS_NO_POOL`, and wall-clock time as the best of 25 interleaved runs:

| Program | malloc only | with the pool |
|---|---|---|
| Prime sieve to 5 million | 148.3M instructions, 25.7 ms | 148.3M instructions, 25.8 ms |
| 300k structs with strings and lists | 1,299M, 110 ms | 916M, 91 ms |
| Maps | 1,618M, 205 ms | 1,317M, 199 ms |
| Closures | 370.9M, 50.6 ms | 370.5M, 47.3 ms |

The free lists reuse memory but do not return it to the operating system before the program ends.

With threads each thread has its own heap. A block keeps the number of the heap that made it in its header; a block
freed by another thread goes onto that heap's remote list with one atomic compare-and-swap, and the owning thread
takes the whole list back when one of its free lists is empty. Memory therefore returns to the thread that
allocates it: in `tests/runtime/alloc_threads.c`, where consumer threads free every string producer threads make, ten
runs of 1.6 million strings need about twice the chunks of the first run, not ten times. A thread that ends leaves its
heap for the next thread. This code is compiled only into programs that use threads; a program without threads gets
the single-thread allocator above, instruction for instruction.

## Threads

`python bench/threads/run.py` runs each program in `bench/threads/` with 1, 2 and 4 threads (up to the processors
the machine has). When rustc is installed it also runs the same programs written in Rust with `std::thread`
(`bench/threads/rust/`, built with `-C opt-level=3`), with the same split of work. Every run, in both languages,
prints the same answer. Best of three, measured on 13 December 2026 on the machine above (4 processors), Rust 1.97.
Run-to-run differences on this machine are around 10 percent.

Work split across threads:

| Program | Language | 1 thread | 2 threads | 4 threads | 4 threads vs 1 |
|---|---|---|---|---|---|
| Sum of (i * i) mod 1000003 for i below 400 million | Neuralese | 462 ms | 234 ms | 126 ms | 3.7x |
| | Rust | 307 ms | 197 ms | 106 ms | 2.9x |
| Primes below 200 million, segmented sieve | Neuralese | 812 ms | 410 ms | 213 ms | 3.8x |
| | Rust | 379 ms | 218 ms | 112 ms | 3.4x |
| 16 million small strings made and freed | Neuralese | 538 ms | 283 ms | 158 ms | 3.4x |
| | Rust | 643 ms | 996 ms | 481 ms | 1.3x |

Threads working on one shared thing (the columns are the number of sending or counting threads):

| Program | Language | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 4 million ints through one channel holding 1024, to one receiver | Neuralese | 94 ms | 524 ms | 815 ms |
| | Rust (`mpsc::sync_channel`) | 72 ms | 1150 ms | 675 ms |
| 4 million increments each of one `Mutex<int>` and one `Atomic` | Neuralese | 78 ms | 269 ms | 260 ms |
| | Rust (`Mutex<i64>`, `AtomicI64`) | 75 ms | 490 ms | 797 ms |

(These two rows were run again after the channel change in stage 2 of tasks; the runs before it were 101, 517 and
912 ms for the channel and 92, 302 and 249 ms for the counters. Runs with 2 and 4 threads vary by up to a third from
one run to the next on this machine.)

The Rust programs use Rust's default allocator, the system malloc (glibc here). A bounded channel takes its slots
with compare-and-swap and no lock; an unbounded channel uses a lock.

Each thread allocates from its own heap and keeps reference counts without atomic instructions, so the string loop
scales like the arithmetic. Code that allocates runs 1.2 percent more instructions in a program that uses threads
(the check, on each free, of which heap a block belongs to: 24.21 billion against 23.92 billion for the string loop
on one thread under cachegrind). Wall-clock differences between the two were within run-to-run noise.

## Tasks

`python bench/tasks/run.py` runs each program in `bench/tasks/` and, when Go is installed, the same program written
with goroutines (`bench/tasks/go/`). Neuralese tasks run on one thread, so Go runs once with `GOMAXPROCS=1`, and once
on all processors where the program has no shared counter. Best of three wall-clock runs, peak memory of that run
(measured through a small C launcher, so the Python process that starts the program is not counted), measured on 13
December 2026 on the machine above (4 processors), Go 1.24.7. Every run prints the same answer.

| Program | Neuralese tasks | Go, 1 thread | Go, 4 processors |
|---|---|---|---|
| Start 100,000 tasks, then await each (none waits) | 20 ms, 22.2 MB | 115 ms, 87.4 MB | 63 ms, 7.5 MB |
| 100,000 tasks alive at once (each gives way once) | 507 ms, 414.8 MB | 179 ms, 117.8 MB | 91 ms, 9.4 MB |
| Two tasks giving way to each other 1,000,000 times each | 37 ms, 1.9 MB | 212 ms, 1.8 MB | |
| 10,000 tasks sleeping 1 to 20 ms three times | 87 ms, 45.2 MB | 90 ms, 28.5 MB | 81 ms, 27.0 MB |
| 1,000,000 ints from one task to another through a channel of 64 | 32 ms, 1.9 MB | 49 ms, 1.8 MB | 52 ms, 1.8 MB |
| 100,000 round trips between a task and a thread over two channels of 1 | 102 ms, 2.0 MB | 42 ms, 1.8 MB | 37 ms, 1.8 MB |
| 1,000,000 ints from 4 threads into a channel of 64, received by 100 tasks | 637 ms, 2.9 MB | 49 ms, 2.0 MB | 185 ms, 2.1 MB |

A task gets its stack when it first runs, so tasks that end without waiting reuse one stack between them (the first
row). A task that waits holds its stack: at least one 4 KiB page, which the system fills on first touch, so 100,000
waiting tasks take about 415 MB and most of the time in the second row is those page faults. Go starts a goroutine
with a 2 KiB stack and grows it by copying, which C code cannot do. The sleeping row is bound by the sleeps.

The last two rows cross threads. In Neuralese the other side is a real thread (`spawn`): when a task waits on a
channel, the thread that sends to it puts the task on its scheduler's list with compare-and-swap and, if that thread is
asleep, writes to its eventfd, which costs system calls that Go's scheduler mostly avoids by keeping the goroutines on
its own threads. The last row is bound by the 4 sending threads, which wait on the full channel as threads (a futex
wake for every value taken, as in the threads table above); Go with one thread runs the senders as goroutines too, so
nothing there waits on the system at all.

Every function in a program that uses tasks starts with a check that its stack has room (one load and one compare).
`fib(35)` takes 44 ms in a program without tasks, 46 ms with the checks, and 49 ms run inside a task.

## HTTP server

`python bench/http/run.py` starts each server and drives it with a load generator written in Go
(`bench/http/go/load`): 64 connections sending `GET /hello` one after another with keep-alive; the same with 10,000
more connections open and idle, the server's memory read during the run; and 32 clients opening a new connection for
every request. Each figure is the best of three 4-second runs. Servers on one processor are pinned to CPU 0 with the
load on CPUs 1 to 3; servers on two are pinned to CPUs 0 and 1 with the load on 2 and 3, which is why their new
connection rates are lower. Measured on 13 December 2026 on the machine above (4 processors), Go 1.24.7, tokio 1
with httparse.

| Server | Keep-alive req/s | With 10,000 idle, req/s | Memory with 10,000 idle | New connections/s |
|---|---|---|---|---|
| Neuralese, a task per connection, 1 process | 166,880 | 178,523 | 83.5 MB | 61,176 |
| Neuralese, the earlier event loop, 1 process | 158,800 | 158,832 | 3.3 MB | 53,718 |
| Go net/http, `GOMAXPROCS=1` | 60,962 | 56,813 | 221.3 MB | 35,330 |
| Rust tokio, current-thread runtime | 227,508 | 232,503 | 49.3 MB | 61,300 |
| Neuralese, a task per connection, 2 processes | 297,507 | 296,022 | 46.0 MB | 38,264 |
| Go net/http, `GOMAXPROCS=2` | 134,410 | 121,769 | 257.5 MB | 40,003 |
| Rust tokio, 2 threads | 246,136 | 245,776 | 49.7 MB | 46,054 |

The Neuralese and tokio servers both read the whole request head; the Neuralese one also builds a `Request` with a
map of headers and a `Response` for every request, as a program's handler sees them, and the tokio one writes a
fixed answer. Go's net/http does the most work per request of the three.

An idle connection costs the Neuralese task server about 8 KB: the pages of the task's stack that it has touched
(at least one 4 KiB page; see Tasks above) and its entry in the scheduler. The event loop kept only two empty
strings per connection. The first version of the task server registered the socket in epoll again on every wait
(one more system call per request) and served 146,000 requests a second; adding each socket once, edge-triggered,
brought it to the figures above.

## Tensor kernels

`python bench/kernels/bench.py` (needs NumPy and the NLZ reference interpreter) compares the kernel C back end with
hand-written NumPy and the NLZ interpreter. Results are written to `bench/kernels/results.json`.

| Kernel | NLZ interpreter | NumPy by hand | Neuralese C |
|---|---|---|---|
| Small network training itself, 32x4 -> 16 -> 3, 200 steps | 15.4 ms | 2.9 ms | 0.66 ms |
| Larger network, 256x64 -> 128 -> 10, 50 steps | 11.3 ms | 7.3 ms | 9.7 ms |
| One 512x512 matrix product | 0.49 ms | 0.48 ms | 0.54 ms |

Matrix products in GFLOP/s, best of 15, each library alone in its own process:

| n x n x n | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| Neuralese (`src/neuralese/runtime/nls_gemm.c`) | 351 | 588 | 642 | 596 | 595 |
| NumPy with OpenBLAS | 425 | 571 | 635 | 685 | 710 |

The packed, register-blocked, threaded kernel with an AVX-512 inner loop matches OpenBLAS at 512 and 1024 and
reaches 83 to 87 percent of it at the other sizes. Cache blocking over M and N for the largest sizes is still to do.

Tensor matrix products (`x @ y` on CPU tensors, `nls_tensor.h`), Neuralese time divided by NumPy with OpenBLAS
0.3.34 time, both on the 4 threads, middle of 3 runs (decision 0043 has more shapes):

| m x n x k | 128^3 | 1024^3 | 4096^3 | 256 x 8192 x 256 | 1 x 4096 x 4096 | 17 x 1000 x 513 |
|---|---|---|---|---|---|---|
| f32 | 0.56 | 0.98 | 1.09 | 0.89 | 0.89 | 0.77 |
| f64 | 0.46 | 1.05 | 1.09 | 1.07 | 0.95 | 0.95 |

Kernels that call `barrier()` run on CPU tensors with a block's threads taking turns on one thread (decision 0044):
std.nn's RMSNorm on 256 rows of 256 takes 23 ms (9.2 s with a system thread per GPU thread), and 1024 blocks of 1024
threads through 12 barriers each take 0.7 s.

## Data loading

Measured on 13 December 2026, same container: 4 threads, 15.7 GB memory, PyTorch 2.15.0 (CPU, from PyPI), pandas
from PyPI. Rerun with `python bench/data/run.py` (CSV) and `python bench/data/loader_run.py /tmp/nldbench` (loaders;
it writes about 20 GB of test data there).

Reading a CSV file of 1 million rows into typed columns (`python bench/data/run.py`):

| Reader | ms |
|---|---|
| `data.read_csv`, 4 threads | 136 to 164 |
| `data.read_csv`, 1 thread | 227 |
| pandas `read_csv` | 475 to 489 |
| Python `csv` module | 1,536 to 1,661 |
| `data.open` on the same data as a `.nld` file, then one column | 4.3 to 4.8 |

Parsed floats are bit-exact with Python's `float()`.

Loaders. Dataset A is one file of 1 million rows, `x: f32[128]` and `y: i64` (520 MB, fits in memory). Dataset B is
24 shards of 65,536 rows, `x: f32[3, 32, 32]` and `y: i64` (19.3 GB, larger than memory). Each loader sums `y` over
every batch and the runner checks the total. `mmap` reads a mapped file; `pread` reads with `pread` calls into the
batch buffer. PyTorch "memory" is a `TensorDataset` over tensors in memory; PyTorch "memmap" is a dataset over
`numpy.memmap` views of the same `.nld` columns, batched by a `BatchSampler`, with `persistent_workers`. Warm runs
time the second of two epochs. Cold runs drop the files from the page cache first (`posix_fadvise(DONTNEED)`, checked
with `mincore`), time the first epoch with worker start included, and give the median of three.

A, warm, batch 256, one epoch in ms:

| Loader | in order, 0 workers | in order, 4 workers | shuffled, 0 workers | shuffled, 4 workers |
|---|---|---|---|---|
| std.data mmap | 43 | 93 | 110 | 90 |
| std.data pread | 75 | 87 | 1,122 | 447 |
| PyTorch memory | 3,276 | 5,040 | 3,680 | 4,911 |
| PyTorch memmap | 238 | 4,383 | 437 | 4,494 |

A, cold, batch 256, one epoch in ms:

| Loader | in order, 0 workers | in order, 4 workers | shuffled, 0 workers | shuffled, 4 workers |
|---|---|---|---|---|
| std.data mmap | 230 | 306 | 422 | 408 |
| std.data pread | 161 | 187 | 1,361 | 649 |
| PyTorch memmap | 478 | 4,252 | 855 | 4,673 |

B, cold, batch 64, 4 workers, the first batches of an epoch in ms:

| Loader | in order, 2,000 batches | shuffled, 300 batches | `shard_shuffle: 2`, one group, 2,048 batches |
|---|---|---|---|
| std.data mmap | 895 | 1,147 | 975 (1,009 without read-ahead) |
| std.data pread | 725 | 425 | 883 (1,942 without read-ahead) |
| PyTorch memmap | 2,550 | 1,445 | |

What the numbers say:

- With the file in the page cache, mapping wins: a row is a `memcpy` from the mapping, where `pread` costs a system
  call per row when shuffled.
- From disk, in order, the two are within 30 percent of each other; `pread` is ahead in these runs. Shuffled from disk
  on a file that fits in memory, mapping wins because the loader reads the whole file ahead with a reader thread before
  the shuffled reads reach it (`/proc/meminfo` decides whether it fits).
- On the 19.3 GB dataset, `pread` wins when shuffled: each row is one read of its own size, while a page fault on a
  mapping reads more than the row. `shard_shuffle` keeps reads inside a group of files, which the reader thread reads
  ahead; that halves the `pread` time and makes both modes close to the in-order speed.
- Both modes stay behind one API (`data.open(path)` maps, `data.open_read(path)` reads), with the same results. The
  default is to map; for datasets larger than memory read with `pread` and use `shard_shuffle`.
- With 4 workers, the warm in-order loop is slower than with none (93 against 43 ms). Each batch is a new buffer and
  the first touch of its pages costs page faults; with `MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_` raised
  it drops to 63 ms. Reusing batch buffers needs tensors whose storage the loader owns and gets back on release.
- PyTorch with workers pays for sending each batch between processes; with 0 workers its memory-mapped dataset is
  5 to 6 times slower than std.data mapped, and the `TensorDataset` indexes row by row.
- Disk times vary between runs (B in order with mapping measured 907 and 1,979 ms in earlier runs); the cold numbers
  are a median of three on one machine.

`NEURALESE_DATA_READAHEAD=0` turns the reader thread off.
