# 0009. Async: tasks on each thread, with no async functions

Date: 2026-12-13. Status: proposed.

## Context

Threads, channels, `Mutex` and `Atomic` are in the language. A thread costs a kernel thread and a few megabytes of
reserved stack, so one thread per connection or per waiting job does not reach the numbers a server needs: tens of
thousands of open connections, most of them idle at any moment. `std.http` already runs an epoll loop by hand inside
its server, and every program that wants to wait on several sockets, timers or channels at once would have to do the
same.

Decision 0006 already uses one new expression for this, `.await`, on a call that returns later
(`load_todos().await`), and decision 9 there needs jobs to run beside requests in one server. This record decides
what a task is, how waiting works, and how it maps to the C and JavaScript back ends.

## Decision

### What a program looks like

```
import std.http
import std.os

fn status(url: str) -> int {
    match http.get(url) {
        Ok(r) => return r.status
        Err(e) => return 0
    }
}

fn fetch_all(urls: [str]) -> [int] {
    var ts: [Task<int>] = []
    for u in urls {
        ts.push(task(fn() => status(u)))             # starts now, runs whenever this one waits
    }
    var codes: [int] = []
    for t in ts { codes.push(t.await) }              # waits for each result in turn
    return codes
}

let ticker = task(fn() {
    for i in 0..3 {
        os.sleep_ms(100)                            # waits without holding up the other tasks
        print("tick {i}")
    }
})
print(fetch_all(["http://a.example/", "http://b.example/"]))
ticker.await
```

- `task(f)` starts a task that runs `f`, a function with no arguments, and returns `Task<T>`, where `T` is what `f`
  returns. The task starts running the next time the current one waits.
- `t.await` waits for the task to end and gives its result. Awaiting the same task twice is an error, as joining a
  thread twice is. `t.is_done()` tells whether it has ended without waiting.
- `thread.await` waits for a `Thread<T>` the same way, letting the other tasks on this thread run meanwhile.
  `join()` stays as it is and holds up the whole thread.

### No async functions

There is no `async fn` and no second kind of function. Any function can wait: `os.sleep_ms`, `Channel.recv`, a
full `Channel.send`, socket reads and writes, `std.http`'s client and server, and `.await` itself. When one of them
would block, the task that called it is put aside and another task on the same thread runs. A program with no
`task` calls has exactly one task per thread and behaves as it does today.

The reason: in languages with `async fn`, a function that waits can only be called from another `async fn`, so a
library either picks a side or is written twice, and adding one wait deep in a call chain changes every function
above it. Neuralese compiles the whole program at once, so the compiler can work out which functions may wait
wherever a back end needs to know (the JavaScript back end does; the C back end does not).

### Tasks stay on their thread and share like ordinary code

A task runs on the thread that started it and never moves. Only one task of a thread runs at a time, and it is put
aside only at the waits listed above, never in the middle of other code. So tasks on one thread can share lists,
maps and closures exactly as functions on one thread do: `task` does not copy what the closure captures, and
reference counts stay non-atomic. A data race between two tasks cannot happen. What can happen, as with callbacks in
any event loop, is that another task changes a shared list while this one waits, so code that reads a list, waits,
and writes it back has to expect that.

Using several processors stays the job of threads: a server starts one thread per processor, and each thread runs
its own tasks. Values move between threads with the copying rules threads already have.

### When a thread ends

When a thread's function returns, the thread keeps running its unfinished tasks until they end, then ends. The
program ends when `main` and all of the main thread's tasks have ended. A task that is never awaited still runs to
the end; its result is dropped. A panic in a task stops the program with the task's line, as a panic in a thread
does.

### C back end

- Each task has its own stack: 256 KiB of address space from `mmap`, with a guard page below it. Memory is only
  used for the pages a task touches, so a task that waits on a socket costs a few kilobytes. Running past the
  guard page is reported as a stack overflow in a task, with the advice to move deep recursion to a thread.
- Switching between tasks saves and restores the callee-saved registers and the stack pointer, in a few lines of
  assembly for x86-64 and arm64. `swapcontext` is not used because it makes a system call per switch.
- Each thread that uses tasks has one scheduler: a queue of tasks ready to run, a timer heap for `os.sleep_ms`, and an
  epoll set for sockets, with an `eventfd` in it so that another thread can wake a task (a channel send from thread
  B to a task waiting on thread A).
- A thread with no tasks pays nothing: the scheduler is created the first time a thread calls `task`, and a wait
  outside any task blocks the thread as it does today.
- AddressSanitizer and ThreadSanitizer are told about each switch (`__sanitizer_start_switch_fiber`,
  `__tsan_switch_to_fiber`), so the race and memory checks keep working with tasks.

### JavaScript back end

JavaScript cannot switch stacks, so there every function that may wait is compiled as an `async function` and
every call to one gets `await`. The compiler finds these functions from the call graph: a function may wait if it
calls a waiting built-in or another function that may wait. A call through a function value may wait if any
function of that type that may wait is ever used as a value. `task(f)` becomes a promise, and `.await` an `await`.
This keeps the language the same on both targets, at the cost of extra promises in the JavaScript output for the
functions that may wait.

### Order of work

1. Tasks, `.await`, `is_done`, `os.sleep_ms` on the scheduler (C back end), with tests under both sanitizers.
2. Channels: `recv` and a full `send` wait as tasks, including wake-ups across threads.
3. Sockets: a `std.net` module with connect, listen, accept, read and write that wait as tasks; `std.http`'s server
   rewritten as one task per connection, and its client made able to run many requests at once. Benchmarks for
   connections per second and idle connections, beside Go and Rust (tokio).
4. The JavaScript mapping above, once the JavaScript back end has landed.

## Alternatives

- **`async fn` with `await` at each call** (Rust, JavaScript, Python, C#). It needs no separate stacks and is the
  natural fit for JavaScript, but it splits every library into two kinds of function, as described above. Rejected
  for the language; used inside the JavaScript back end, where the compiler writes it.
- **Tasks that move between threads** (Go, tokio's default runtime). Load spreads by itself across processors, but
  every task could then run on any thread, so a task could not share a list with the code that started it without
  atomic reference counts or copies. Keeping tasks on their thread keeps single-threaded code as fast as it is now;
  a program spreads work with threads, which it already can.
- **Callbacks on the existing loop** (what `std.http` does inside). It needs no stacks, but code that waits several
  times becomes nested functions, and errors and `?` stop working across them.
- **Main stops its tasks when it returns** (Go, tokio). It avoids waiting for forgotten tasks, but it can cut off a
  task halfway through writing a file or a response. Running them to the end is the safer default; a program that
  wants to stop early can call `os.exit`.
