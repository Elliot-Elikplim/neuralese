# 0023. A production HTTP server in std.http

Date: 2026-12-14. Status: accepted.

## Context

`std.http` could already serve: a task per connection, keep-alive, pipelining, worker processes on one port, and
limits on the size of a request. The owner wants a server and back end written in Neuralese, deployed and tested
on Render or Railway, at the standard of a production service rather than a demonstration. Those hosts, like Docker
and Kubernetes, start the program with `PORT` set, put a proxy in front that ends TLS and adds `x-forwarded-for`,
send SIGTERM before replacing it and read its standard output as the log. The owner's standards ask for every input
to be bounded, failures to close safely and sensitive actions to be logged.

Several things were missing for that: a slow or silent client could hold a connection forever; a SIGTERM ended the
process at once, cutting off requests in progress; a crashed worker was not replaced; there was no request log, no
request id and no client address; chunked request bodies were refused; and header values were sent as given.

## Decision

`Config` holds every setting, with production defaults from `config()`, and `serve_with(cfg, handler)` runs it.
`serve` and `serve_workers` keep their signatures and use the same code with the log off.

- **Timeouts.** A request's line and headers must all arrive within `header_timeout_ms` of its first byte, each
  wait for more body is limited by `body_timeout_ms`, and both end with 408. A kept-alive connection with nothing
  sent for `idle_timeout_ms` (65 s, longer than the 60 s idle time common in load balancers, so the proxy closes
  first) is closed without an answer. Writes give up after `write_timeout_ms`. Idle connections wait in slices of
  at most five seconds, and once 90% of `max_connections` are open, those idle for over a second close to make room,
  so clients that open connections and send nothing cannot keep new ones out for the whole idle timeout.
- **Strict reading.** Requests are read as RFC 9112 asks, refusing what proxies and servers are known to read
  differently: folded header lines, both `Content-Length` and `Transfer-Encoding`, codings other than `chunked`, and
  malformed lengths. After a refusal, unread input is dropped for up to two seconds before the close, so the client
  reads the refusal instead of a reset.
- **Stopping.** The first SIGTERM or SIGINT writes to a pipe that a task waits on. The accept loop, which waits at
  most 200 ms at a time, then closes the listener; connections answer what they have, mark their last response
  `connection: close` and close; idle ones close. The process exits with 0 when no request is in progress or after
  `drain_ms`. Waiting on a pipe keeps the signal handler to one `write`, the only safe kind of work there.
- **Supervision.** With more than one worker, the starting process becomes a supervisor (in C, in `nls_sys.h`, since
  it is the edge to the operating system): it forks the workers, starts one again when it ends on its own, backs off
  for a second when one crashes five times in ten seconds, and on SIGTERM passes the signal on, waits `drain_ms` and
  stops what is left. A worker that cannot open the port exits with 3, which tells the supervisor that starting
  again would not help. The supervisor holds no connections, so a crash in a handler never takes the port down.
- **Logging.** One JSON line per request on standard output, which is set to be written a line at a time. Each
  response carries `x-request-id`, taken from the proxy when it sent a plain one so a request can be followed
  through both logs.
- **Client address.** `proxies` says how many proxies in front append to `x-forwarded-for`; the address is the
  entry that many from the right, the one the nearest trusted proxy wrote. Entries further left can be written by
  the client and are never used.
- **Browsers.** A router's `cors(origins)` answers preflight requests and marks responses for allowed origins only;
  `hardened` adds the headers that stop content sniffing and framing.
- **The connection loop reads and writes through a `Wire`** (functions to read, write and close), so a TLS
  connection can be served by the same loop.

## Consequences

- A deploy on Render or Railway drops no requests: the old instance finishes what it has while the new one starts.
- `serve_workers` no longer serves from the starting process; it supervises. A program that counted on that process
  serving sees no difference on the network.
- Each response costs one more lookup of the time (once a second per thread) and a few header lines.
- Not done yet: HTTP/2, response streaming, compression, and serving TLS directly (next, decision 0011 lists the
  server side as later work).
