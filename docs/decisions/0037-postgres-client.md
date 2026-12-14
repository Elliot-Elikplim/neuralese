# 0037. std.pg: a PostgreSQL client written in Neuralese

Date: 2026-12-14. Status: accepted.

## Context

The notes API (`examples/server/api.nls`, deployed on Render by decision 0023) kept its notes in memory: they were
lost on every restart and every deploy, and with more than one worker each process had notes of its own. The owner
wants a production back end in Neuralese with no dependency on other languages' runtimes, so the database client
has to be Neuralese too, not libpq through C.

PostgreSQL is the database the hosts we deploy to offer (Render Postgres, Railway Postgres) and the one most
back ends use.

## Decision

- **`std.pg` speaks the protocol itself** (frontend/backend protocol 3.0), on the task-aware sockets of `std.net`'s
  runtime, so a query in flight lets the thread's other tasks run, as HTTP requests do.
- **Extended protocol for every statement with values**: Parse, Bind, Describe, Execute, Sync, with values as text
  and NULL as -1. The SQL and the values never mix, so a value cannot change what a statement does. `batch` uses the
  simple protocol for SQL with several statements and no values (migrations).
- **Text values both ways.** Results come back as the server writes them, and `Row` has `get`, `text`, `get_int`,
  `get_bool`. Binary values would save parsing on large results; they can come later per type without changing the
  API.
- **Sign-in**: SCRAM-SHA-256, with the server's final proof checked (a server that skips it is refused), a cleartext
  password when asked, and trust. MD5 is refused: it is broken, and every supported PostgreSQL can use SCRAM.
  SCRAM needs PBKDF2, added to `std.crypto` as `pbkdf2`.
- **TLS with libpq's sslmode** (`disable`, `prefer` as the default, `require`, `verify-ca`, `verify-full`), using
  `std.tls`. PostgreSQL 16 and 17 offer only P-256 for key exchange (`ssl_ecdh_curve` defaults to prime256v1), so
  `std.tls` gained the secp256r1 group: constant-time P-256 ECDH in the C runtime (`nls_crypto_p256_ecdh`, a fixed
  window over the same complete formulas the ECDSA signer uses, with the peer's point checked to be on the curve),
  accepted by default and sent only after a HelloRetryRequest so the first ClientHello stays the same size.
  `verify-ca` checks the host name too, which is stricter than libpq.
- **Errors keep the connection.** After an ErrorResponse the client reads on to ReadyForQuery, so the connection stays
  usable; errors are strings that start with the SQLSTATE code (`pg 23505: ...`) and `pg.code` gives it. A broken
  connection (socket error, a message over 256 MiB, COPY) is closed and says so.
- **A pool** per process (`pg.pool(cfg, size)`): connections opened when needed, shared by tasks, with a task waiting
  (as a task) when all are busy. Before reusing an idle connection it reads, without waiting, anything the server
  sent meanwhile: a server that restarted or ended the session has sent an error and closed its end, and the pool
  drops that connection instead of failing the next request. A connection given back inside a transaction is
  closed, not reused.
- **The notes API uses it when `DATABASE_URL` is set**, and keeps memory storage otherwise. The table is created at
  start by the supervisor process before workers fork (trying for 30 seconds, since a database may start later);
  each worker has its own pool (`DB_POOL`, default 5). When the database fails, note routes answer 503 with
  `retry-after`, the error goes to stderr as a JSON line with the request id, and `/healthz` stays 200 so the host
  does not restart a server that is fine.

## Also fixed

`nls_os_line_buffered` used `setvbuf` with no buffer. After the program had printed (the API prints its start line
first), glibc only marked stdout as line buffered and kept holding whole blocks, so a deployed server's access log
reached the host's log collector only in 4 KiB chunks or at exit. It now flushes each stream and gives it a buffer,
which makes line buffering take effect at once.

`nls_net_connect` closed a socket whose connection attempt had failed with `close()` instead of `nls_io_close()`.
Inside a task the attempt had registered that descriptor with the thread's epoll set, and the generation count that
marks such a registration as stale was not bumped, so the next socket given the same number (the next attempt, or
the next connection) was never added to the set and its connect waited until its timeout. It showed as a request
hanging for 30 seconds after a database restart; `tests/cases/std/net.nlt` covers it.

## Testing

- `tests/cases/std/pg.nlt`: PBKDF2 (published HMAC-SHA256 vectors, checked against Python's hashlib), P-256 ECDH against OpenSSL, SCRAM-SHA-256 (RFC 7677), URL
  parsing, and the protocol against a scripted server in the same program (rows, NULL, an error that keeps the
  connection, a message too large that breaks it).
- `tests/std/test_pg.py`: a throwaway PostgreSQL cluster made with initdb, SCRAM passwords and TLS on a P-256
  certificate; queries in every sslmode, sign-in failures, a pool of 4 shared by 40 tasks that survives a server
  restart, and the notes API with two workers on PostgreSQL, through a database outage and back.
- `tests/std/test_tls_interop.py` and `test_tls_server.py`: secp256r1 against Go's crypto/tls both ways.

## Not yet

COPY, LISTEN/NOTIFY, binary values, cancelling a running query, and prepared statements kept by name.

## Later: channel binding

SCRAM-SHA-256-PLUS with `tls-server-end-point` (RFC 5929: the hash of the server's certificate, with the hash its
signature uses) is used over TLS whenever the server offers it, with the URL setting `channel_binding` (`disable`,
`prefer`, `require`) as in libpq. Neon's connection strings carry `channel_binding=require`, which the first version
refused as an unknown setting. Over TLS without the server offering it, the GS2 header says `y`, so a server that
hid the offer would fail the sign-in.
