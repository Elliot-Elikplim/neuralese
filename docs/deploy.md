# Deploying a Neuralese server

This page takes the notes API in `examples/server/api.nls` from a laptop to Render or Railway. The same steps work
for any program that serves with `http.serve_with`.

## What the server does for the host

- It listens on `PORT`, which both hosts set.
- On SIGTERM, which both hosts send before replacing an instance, it stops taking connections, finishes requests in
  progress (up to 25 seconds) and exits with 0, so a deploy drops no requests.
- It writes one JSON line per request to standard output, which both hosts collect as the service's log.
- `/healthz` answers 200 while the server runs; `api --check` asks it, for Docker's own health check.
- Both hosts end TLS in front of the service and add `x-forwarded-for`; `PROXIES=1` (the default in the example)
  makes `req.remote` the client's address. A server that ends TLS itself uses `http.serve_tls` instead.

## Building

```
pip install .
neuralese build examples/server/api.nls -o api
PORT=8080 ./api
```

The result is one executable of about 220 KB that needs only the C library. `deploy/Dockerfile` does the same in a
container: the first stage installs the compiler and builds, the second holds the program, the system's trusted
certificates and nothing else, and runs as a user without rights.

```
docker build -f deploy/Dockerfile -t neuralese-api .
docker run --rm -p 8080:8080 -e SITE_ORIGIN=http://localhost:3000 neuralese-api
```

## Settings

| Variable | Default | |
|---|---|---|
| `PORT` | 8080 | set by the host |
| `WORKERS` | 1 | processes; without `DATABASE_URL` each keeps its own notes, so keep 1 |
| `SITE_ORIGIN` | none | the web site allowed to call the API from a browser, such as `https://example.vercel.app` (comma-separated for several) |
| `PROXIES` | 1 | proxies in front that add `x-forwarded-for`; 0 when nothing is in front |
| `DATABASE_URL` | none | `postgres://user:password@host:port/database?sslmode=...`: keep notes in PostgreSQL (`std.pg`, decision 0037); without it notes are kept in memory |
| `DB_POOL` | 5 | database connections per worker |

With `DATABASE_URL` the server makes the `notes` table at start if it is missing, trying for 30 seconds before it
gives up and exits, since a database can start after the server. If the database stops answering later, the note
routes answer 503 with `retry-after` and the server keeps running; `/healthz` stays 200, so the host does not
restart it for a database outage. Errors go to standard error as JSON lines with the request id.

## Render

Create a web service from the repository with the Docker runtime, the Dockerfile path `deploy/Dockerfile` and the
build context `.`, and set the health check path to `/healthz` and `SITE_ORIGIN` to the site's address. The free
plan sleeps after 15 minutes without requests and takes about a minute to wake; a paid plan stays up.

For a database, create a Render Postgres instance in the same region and set `DATABASE_URL` to its internal URL
(the server reaches it over Render's private network; `sslmode` can stay at its default). Render's free Postgres is
removed 30 days after it is created unless it is upgraded.

## Railway

Create a service from the repository and set the variable `RAILWAY_DOCKERFILE_PATH` to `deploy/Dockerfile`, then
`SITE_ORIGIN`. In the service's settings, set the healthcheck path to `/healthz` and generate a domain. For a
database, add Railway's PostgreSQL to the project and set `DATABASE_URL` to `${{Postgres.DATABASE_URL}}`.

## Load

Measured on the build machine with `bench/http/go/load` (`-path` picks the route), the server pinned to one or two
processors and the load on two others, with the access log on:

| Load | 1 worker | 2 workers |
|---|---|---|
| 64 connections, keep-alive, `GET /healthz` | 77,000 requests a second | 190,000 |
| 64 connections, keep-alive, `GET /api/notes` | 70,000 | |
| 32 clients, a new connection per request | 44,000 | 38,000 |
| 64 busy connections beside 10,000 idle ones | 8,100 (idle ones are closed to make room) | 196,000 |

No request failed in any run. A host's instance has less processor than this machine, so read these as the
server's own cost, not as what a deployed instance will reach.

## Not done yet

HTTP/2 and response compression are
not supported; both hosts' proxies speak HTTP/2 to browsers and HTTP/1.1 to the service.
