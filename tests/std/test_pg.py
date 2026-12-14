"""std.pg against a real PostgreSQL server, and the notes API keeping its notes there.

Each test module run makes a throwaway cluster with initdb (as the postgres user when the tests run as root, since
the server refuses root), with SCRAM-SHA-256 passwords and TLS on a self-signed P-256 certificate, on a free port.
Skipped when the PostgreSQL server programs or the openssl command are missing. The protocol itself and SCRAM are
tested without a server in tests/cases/std/pg.nlt."""

import glob
import json
import os
import pwd
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request

import pytest

from neuralese.compiler import build
from support import ENV, EX


def pg_bin():
    found = shutil.which("initdb")
    if found:
        return os.path.dirname(found)
    dirs = sorted(glob.glob("/usr/lib/postgresql/*/bin"))
    return dirs[-1] if dirs and os.path.exists(os.path.join(dirs[-1], "initdb")) else None


BIN = pg_bin()
pytestmark = pytest.mark.skipif(
    BIN is None or shutil.which("openssl") is None, reason="needs the PostgreSQL server programs and openssl"
)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Cluster:
    def __init__(self, base):
        self.dir = str(base)
        self.data = os.path.join(self.dir, "data")
        self.port = free_port()
        self.as_user = []
        if os.geteuid() == 0:
            try:
                pw = pwd.getpwnam("postgres")
            except KeyError:
                pytest.skip("running as root and there is no postgres user to run the server as")
            os.chown(self.dir, pw.pw_uid, pw.pw_gid)
            self.as_user = ["runuser", "-u", "postgres", "--"]
            self.uid = (pw.pw_uid, pw.pw_gid)
        pwfile = os.path.join(self.dir, "pw")
        with open(pwfile, "w") as f:
            f.write("super-secret\n")
        self.own(pwfile)
        key, crt = os.path.join(self.dir, "server.key"), os.path.join(self.dir, "server.crt")
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes", "-days",
             "2", "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1", "-addext",
             "basicConstraints=critical,CA:FALSE", "-keyout", key, "-out", crt],
            check=True, capture_output=True,
        )  # fmt: skip
        os.chmod(key, 0o600)
        self.own(key)
        self.own(crt)
        self.root = crt
        self.sh(
            [os.path.join(BIN, "initdb"), "-D", self.data, "-U", "postgres", "--pwfile", pwfile,
             "--auth-local=scram-sha-256", "--auth-host=scram-sha-256"]
        )  # fmt: skip
        with open(os.path.join(self.data, "postgresql.conf"), "a") as f:
            f.write(
                f"port = {self.port}\nlisten_addresses = '127.0.0.1'\nunix_socket_directories = '{self.dir}'\n"
                f"ssl = on\nssl_cert_file = '{crt}'\nssl_key_file = '{key}'\n"
            )
        self.start()

    def own(self, path):
        if self.as_user:
            os.chown(path, *self.uid)

    def sh(self, cmd):
        r = subprocess.run(self.as_user + cmd, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr

    def ctl(self, *args):
        self.sh([os.path.join(BIN, "pg_ctl"), "-D", self.data, "-w", "-l", os.path.join(self.dir, "log"), *args])

    def start(self):
        self.ctl("start")

    def stop(self):
        self.ctl("-m", "fast", "stop")

    def url(self, user="postgres", password="super-secret", db="postgres", query=""):
        return f"postgres://{user}:{password}@localhost:{self.port}/{db}" + (f"?{query}" if query else "")


@pytest.fixture(scope="module")
def cluster():
    # a folder of its own under the system's temporary folder: pytest's are private to the user running the tests,
    # and the server may run as another user
    base = tempfile.mkdtemp(prefix="nls-pg-")
    try:
        c = Cluster(base)
        yield c
        c.stop()
    finally:
        shutil.rmtree(base, ignore_errors=True)


SETUP = """
import std.os
import std.pg

fn main() -> int {
    var db = pg.connect_url(os.args()[1]).unwrap()
    let _ = db.batch("drop database if exists notes").unwrap()
    let _ = db.batch("drop role if exists app").unwrap()
    let _ = db.batch("create role app login password 'app p@ss/word'").unwrap()
    let _ = db.batch("create database notes owner app").unwrap()
    db.close()
    print("ready")
    return 0
}
"""


@pytest.fixture(scope="module")
def app_db(cluster):
    """A role and database for the tests, made with std.pg itself through the superuser."""
    r = subprocess.run([build(SETUP), cluster.url()], capture_output=True, text=True, env=ENV, timeout=60)
    assert r.stdout == "ready\n", r.stderr
    return cluster.url(user="app", password="app%20p%40ss%2Fword", db="notes")


QUERIES = """
import std.os
import std.pg

fn main() -> int {
    match pg.connect_url(os.args()[1]) {
        Ok(c) => {
            var db = c
            print("tls", len(db.tls) > 0, db.param("server_version") != "")
            let _ = db.batch("drop table if exists t; create table t (id bigserial primary key, name text unique not null, n int, at timestamptz default now())").unwrap()
            print(db.exec("insert into t (name, n) values ($1, $2), ($3, $4)", ["a", "1", "b'; drop table t; --", "2"]))
            let r = db.query("select id, name, n from t order by id", []).unwrap()
            print(r.columns, r.types, r.tag)
            for row in r.rows { print(row.get_int("id"), row.text("name"), row.get_int("n")) }
            print(db.query_nulls("insert into t (name, n) values ($1, $2) returning n", [Some("c"), None]).unwrap().rows[0].is_null("n"))
            let dup = db.exec("insert into t (name) values ($1)", ["a"])
            print(pg.code(dup.unwrap_err()), db.broken())
            let _ = db.begin().unwrap()
            print(db.in_transaction(), db.exec("delete from t", []), db.rollback(), db.in_transaction())
            print(db.query("select count(*) as c, 'héllo ✓' as s from t", []).unwrap().rows[0].values)
            db.close()
            return 0
        }
        Err(e) => {
            print("ERR " + e)
            return 1
        }
    }
}
"""


@pytest.fixture(scope="module")
def queries():
    return build(QUERIES)


def run_queries(exe, url):
    r = subprocess.run([exe, url], capture_output=True, text=True, env=ENV, timeout=60)
    return r.stdout


EXPECTED = """Ok(2)
["id", "name", "n"] [20, 25, 23] SELECT 2
Some(1) a Some(1)
Some(2) b'; drop table t; -- Some(2)
true
23505 false
true Ok(3) Ok(0) false
[Some("3"), Some("héllo ✓")]
"""


@pytest.mark.parametrize(
    "mode,tls",
    [("disable", "false"), ("prefer", "true"), ("require", "true"), ("verify-full", "true"), ("verify-ca", "true")],
)
def test_queries_with_each_sslmode(cluster, app_db, queries, mode, tls):
    query = f"sslmode={mode}"
    if mode.startswith("verify"):
        query += f"&sslrootcert={cluster.root}"
    assert run_queries(queries, f"{app_db}?{query}") == f"tls {tls} true\n" + EXPECTED


@pytest.mark.parametrize("mode", ["require", "verify-full"])
def test_channel_binding(cluster, app_db, queries, mode):
    """SCRAM-SHA-256-PLUS over TLS: the server accepts the binding only if our hash of its certificate matches."""
    query = f"sslmode={mode}&channel_binding=require"
    if mode == "verify-full":
        query += f"&sslrootcert={cluster.root}"
    assert run_queries(queries, f"{app_db}?{query}") == "tls true true\n" + EXPECTED
    out = run_queries(queries, f"{app_db}?sslmode=disable&channel_binding=require")
    assert out.startswith("ERR pg: channel_binding is require, which needs TLS"), out


def test_sign_in_failures(cluster, app_db, queries):
    out = run_queries(queries, app_db.replace("app%20p%40ss", "wrong") + "?sslmode=require")
    assert out.startswith('ERR pg 28P01: password authentication failed for user "app"'), out
    out = run_queries(queries, app_db + "?sslmode=verify-full")
    assert out.startswith("ERR pg: tls: x509: the certificate for localhost is not signed by a trusted authority"), out
    out = run_queries(queries, f"postgres://app:x@127.0.0.1:{free_port()}/notes")
    assert out.startswith("ERR pg: connecting to 127.0.0.1:"), out


POOL = """
import std.os
import std.pg

extern fn nls_os_line_buffered()

fn main() {
    nls_os_line_buffered()
    let p = pg.pool(pg.parse_url(os.args()[1]).unwrap(), 4)
    let _ = p.batch("drop table if exists hits; create table hits (id serial primary key, who int)").unwrap()
    var ts: [Task<int>] = []
    for i in 0..40 {
        ts.push(task(fn() -> int {
            var ok = 0
            for j in 0..10 {
                if p.exec("insert into hits (who) values ($1)", [str(i)]).is_ok() { ok += 1 }
                let _ = p.query("select pg_sleep(0.001)", []).unwrap()
            }
            return ok
        }))
    }
    var total = 0
    for t in ts { total += t.await }
    print(total, p.query("select count(*) as c from hits", []).unwrap().rows[0].text("c"), p.open())
    print(input())                        # the test restarts the server here
    print(p.query("select count(*) as c from hits", []).unwrap().rows[0].text("c"))
    p.close()
    print(p.open())
}
"""


def test_pool_shares_connections_between_tasks_and_survives_a_restart(cluster, app_db):
    proc = subprocess.Popen(
        [build(POOL), app_db + "?sslmode=require"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ENV,
    )  # fmt: skip
    assert proc.stdout.readline() == "400 400 4\n"
    cluster.stop()
    cluster.start()
    out, err = proc.communicate("restarted\n", timeout=60)
    assert out == "restarted\n400\n0\n", err
    assert proc.returncode == 0, err


API = os.path.join(EX, "server", "api.nls")


@pytest.fixture
def api(app_db):
    exe = build(open(API, encoding="utf-8").read(), path=API)
    port = free_port()
    env = {**ENV, "PORT": str(port), "WORKERS": "2", "DATABASE_URL": app_db + "?sslmode=require", "DB_POOL": "3"}
    proc = subprocess.Popen([exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    assert json.loads(proc.stdout.readline()) == {"event": "start", "port": port, "workers": 2, "storage": "postgres"}
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.05)
    yield port, proc
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=30)


def call(port, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method)
    if data:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read()
            return r.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        raw = e.read()
        return e.code, json.loads(raw) if raw else None


def test_api_keeps_notes_in_postgres(cluster, api):
    port, proc = api
    assert call(port, "GET", "/api/version")[1]["storage"] == "postgres"
    ids = [call(port, "POST", "/api/notes", {"text": f"note {i}"})[1]["id"] for i in range(5)]
    page = call(port, "GET", "/api/notes?limit=2")[1]
    assert [n["id"] for n in page["notes"]] == ids[::-1][:2] and page["next"] == ids[3]
    page = call(port, "GET", f"/api/notes?limit=3&after={page['next']}")[1]
    assert [n["id"] for n in page["notes"]] == ids[2::-1] and page["next"] is None
    status, note = call(port, "GET", f"/api/notes/{ids[1]}")
    assert status == 200 and note["text"] == "note 1" and note["created"].endswith("Z")
    assert call(port, "DELETE", f"/api/notes/{ids[1]}")[0] == 204
    assert call(port, "GET", f"/api/notes/{ids[1]}")[0] == 404
    assert call(port, "GET", "/api/notes/99999999999999999999")[0] == 404
    assert call(port, "POST", "/api/notes", {"text": "x" * 2001})[0] == 422

    cluster.stop()
    status, body = call(port, "GET", "/api/notes?limit=1")
    assert status == 503 and body == {"error": "storage is unavailable; try again shortly"}
    cluster.start()
    assert [call(port, "GET", "/api/notes?limit=1")[0] for _ in range(6)] == [200] * 6

    proc.send_signal(signal.SIGTERM)
    out, err = proc.communicate(timeout=30)
    assert '"event":"storage_error"' in err and "pg: " in err
    assert proc.returncode == 0
