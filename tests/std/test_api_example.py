"""examples/server/api.nls, the notes API that deploy/Dockerfile builds: its routes, limits, pagination, cors, the
health check and a clean stop."""

import http.client
import json
import os
import signal
import socket
import subprocess
import time

import pytest

from neuralese.compiler import build
from support import ENV, EX

API = os.path.join(EX, "server", "api.nls")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def exe():
    return build(open(API, encoding="utf-8").read(), path=API)


@pytest.fixture
def api(exe):
    port = free_port()
    env = {**ENV, "PORT": str(port), "SITE_ORIGIN": "https://site.example, https://other.example"}
    proc = subprocess.Popen([exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.05)
    yield port, proc, exe
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=30)


def call(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    h = {"Content-Type": "application/json"} if isinstance(body, dict) else {}
    c.request(method, path, body=data, headers={**h, **(headers or {})})
    r = c.getresponse()
    raw = r.read()
    c.close()
    hdrs = {k.lower(): v for k, v in r.getheaders()}
    return r.status, hdrs, (json.loads(raw) if hdrs.get("content-type") == "application/json" and raw else raw)


def test_notes(api):
    port, _, _ = api
    assert call(port, "GET", "/healthz")[::2] == (200, b"ok\n")
    assert call(port, "GET", "/api/version")[2]["name"] == "neuralese-api"
    ids = []
    for i in range(5):
        status, h, note = call(port, "POST", "/api/notes", {"text": f"  note {i}  "})
        assert status == 201 and note["text"] == f"note {i}" and h["location"] == f"/api/notes/{note['id']}"
        ids.append(note["id"])
    page = call(port, "GET", "/api/notes?limit=2")[2]
    assert [n["id"] for n in page["notes"]] == ids[::-1][:2] and page["next"] == ids[3]
    page = call(port, "GET", f"/api/notes?limit=2&after={page['next']}")[2]
    assert [n["id"] for n in page["notes"]] == [ids[2], ids[1]]
    page = call(port, "GET", f"/api/notes?limit=2&after={page['next']}")[2]
    assert [n["id"] for n in page["notes"]] == [ids[0]] and page["next"] is None
    assert call(port, "GET", f"/api/notes/{ids[1]}")[2]["text"] == "note 1"
    assert call(port, "DELETE", f"/api/notes/{ids[1]}")[0] == 204
    assert call(port, "GET", f"/api/notes/{ids[1]}")[:3:2] == (404, {"error": "no such note"})
    assert call(port, "DELETE", "/api/notes/abc")[0] == 404


@pytest.mark.parametrize(
    "path, body, headers, status",
    [
        ("/api/notes", {"text": ""}, None, 422),
        ("/api/notes", {"text": "x" * 2001}, None, 422),
        ("/api/notes", {"text": 5}, None, 422),
        ("/api/notes", {"words": "hi"}, None, 422),
        ("/api/notes", b"{not json", {"Content-Type": "application/json"}, 400),
        ("/api/notes", b"text=hi", {"Content-Type": "application/x-www-form-urlencoded"}, 415),
        ("/api/notes", b'{"text": "' + b"y" * 17000 + b'"}', {"Content-Type": "application/json"}, 413),
    ],
)
def test_bad_notes_are_refused(api, path, body, headers, status):
    port, _, _ = api
    got = call(port, "POST", path, body, headers)
    assert got[0] == status and "error" in got[2], got


def test_paging_limits(api):
    port, _, _ = api
    for q in ("limit=0", "limit=101", "limit=x", "after=x"):
        assert call(port, "GET", "/api/notes?" + q)[0] == 400, q


def test_cors_and_security_headers(api):
    port, _, _ = api
    status, h, _ = call(
        port,
        "OPTIONS",
        "/api/notes",
        headers={"Origin": "https://other.example", "Access-Control-Request-Method": "POST"},
    )
    assert status == 204 and h["access-control-allow-origin"] == "https://other.example"
    _, h, _ = call(port, "GET", "/api/notes", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in h
    assert h["x-content-type-options"] == "nosniff" and h["strict-transport-security"].startswith("max-age=")


def test_health_check_command_and_clean_stop(api):
    port, proc, exe = api
    env = {**ENV, "PORT": str(port)}
    assert subprocess.run([exe, "--check"], env=env, timeout=30).returncode == 0
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 0
    assert json.loads(out.splitlines()[0]) == {"event": "start", "port": port, "workers": 1, "storage": "memory"}
    assert subprocess.run([exe, "--check"], env=env, timeout=30).returncode == 1
