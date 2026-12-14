"""The showcase site in site/: it builds within the content-site budget, and its menu drawer and WebGL field behave,
driven in jsdom with the stand-ins of tests/web/dom.mjs."""

import gzip
import json
import os
import shutil
import subprocess

import pytest

from neuralese.compiler import selfhost

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SITE = os.path.join(ROOT, "site", "site.nls")
WEB = os.path.join(ROOT, "tests", "web")
MODULES = os.path.join(WEB, "node_modules")
NODE = os.environ.get("NEURALESE_NODE") or shutil.which("node")
needs_web = pytest.mark.skipif(
    not NODE or selfhost.source_dir() is None or not os.path.isdir(os.path.join(MODULES, "react-dom")),
    reason="needs Node.js and the tests/web packages",
)

# the standards' budget for a content site: initial script at most 100 KB compressed
SCRIPT_BUDGET = 100 * 1024


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from neuralese.compiler.web import build_web

    out = tmp_path_factory.mktemp("site") / "dist"
    old = os.environ.get("NEURALESE_WEB_MODULES")
    os.environ["NEURALESE_WEB_MODULES"] = MODULES
    try:
        with open(SITE) as f:
            r = build_web(f.read(), SITE, str(out))
    finally:
        if old is None:
            del os.environ["NEURALESE_WEB_MODULES"]
        else:
            os.environ["NEURALESE_WEB_MODULES"] = old
    return out, r


def drive(tmp_path, built, steps, path="/"):
    out, r = built
    # open the home page; without an address the router shows the not-found page
    (tmp_path / "steps.json").write_text(json.dumps([{"url": "https://site.test" + path}] + steps))
    p = subprocess.run(
        [NODE, os.path.join(WEB, "dom.mjs"), str(out / r["script"]), str(tmp_path / "steps.json")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


@needs_web
def test_builds_within_budget(built):
    out, r = built
    script = (out / r["script"]).read_bytes()
    assert len(gzip.compress(script, 9)) <= SCRIPT_BUDGET
    page = (out / "index.html").read_text()
    for want in ('<meta name="description"', 'property="og:image"', 'rel="canonical"', 'lang="en"'):
        assert want in page
    for f in (
        "404.html",
        "gpu/index.html",
        "status/index.html",
        "og.png",
        "field-poster-wide.svg",
        "field-poster-narrow.svg",
        "vercel.json",
        "sitemap.xml",
    ):
        assert (out / f).exists(), f


@needs_web
def test_menu_drawer_opens_traps_and_closes(tmp_path, built):
    steps = [
        {"gl": True},
        {"wait": 30},
        {"click": "#menu-button"},
        {"html": True},
        {"active": True},
        {"key": ["#drawer", "Escape"]},
        {"html": True},
        {"active": True},
    ]
    res = drive(tmp_path, built, steps)
    assert res["error"] == []
    opened, focus_open, closed, focus_closed = res["out"]
    assert 'role="dialog"' in opened and 'aria-expanded="true"' in opened
    assert focus_open == "drawer-close hidden"
    assert 'role="dialog"' not in closed
    assert focus_closed == "menu-button "


@needs_web
def test_field_runs_when_seen(tmp_path, built):
    # the field starts watching once the page has mounted
    steps = [{"gl": True}, {"observe": True}, {"wait": 30}, {"visible": ["field", True]}, {"wait": 80}, {"html": True}]
    res = drive(tmp_path, built, steps)
    assert res["error"] == []
    page = res["out"][0]
    assert 'class="field ready"' in page
    assert "LIVE" in page
    assert any(x.startswith("gl drawElements") or x.startswith("gl drawArrays") for x in res["log"])


@needs_web
def test_field_holds_still_for_reduced_motion(tmp_path, built):
    steps = [{"media": {"(prefers-reduced-motion: reduce)": True}}, {"gl": True}, {"wait": 50}, {"html": True}]
    res = drive(tmp_path, built, steps)
    assert res["error"] == []
    assert 'class="field ready"' in res["out"][0]
    assert "STILL" in res["out"][0]


@needs_web
def test_field_is_a_picture_without_webgl(tmp_path, built):
    # jsdom's canvas has no getContext, as in a browser with WebGL turned off
    res = drive(tmp_path, built, [{"wait": 50}, {"html": True}])
    assert all("getContext" in e for e in res["error"])
    assert 'class="field"' in res["out"][0]
    assert "PICTURE" in res["out"][0]


@needs_web
@pytest.mark.parametrize(
    "path,name,title",
    [
        ("/language", "Language", "A compiled language<br>that builds itself."),
        ("/gpu", "GPU", "Kernels in Neuralese,<br>compiled to PTX."),
        ("/training", "Training", "A transformer, trained by Neuralese,<br>checked against PyTorch."),
        ("/web", "Web", "Pages and servers,<br>in the same language."),
        ("/status", "Status", "What has run,<br>and where."),
    ],
)
def test_inner_pages(tmp_path, built, path, name, title):
    res = drive(tmp_path, built, [{"wait": 30}, {"html": True}, {"title": True}], path)
    assert res["error"] == []
    page = res["out"][0]
    assert title + "</h1>" in page
    assert f'aria-current="page">{name}</a>' in page
    assert res["out"][1] == f"{name} · Neuralese {path}"


@needs_web
def test_contents_follow_the_section_on_screen(tmp_path, built):
    steps = [
        {"observe": True},
        {"wait": 30},
        {"html": True},
        {"visible": ["matmul", True]},
        {"visible": ["tensors", True]},
        {"wait": 30},
        {"html": True},
        {"visible": ["matmul", False]},
        {"wait": 30},
        {"html": True},
    ]
    res = drive(tmp_path, built, steps, "/gpu")
    assert res["error"] == []
    first, both, later = res["out"]
    # before any report the first section; then the topmost one on screen
    assert 'aria-current="true">The kernel language</a>' in first
    assert 'aria-current="true">Our own matrix product</a>' in both
    assert 'aria-current="true">Tensor operations on the GPU</a>' in later
