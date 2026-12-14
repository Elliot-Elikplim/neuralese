"""std.web media queries and visibility (docs/reference/web.md, "Motion, media queries and visibility"), and
std.webgl's blend, driven in jsdom with a stand-in matchMedia, IntersectionObserver and WebGL context."""

import json
import os
import shutil
import subprocess

import pytest

from neuralese.compiler import selfhost

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
MODULES = os.path.join(WEB, "node_modules")
NODE = os.environ.get("NEURALESE_NODE") or shutil.which("node")
needs_web = pytest.mark.skipif(
    not NODE or selfhost.source_dir() is None or not os.path.isdir(os.path.join(MODULES, "react-dom")),
    reason="needs Node.js and the tests/web packages",
)

APP = """import std.web
import std.webgl

component Scene() {
    state seen: [str] = []
    state calm = false
    on mount {
        calm = web.reduced_motion()
        web.on_visible("scene", fn(v: bool) { seen.push(str(v)) })
        match webgl.open("scene") {
            Ok(gl) => {
                gl.blend("add")
                gl.blend("alpha")
                gl.blend("off")
            }
            Err(e) => print(e)
        }
    }
    view {
        <canvas id="scene"></canvas>
        <button id="open" on:click={fn() { web.lock_scroll(true); web.focus("target") }}>open</button>
        <button id="close" on:click={fn() { web.lock_scroll(false); web.focus("nowhere") }}>close</button>
        <input id="target" />
        <p>calm {str(calm)} dark {str(web.matches("(prefers-color-scheme: dark)"))} seen {seen.len()}: {str(seen)}</p>
    }
}

component App() {
    view { <main><Scene /></main> }
}
"""


def run(tmp_path, monkeypatch, src, steps):
    from neuralese.compiler.web import build_web

    (tmp_path / "app.nls").write_text(src)
    monkeypatch.setenv("NEURALESE_WEB_MODULES", MODULES)
    monkeypatch.delenv("NEURALESE_COMPILER", raising=False)
    r = build_web(src, str(tmp_path / "app.nls"), str(tmp_path / "dist"))
    (tmp_path / "steps.json").write_text(json.dumps(steps))
    out = subprocess.run(
        [NODE, os.path.join(WEB, "dom.mjs"), str(tmp_path / "dist" / r["script"]), str(tmp_path / "steps.json")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@needs_web
def test_media_visibility_and_blend(tmp_path, monkeypatch):
    steps = [
        {"media": {"(prefers-reduced-motion: reduce)": True}},
        {"observe": True},
        {"gl": True},
        {"visible": ["scene", True]},
        {"visible": ["scene", True]},
        {"visible": ["scene", False]},
        {"html": True},
    ]
    res = run(tmp_path, monkeypatch, APP, steps)
    assert res["error"] == []
    # the same answer twice in a row is passed on once
    assert '<p>calm true dark false seen 2: ["true", "false"]</p>' in res["out"][0]
    assert "observe scene" in res["log"]
    gl = [x for x in res["log"] if x.startswith("gl ")]
    assert gl[-5:] == [
        "gl enable BLEND",
        "gl blendFunc SRC_ALPHA ONE",
        "gl enable BLEND",
        "gl blendFunc SRC_ALPHA ONE_MINUS_SRC_ALPHA",
        "gl disable BLEND",
    ]


@needs_web
def test_without_media_or_observer(tmp_path, monkeypatch):
    # jsdom has neither matchMedia nor IntersectionObserver: matches is false and seen(true) comes once
    res = run(tmp_path, monkeypatch, APP, [{"gl": True}, {"wait": 50}, {"html": True}])
    assert res["error"] == []
    assert '<p>calm false dark false seen 1: ["true"]</p>' in res["out"][0]


@needs_web
def test_bad_blend_mode(tmp_path, monkeypatch):
    res = run(tmp_path, monkeypatch, APP.replace('gl.blend("off")', 'gl.blend("screen")'), [{"gl": True}])
    assert any('blend takes "off", "alpha" or "add", not screen' in e for e in res["error"])


@needs_web
def test_focus_and_scroll_lock(tmp_path, monkeypatch):
    steps = [
        {"gl": True},
        {"active": True},
        {"click": "#open"},
        {"active": True},
        {"click": "#close"},
        {"active": True},
    ]
    res = run(tmp_path, monkeypatch, APP, steps)
    assert res["error"] == []
    # focus moves once the update is drawn; a missing id leaves focus where it was
    assert res["out"] == ["body ", "target hidden", "target "]
