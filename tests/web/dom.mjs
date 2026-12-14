// Runs a bundled web program in jsdom and drives it: node dom.mjs bundle.js steps.json [dist]
// Each step is one of {"html": true}, {"click": sel}, {"input": [sel, text]}, {"key": [sel, key]},
// {"submit": sel}, {"back": true}, {"wait": ms}; a first step {"url": "https://x.test/path"} loads the page at that address, and a
// step {"fetch": {url: [status, body]}} answers the page's requests (others fail), each logged as "fetch METHOD url",
// a step {"gl": true} gives canvases a fake WebGL 2 context that logs each call as "gl name args", and a step
// {"gpu": true} gives the page a fake WebGPU that logs each call as "gpu name args".
// A step {"media": {query: bool}} answers matchMedia for those queries (others are false); a step {"observe": true}
// gives the page an IntersectionObserver, and a later step {"visible": [id, bool]} moves that element on or off screen.
// A step {"active": true} adds the focused element's id (or tag) and <html>'s overflow style to the snapshots.
// Prints {"out": [html snapshots], "log": [console lines], "error": [...]} as JSON.
import fs from "node:fs";
import { JSDOM, VirtualConsole } from "jsdom";

const [bundlePath, stepsPath, distDir] = process.argv.slice(2);
const steps = JSON.parse(fs.readFileSync(stepsPath, "utf8"));
const log = [];
const error = [];
const vc = new VirtualConsole();
vc.on("log", (...a) => log.push(a.join(" ")));
vc.on("error", (...a) => error.push(a.map(String).join(" ")));
vc.on("jsdomError", (e) => error.push(String(e && e.message)));
const at = steps.length && steps[0].url ? steps[0].url : undefined;
// With the build's folder as a third argument, the page starts as the HTML the build wrote for the address (its head:
// title, metadata), without its script tag, which runs below.
let html = '<!doctype html><html><body><div id="app"></div></body></html>';
if (distDir) {
  let p = at ? new URL(at).pathname : "/";
  if (p.endsWith("/")) p = p.slice(0, -1);
  const tries = [`${distDir}${p}/index.html`, `${distDir}${p}`, `${distDir}/404.html`, `${distDir}/index.html`];
  const found = tries.find((f) => f.endsWith(".html") && fs.existsSync(f));
  if (found) html = fs.readFileSync(found, "utf8").replace(/<script[^>]*><\/script>/g, "");
}
const dom = new JSDOM(html, {
  url: at,
  runScripts: "outside-only",
  virtualConsole: vc,
  pretendToBeVisual: true,
});
const { window } = dom;
const settle = () => new Promise((r) => window.setTimeout(r, 15));
const pick = (sel) => {
  const el = window.document.querySelector(sel);
  if (!el) throw new Error(`no element matches ${sel}`);
  return el;
};

const fakes = steps.find((s) => s.fetch);
if (fakes) {
  window.fetch = (url, init) => {
    const m = (init && init.method) || "GET";
    log.push(`fetch ${m} ${url}` + (init && init.body ? ` ${init.body}` : ""));
    const f = fakes.fetch[url];
    if (!f) return Promise.reject(new window.TypeError("Failed to fetch"));
    return Promise.resolve({ status: f[0], text: () => Promise.resolve(f[1]) });
  };
}
const media = steps.find((s) => s.media);
if (media) {
  window.matchMedia = (q) => ({ matches: !!media.media[q], media: q });
}
const observed = [];
if (steps.some((s) => s.observe)) {
  window.IntersectionObserver = class {
    constructor(cb) {
      this.cb = cb;
    }
    observe(el) {
      observed.push({ el, cb: this.cb });
      log.push(`observe ${el.id}`);
    }
  };
}
if (steps.some((s) => s.gl)) {
  const show = (a) =>
    typeof a === "string" ? (a.length > 40 ? `<${a.length} chars>` : a)
    : ArrayBuffer.isView(a) ? `${a.constructor.name}[${Array.from(a).map((x) => +x.toFixed(3)).join(",")}]`
    : Array.isArray(a) ? `[${a.map((x) => +Number(x).toFixed(3)).join(",")}]`
    : a && typeof a === "object" ? (a.name || "obj") : String(a);
  let n = 0;
  const made = (kind) => ({ name: `${kind}${++n}` });
  // Real drivers reject GLSL ES 3.00's reserved words (section 3.7) and names with "__"; the fake does too,
  // so a shader that only a real GPU would refuse fails here as well.
  const reserved = new Set(("attribute varying coherent volatile restrict readonly writeonly resource atomic_uint " +
    "noperspective patch sample subroutine common partition active asm class union enum typedef template this " +
    "goto inline noinline public static extern external interface long short double half fixed unsigned superp " +
    "input output hvec2 hvec3 hvec4 dvec2 dvec3 dvec4 fvec2 fvec3 fvec4 sampler3DRect filter sizeof cast " +
    "namespace using image1D image2D image3D imageCube iimage1D iimage2D iimage3D iimageCube uimage1D uimage2D " +
    "uimage3D uimageCube image1DArray image2DArray iimage1DArray iimage2DArray uimage1DArray uimage2DArray " +
    "imageBuffer iimageBuffer uimageBuffer sampler1D sampler1DShadow sampler1DArray sampler1DArrayShadow " +
    "isampler1D isampler1DArray usampler1D usampler1DArray sampler2DRect sampler2DRectShadow isampler2DRect " +
    "usampler2DRect samplerBuffer isamplerBuffer usamplerBuffer sampler2DMS isampler2DMS usampler2DMS " +
    "sampler2DMSArray isampler2DMSArray usampler2DMSArray").split(" "));
  const sources = new Map();
  const glslError = (src) => {
    const lines = String(src).replace(/\/\*[\s\S]*?\*\//g, (c) => c.replace(/[^\n]/g, " ")).split("\n");
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].replace(/\/\/.*$/, "");
      if (line.trimStart().startsWith("#")) continue;
      for (const m of line.matchAll(/[A-Za-z_][A-Za-z0-9_]*/g)) {
        const w = m[0];
        if (reserved.has(w)) return `ERROR: 0:${i + 1}: '${w}' : Illegal use of reserved word`;
        if (w.includes("__")) return `ERROR: 0:${i + 1}: '${w}' : identifiers containing two consecutive underscores are reserved`;
      }
    }
    return "";
  };
  window.HTMLCanvasElement.prototype.getContext = function (kind) {
    if (kind !== "webgl2") return null;
    const canvas = this;
    return new Proxy({}, {
      get(_, prop) {
        if (typeof prop !== "string") return undefined;
        if (prop === "canvas") return canvas;
        if (/^[A-Z_0-9]+$/.test(prop)) return prop;
        return (...args) => {
          log.push(`gl ${prop} ${args.map(show).join(" ")}`.trim());
          if (prop === "createShader") return made("shader");
          if (prop === "createProgram") return made("program");
          if (prop === "createBuffer") return made("buffer");
          if (prop === "shaderSource") sources.set(args[0], args[1]);
          if (prop === "getShaderParameter") return canvas.id !== "bad" && !glslError(sources.get(args[0]));
          if (prop === "getShaderInfoLog") return glslError(sources.get(args[0])) || "ERROR: 0:1: bad";
          if (prop === "getProgramParameter") return true;
          if (prop === "getAttribLocation") return 0;
          if (prop === "getUniformLocation") return made("uniform");
          return undefined;
        };
      },
    });
  };
}
if (steps.some((s) => s.gpu)) {
  const brief = (a) =>
    typeof a === "string" ? (a.length > 40 ? `<${a.length} chars>` : a)
    : ArrayBuffer.isView(a) ? `${a.constructor.name}[${Array.from(a).map((x) => +x.toFixed(3)).join(",")}]`
    : a && a.label ? a.label
    : JSON.stringify(a, (k, v) => (v && v.label ? v.label : ArrayBuffer.isView(v) ? Array.from(v) : v));
  let n = 0;
  const thing = (kind, extra = {}) => {
    const t = { label: `${kind}${++n}`, ...extra };
    return new Proxy(t, {
      get(o, prop) {
        if (prop in o || typeof prop !== "string" || prop === "then" || prop === "toJSON") return o[prop];
        return (...args) => {
          log.push(`gpu ${o.label}.${prop} ${args.map(brief).join(" ")}`.trim());
          if (prop === "beginRenderPass") return thing("pass");
          if (prop === "getCurrentTexture") return thing("texture");
          if (prop === "createView") return thing("view");
          if (prop.startsWith("create")) return thing(prop.slice(6).toLowerCase(), prop === "createRenderPipeline" ? { getBindGroupLayout: () => "layout0" } : {});
          if (prop === "finish") return thing("commands");
          return undefined;
        };
      },
    });
  };
  window.GPUBufferUsage = { VERTEX: 32, UNIFORM: 64, COPY_DST: 8 };
  const device = thing("device", { queue: thing("queue"), addEventListener: () => {} });
  Object.defineProperty(window.navigator, "gpu", {
    value: {
      requestAdapter: () => Promise.resolve({ requestDevice: () => Promise.resolve(device) }),
      getPreferredCanvasFormat: () => "bgra8unorm",
    },
  });
  const plain = window.HTMLCanvasElement.prototype.getContext;
  window.HTMLCanvasElement.prototype.getContext = function (kind) {
    if (kind === "webgpu") return thing("context");
    return plain ? plain.call(this, kind) : null;
  };
}
window.eval(fs.readFileSync(bundlePath, "utf8"));
await new Promise((r) => window.setTimeout(r, 60)); // the first render and its effects, longer for a development build
const out = [];
for (const s of steps) {
  if (s.url || s.fetch || s.gl || s.gpu || s.media || s.observe) continue;
  else if (s.visible) {
    for (const o of observed) if (o.el.id === s.visible[0]) o.cb([{ isIntersecting: s.visible[1], target: o.el }]);
  }
  else if (s.html) out.push(window.document.getElementById("app").innerHTML);
  else if (s.wait) await new Promise((r) => window.setTimeout(r, s.wait));
  else if (s.active) {
    const a = window.document.activeElement;
    out.push(`${a.id || a.tagName.toLowerCase()} ${window.document.documentElement.style.overflow}`);
  } else if (s.title) out.push(window.document.title + " " + window.location.pathname);
  else if (s.back) {
    window.history.back();
    await new Promise((r) => window.setTimeout(r, 30));
  }
  else if (s.click) pick(s.click).click();
  else if (s.input) {
    const el = pick(s.input[0]);
    const proto = el instanceof window.HTMLTextAreaElement ? window.HTMLTextAreaElement : window.HTMLInputElement;
    Object.getOwnPropertyDescriptor(proto.prototype, "value").set.call(el, s.input[1]);
    el.dispatchEvent(new window.Event("input", { bubbles: true }));
  } else if (s.key) {
    pick(s.key[0]).dispatchEvent(new window.KeyboardEvent("keydown", { key: s.key[1], bubbles: true }));
  } else if (s.submit) {
    pick(s.submit).dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
  }
  await settle();
}
process.stdout.write(JSON.stringify({ out, log, error }));
window.close();
