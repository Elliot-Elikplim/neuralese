// The page side of a Neuralese web program (compiler/codegen_web.py): React components, events and URLs.
// It follows runtime/nls_core.js in the same module, and the module imports React and createRoot.
const h = React.createElement;
const F = React.Fragment;

// One object per mounted component: its state (s), whether the state has been set up (init), whether the component
// is rendering now (r) or gone (dead), and the text of each value an `on change` watches (seen). w(f) wraps a
// function so that, after it runs, the component renders again (React batches the renders of one event).
function nls_use_component() {
  const [, bump] = React.useReducer((n) => n + 1, 0);
  const ref = React.useRef(null);
  if (ref.current === null) {
    const c = { s: {}, init: false, r: false, dead: false, seen: {}, bump };
    c.w = (f) =>
      function () {
        const v = f.apply(this, arguments);
        if (!c.r && !c.dead) c.bump();
        nls_flush();
        return v;
      };
    ref.current = c;
  }
  const c = ref.current;
  c.bump = bump;
  React.useEffect(() => {
    c.dead = false;
    return () => {
      c.dead = true;
    };
  }, []);
  return c;
}

// event props: React's event to the value a Neuralese handler takes
function nls_on(f) {
  return () => f();
}
function nls_on_submit(f) {
  return (e) => {
    e.preventDefault();
    f();
  };
}
function nls_on_value(f) {
  return (e) => f(nls_utf8(e.target.value));
}
function nls_on_checked(f) {
  return (e) => f(e.target.checked);
}
function nls_on_key(f) {
  return (e) => f(nls_utf8(e.key));
}
// a function prop of an extern component (decision 0020), called by React code with a value
function nls_arg_bool(f) {
  return (x) => f(!!x);
}
function nls_arg_str(f) {
  return (x) => f(nls_utf8(String(x)));
}
function nls_arg_int(f) {
  return (x) => f(Math.trunc(Number(x)) || 0);
}
function nls_arg_float(f) {
  return (x) => f(Number(x));
}

// for i in lo..hi in markup
function nls_range_map(lo, hi, f) {
  const out = [];
  for (let i = lo, k = 0; i < hi; i++, k++) out.push(f(i, k));
  return out;
}

// href, src and action: a URL that runs script (javascript:, vbscript:, data: other than images) becomes about:blank
// (decision 15: what a program shows can never run code it did not write)
function nls_safe_url(u) {
  const s = String(u).replace(/[\u0000-\u0020\u007f-\u009f]/g, "").toLowerCase();
  const colon = s.indexOf(":");
  if (colon < 0 || /[/?#]/.test(s.slice(0, colon))) return u;
  const scheme = s.slice(0, colon);
  if (scheme === "http" || scheme === "https" || scheme === "mailto" || scheme === "tel") return u;
  if (scheme === "data" && /^data:image\/(png|gif|jpeg|webp|avif);/.test(s)) return u;
  return "about:blank";
}

// pages (page "/path" => Component): the component for the address bar's path, links to other pages followed
// without a reload, back and forward, and each page's title
function nls_route_path(p) {
  if (p.endsWith("/index.html")) p = p.slice(0, -10);
  if (p.length > 1 && p.endsWith("/")) p = p.slice(0, -1);
  return p || "/";
}
function nls_mount_routes(routes, titles, missing) {
  const el = typeof document === "undefined" ? null : document.getElementById("app");
  if (!el) return;
  const root = createRoot(el);
  // the site's title, which the pages without a title of their own show (written by the build in each page)
  const named = document.querySelector('meta[name="application-name"]');
  const site = named ? named.getAttribute("content") : document.title;
  const show = () => {
    const p = nls_route_path(window.location.pathname);
    const C = Object.prototype.hasOwnProperty.call(routes, p) ? routes[p] : missing;
    document.title = Object.prototype.hasOwnProperty.call(titles, p) ? titles[p] : site;
    root.render(C ? h(C, { key: p }) : null);
  };
  document.addEventListener("click", (e) => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const a = e.target && e.target.closest ? e.target.closest("a[href]") : null;
    if (!a || (a.target && a.target !== "_self") || a.hasAttribute("download")) return;
    const u = new URL(a.getAttribute("href"), window.location.href);
    if (u.origin !== window.location.origin) return;
    if (!Object.prototype.hasOwnProperty.call(routes, nls_route_path(u.pathname))) return;
    e.preventDefault();
    if (u.pathname + u.search !== window.location.pathname + window.location.search) {
      window.history.pushState(null, "", u.pathname + u.search + u.hash);
      document.documentElement.scrollTop = 0;
    }
    show();
  });
  window.addEventListener("popstate", show);
  show();
}

function nls_mount(C) {
  const el = typeof document === "undefined" ? null : document.getElementById("app");
  if (el) createRoot(el).render(h(C, null));
}
