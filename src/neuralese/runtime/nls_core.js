// Runtime for programs compiled by the JavaScript back end (codegen_js.py). It is pasted at the top of every program,
// after `const nls_files = [...]`, the way nls_core.h is for C.
//
// Representation:
//   int         a number within +-(2^53 - 1), a BigInt beyond it: all 64 bits, with the native overflow checks.
//   float       a number.
//   bool        true / false.
//   str         a JavaScript string holding one UTF-8 byte per code unit (0..255), so len, indexing, slicing, find
//               and comparison work on bytes exactly as the native build does. Text crosses to the outside world
//               (stdout, stdin) as those bytes.
//   bytes       NlsBytes: a Uint8Array and a length.
//   list        a JavaScript array.  map: a JavaScript Map (insertion order, like the native map).
//   struct      a plain object with one property per field (f_name); copied when stored, like the native value.
//   enum        {tag, a0, a1, ...}: never changed after it is made, so copies share it.
//   fn          a JavaScript function.

const NLS_MAX = 9007199254740991; // 2^53 - 1: the largest int held as a number
// Node.js, or a browser (the web target): output goes to stdout or to the console, and a panic or exit stops the
// program or throws to the page.
const NLS_NODE = typeof process !== "undefined" && !!(process.versions && process.versions.node);
function nls_fs() {
  return require("fs");
}
function nls_latin1_of(bytes) {
  let r = "";
  for (let i = 0; i < bytes.length; i += 8192) r += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
  return r;
}
// A Neuralese str (one UTF-8 byte per code unit) as a JavaScript string, for the page; ASCII is returned as is.
function nls_text(s) {
  if (!/[\x80-\xff]/.test(s)) return s;
  const b = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);
  return new TextDecoder().decode(b);
}
class NlsExit extends Error {}
let nls_out = [];
let nls_out_n = 0;

function nls_write(s) {
  nls_out.push(s);
  nls_out_n += s.length;
  if (nls_out_n > 65536) nls_flush();
}
function nls_flush() {
  if (nls_out.length && !NLS_NODE) {
    const text = nls_text(nls_out.join(""));
    nls_out = [];
    nls_out_n = 0;
    console.log(text.endsWith("\n") ? text.slice(0, -1) : text);
    return;
  }
  if (nls_out.length) {
    const fs = nls_fs();
    const buf = Buffer.from(nls_out.join(""), "latin1");
    let off = 0;
    while (off < buf.length) {
      try {
        off += fs.writeSync(1, buf, off, buf.length - off);
      } catch (e) {
        if (e.code !== "EAGAIN") throw e;
      }
    }
    nls_out = [];
    nls_out_n = 0;
  }
}
function nls_exit(code) {
  nls_flush();
  if (!NLS_NODE) throw new NlsExit(`exit(${code})`);
  process.exit(code);
}
function nls_where(line) {
  return line >= 10000000 ? `${nls_files[Math.floor(line / 10000000)]} line ${line % 10000000}` : `line ${line}`;
}
function nls_panic(line, msg) {
  nls_flush();
  const text = `panic at ${nls_where(line)}: ${msg}`;
  if (!NLS_NODE) {
    console.error(nls_text(text));
    throw new Error(nls_text(text));
  }
  nls_fs().writeSync(2, Buffer.from(text + "\n", "latin1"));
  process.exit(101);
}
// `v?` on None or Err: thrown to the function that holds the `?`, which returns the value it carries.
class NlsRet {
  constructor(v) {
    this.v = v;
  }
}

// -- integers --------------------------------------------------------------------------------------------------
// An int is a number while it is within +-(2^53 - 1), where every integer is exact, and a BigInt outside that range,
// up to the 64-bit limits; a result past those stops the program as natively. Results are always brought back to a
// number when they fit, so `===`, Map keys and String() see one representation for each value.
const NLS_I64_MAX = 9223372036854775807n;
const NLS_I64_MIN = -9223372036854775808n;
function nls_norm(r, line, op) {
  if (r > NLS_I64_MAX || r < NLS_I64_MIN) nls_panic(line, `integer overflow in ${op}`);
  return r <= 9007199254740991n && r >= -9007199254740991n ? Number(r) : r;
}
// Bitwise operators work on the 64-bit two's complement form, as natively: & | ^ ~ never fail, and a shift count
// must be 0 to 63. BigInt's >> copies the sign bit, so >>> shifts the unsigned form instead.
function nls_bits(r) {
  r = BigInt.asIntN(64, r);
  return r <= 9007199254740991n && r >= -9007199254740991n ? Number(r) : r;
}
function nls_band(a, b) {
  return nls_bits(BigInt(a) & BigInt(b));
}
function nls_bor(a, b) {
  return nls_bits(BigInt(a) | BigInt(b));
}
function nls_bxor(a, b) {
  return nls_bits(BigInt(a) ^ BigInt(b));
}
function nls_bnot(a) {
  return nls_bits(~BigInt(a));
}
function nls_shift_count(n, line) {
  if (n < 0 || n > 63) nls_panic(line, `shift count ${n} is out of range (0 to 63)`);
  return BigInt(n);
}
function nls_shl(a, n, line) {
  return nls_bits(BigInt(a) << nls_shift_count(n, line));
}
function nls_sar(a, n, line) {
  return nls_bits(BigInt(a) >> nls_shift_count(n, line));
}
function nls_shr(a, n, line) {
  return nls_bits(BigInt.asUintN(64, BigInt(a)) >> nls_shift_count(n, line));
}
function nls_add(a, b, line) {
  if (typeof a === "number" && typeof b === "number") {
    const r = a + b;
    if (r <= NLS_MAX && r >= -NLS_MAX) return r;
  }
  return nls_norm(BigInt(a) + BigInt(b), line, "+");
}
function nls_sub(a, b, line) {
  if (typeof a === "number" && typeof b === "number") {
    const r = a - b;
    if (r <= NLS_MAX && r >= -NLS_MAX) return r;
  }
  return nls_norm(BigInt(a) - BigInt(b), line, "-");
}
function nls_mul(a, b, line) {
  if (typeof a === "number" && typeof b === "number") {
    const r = a * b + 0; // + 0 turns -0 into 0
    if (r <= NLS_MAX && r >= -NLS_MAX) return r;
  }
  return nls_norm(BigInt(a) * BigInt(b), line, "*");
}
function nls_div(a, b, line) {
  if (b === 0) nls_panic(line, "division by zero");
  if (typeof a === "number" && typeof b === "number") return Math.trunc(a / b) + 0; // exact while |a| < 2^53
  return nls_norm(BigInt(a) / BigInt(b), line, "/");
}
function nls_mod(a, b, line) {
  if (b === 0) nls_panic(line, "division by zero in %");
  if (b === -1) return 0;
  if (typeof a === "number" && typeof b === "number") return (a % b) + 0;
  return nls_norm(BigInt(a) % BigInt(b), line, "%");
}
function nls_neg(a, line) {
  return typeof a === "number" ? 0 - a : nls_norm(-a, line, "-");
}
function nls_iabs(a, line) {
  return a < 0 ? nls_neg(a, line) : a;
}
function nls_imin(a, b) {
  return a <= b ? a : b;
}
function nls_imax(a, b) {
  return a >= b ? a : b;
}
function nls_f2i(x, line) {
  if (!(x >= -9223372036854775808.0 && x < 9223372036854775808.0)) nls_panic(line, "float too large for int");
  const r = Math.trunc(x) + 0;
  return r <= NLS_MAX && r >= -NLS_MAX ? r : BigInt(r);
}
function nls_cmp(a, b) {
  return a > b ? 1 : a < b ? -1 : 0;
}

// -- text ------------------------------------------------------------------------------------------------------
function nls_float(x) {
  if (x !== x) return "nan";
  if (x === Infinity) return "inf";
  if (x === -Infinity) return "-inf";
  if (x === 0) return Object.is(x, -0) ? "-0.0" : "0.0";
  // the shortest digits that read back as x, as the native build finds them
  const e = x.toExponential();
  let i = 0;
  let neg = "";
  if (e[0] === "-") {
    neg = "-";
    i = 1;
  }
  const at = e.indexOf("e");
  const dig = (e[i] + (e[i + 1] === "." ? e.slice(i + 2, at) : "")).replace(/0+$/, "") || "0";
  const ex = parseInt(e.slice(at + 1), 10);
  const nd = dig.length;
  if (ex >= -4 && ex < 16) {
    if (ex >= 0) {
      let s = dig.length > ex + 1 ? dig.slice(0, ex + 1) : dig + "0".repeat(ex + 1 - nd);
      return neg + s + "." + (ex + 1 < nd ? dig.slice(ex + 1) : "0");
    }
    return neg + "0." + "0".repeat(-ex - 1) + dig;
  }
  const m = nd > 1 ? dig[0] + "." + dig.slice(1) : dig;
  const a = Math.abs(ex);
  return `${neg}${m}e${ex < 0 ? "-" : "+"}${a < 10 ? "0" : ""}${a}`;
}
function nls_quote(s) {
  let r = '"';
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    r += c === '"' ? '\\"' : c === "\\" ? "\\\\" : c === "\n" ? "\\n" : c === "\t" ? "\\t" : c;
  }
  return r + '"';
}
function nls_short(s) {
  // the "%.40s" of the native messages: at most 40 bytes, up to a zero byte
  const z = s.indexOf("\0");
  return (z >= 0 ? s.slice(0, z) : s).slice(0, 40);
}
function nls_str_to_int(s, line) {
  const m = /^[ \t]*([+-]?[0-9]+)[ \t\n\r]*$/.exec(s);
  if (!m) nls_panic(line, `cannot convert "${nls_short(s)}" to int`);
  const v = BigInt(m[1]);
  if (v > NLS_I64_MAX || v < NLS_I64_MIN) nls_panic(line, `cannot convert "${nls_short(s)}" to int`);
  return nls_norm(v, line, "");
}
function nls_str_to_float(s, line) {
  const m = /^[ \t\n\r\f\v]*([+-]?(?:(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|inf(?:inity)?|nan))[ \t\n\r]*$/i.exec(s);
  if (!m) nls_panic(line, `cannot convert "${nls_short(s)}" to float`);
  const t = m[1].toLowerCase();
  if (t.endsWith("nan")) return NaN;
  if (t.includes("inf")) return t[0] === "-" ? -Infinity : Infinity;
  return parseFloat(m[1]);
}
function nls_utf8(s) {
  // a JavaScript (UTF-16) string to the byte string of its UTF-8
  return NLS_NODE ? Buffer.from(s, "utf8").toString("latin1") : nls_latin1_of(new TextEncoder().encode(s));
}
function nls_utf8_len(c) {
  return c < 0x80 ? 1 : c >> 5 === 6 ? 2 : c >> 4 === 14 ? 3 : c >> 3 === 30 ? 4 : 1;
}
function nls_chars(s) {
  const r = [];
  for (let i = 0; i < s.length; ) {
    let n = nls_utf8_len(s.charCodeAt(i));
    if (i + n > s.length) n = s.length - i;
    r.push(s.slice(i, i + n));
    i += n;
  }
  return r;
}
function nls_str_bytes(s) {
  const r = new Array(s.length);
  for (let i = 0; i < s.length; i++) r[i] = s.charCodeAt(i);
  return r;
}
function nls_ord(s, line) {
  if (s.length === 0) nls_panic(line, "ord of an empty str");
  const p0 = s.charCodeAt(0);
  let n = nls_utf8_len(p0);
  if (n > s.length) n = 1;
  let c = n === 1 ? p0 : n === 2 ? p0 & 31 : n === 3 ? p0 & 15 : p0 & 7;
  for (let k = 1; k < n; k++) c = c * 64 + (s.charCodeAt(k) & 63);
  return c;
}
function nls_chr(c, line) {
  if (typeof c !== "number") nls_panic(line, `chr(${c}) is not a Unicode character`);
  if (c < 0 || c > 0x10ffff || (c >= 0xd800 && c <= 0xdfff)) nls_panic(line, `chr(${c}) is not a Unicode character`);
  const f = String.fromCharCode;
  if (c < 0x80) return f(c);
  if (c < 0x800) return f(0xc0 | (c >> 6), 0x80 | (c & 63));
  if (c < 0x10000) return f(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
  return f(0xf0 | (c >> 18), 0x80 | ((c >> 12) & 63), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
}
function nls_split(s, sep, line) {
  if (sep.length === 0) nls_panic(line, "split: the separator is empty");
  return s.split(sep);
}
function nls_trim(s) {
  let a = 0;
  let b = s.length;
  const ws = (c) => c === " " || c === "\t" || c === "\n" || c === "\r";
  while (a < b && ws(s[a])) a++;
  while (b > a && ws(s[b - 1])) b--;
  return s.slice(a, b);
}
function nls_case(s, up) {
  // ASCII letters only, as natively; the other bytes stay as they are
  return s.replace(up ? /[a-z]+/g : /[A-Z]+/g, (m) => (up ? m.toUpperCase() : m.toLowerCase()));
}
function nls_replace(s, a, b, line) {
  if (a.length === 0) nls_panic(line, "replace: the text to replace is empty");
  return s.split(a).join(b);
}
function nls_slice(s, a, b, line) {
  if (a < 0 || b < a || b > s.length) nls_panic(line, `slice ${a}..${b} out of range for a str of ${s.length} bytes`);
  return s.slice(a, b);
}
function nls_find(s, sub) {
  const i = s.indexOf(sub);
  return i >= 0 ? { tag: 0, a0: i } : NLS_NONE;
}
let nls_stdin = null;
let nls_stdin_at = 0;
function nls_input() {
  if (nls_stdin === null) {
    try {
      nls_stdin = NLS_NODE ? nls_fs().readFileSync(0).toString("latin1") : "";
    } catch (e) {
      nls_stdin = "";
    }
  }
  let j = nls_stdin.indexOf("\n", nls_stdin_at);
  if (j < 0) j = nls_stdin.length;
  let line = nls_stdin.slice(nls_stdin_at, j);
  nls_stdin_at = Math.min(j + 1, nls_stdin.length);
  if (line.endsWith("\r")) line = line.slice(0, -1);
  return line;
}

// -- lists and maps --------------------------------------------------------------------------------------------
const NLS_NONE = Object.freeze({ tag: 1 });
function nls_at(l, i, line) {
  if (i < 0 || i >= l.length || !Number.isInteger(i)) nls_panic(line, `index ${i} out of range for a list of ${l.length}`);
  return l[i];
}
function nls_set(l, i, v, line) {
  if (i < 0 || i >= l.length) nls_panic(line, `index ${i} out of range for a list of ${l.length}`);
  l[i] = v;
}
function nls_pop(l, line) {
  if (l.length === 0) nls_panic(line, "pop from an empty list");
  return l.pop();
}
function nls_map_at(m, k, line) {
  const v = m.get(k);
  if (v === undefined && !m.has(k)) {
    nls_panic(line, typeof k === "string" ? `key "${nls_short(k)}" is not in the map` : `key ${+k} is not in the map`);
  }
  return v;
}
function nls_map_get(m, k, d) {
  const v = m.get(k);
  return v === undefined && !m.has(k) ? d : v;
}
function nls_seq_repr(l, f) {
  let r = "[";
  for (let i = 0; i < l.length; i++) r += (i ? ", " : "") + f(l[i]);
  return r + "]";
}
function nls_map_repr(m, fk, fv) {
  let r = "{";
  let first = true;
  for (const [k, v] of m) {
    r += (first ? "" : ", ") + fk(k) + ": " + fv(v);
    first = false;
  }
  return r + "}";
}

// -- bytes -----------------------------------------------------------------------------------------------------
class NlsBytes {
  constructor(cap) {
    this.data = new Uint8Array(cap);
    this.len = 0;
  }
  reserve(extra) {
    const need = this.len + extra;
    if (need <= this.data.length) return;
    let c = this.data.length || 16;
    while (c < need) c *= 2;
    const d = new Uint8Array(c);
    d.set(this.data.subarray(0, this.len));
    this.data = d;
  }
}
function nls_bytes_make(arr) {
  const b = new NlsBytes(arr.length);
  b.data.set(arr);
  b.len = arr.length;
  return b;
}
function nls_bytes_from_str(s) {
  const b = new NlsBytes(s.length);
  for (let i = 0; i < s.length; i++) b.data[i] = s.charCodeAt(i);
  b.len = s.length;
  return b;
}
function nls_bytes_text(b, a, c) {
  // bytes a..c as a byte string
  let r = "";
  for (let i = a; i < c; i += 8192) r += String.fromCharCode.apply(null, b.data.subarray(i, Math.min(c, i + 8192)));
  return r;
}
function nls_bytes_index_err(b, i, line) {
  nls_panic(line, `index ${i} out of range for bytes of length ${b.len}`);
}
function nls_bytes_value_err(v, line) {
  nls_panic(line, `${v} does not fit in a byte (0 to 255)`);
}
function nls_bytes_at(b, i, line) {
  if (i < 0 || i >= b.len) nls_bytes_index_err(b, i, line);
  return b.data[i];
}
function nls_bytes_set(b, i, v, line) {
  if (i < 0 || i >= b.len) nls_bytes_index_err(b, i, line);
  if (v < 0 || v > 255) nls_bytes_value_err(v, line);
  b.data[i] = v;
}
function nls_bytes_push(b, v, line) {
  if (v < 0 || v > 255) nls_bytes_value_err(v, line);
  if (b.len === b.data.length) b.reserve(1);
  b.data[b.len++] = v;
}
function nls_bytes_pop(b, line) {
  if (b.len === 0) nls_panic(line, "pop from empty bytes");
  return b.data[--b.len];
}
function nls_bytes_zeros(n, line) {
  if (n < 0) nls_panic(line, `bytes.zeros(${n}): the length is negative`);
  const b = new NlsBytes(n);
  b.len = n;
  return b;
}
function nls_bytes_with_capacity(n, line) {
  if (n < 0) nls_panic(line, `bytes.with_capacity(${n}): the capacity is negative`);
  return new NlsBytes(n);
}
function nls_bytes_from_list(l, line) {
  for (const v of l) if (v < 0 || v > 255) nls_bytes_value_err(v, line);
  return nls_bytes_make(l);
}
function nls_bytes_to_list(b) {
  return Array.from(b.data.subarray(0, b.len));
}
function nls_bytes_range_check(b, a, c, what, line) {
  if (a < 0 || c < a || c > b.len) nls_panic(line, `${what} ${a}..${c} out of range for bytes of length ${b.len}`);
}
function nls_bytes_slice(b, a, c, line) {
  nls_bytes_range_check(b, a, c, "slice", line);
  return nls_bytes_make(b.data.subarray(a, c));
}
function nls_bytes_copy(b) {
  return nls_bytes_make(b.data.subarray(0, b.len));
}
function nls_bytes_extend(b, o) {
  const n = o.len;
  b.reserve(n);
  b.data.set(o.data.subarray(0, n), b.len);
  b.len += n;
}
function nls_bytes_extend_str(b, s) {
  b.reserve(s.length);
  for (let i = 0; i < s.length; i++) b.data[b.len + i] = s.charCodeAt(i);
  b.len += s.length;
}
function nls_bytes_cmp(a, b) {
  const n = Math.min(a.len, b.len);
  for (let i = 0; i < n; i++) if (a.data[i] !== b.data[i]) return a.data[i] < b.data[i] ? -1 : 1;
  return a.len > b.len ? 1 : a.len < b.len ? -1 : 0;
}
function nls_bytes_eq(a, b) {
  return a === b || (a.len === b.len && nls_bytes_cmp(a, b) === 0);
}
function nls_bytes_ct_eq(a, b) {
  if (a.len !== b.len) return false;
  let d = 0;
  for (let i = 0; i < a.len; i++) d |= a.data[i] ^ b.data[i];
  return d === 0;
}
function nls_bytes_find(b, sub) {
  if (sub.len === 0) return { tag: 0, a0: 0 };
  outer: for (let i = 0; i + sub.len <= b.len; i++) {
    for (let j = 0; j < sub.len; j++) if (b.data[i + j] !== sub.data[j]) continue outer;
    return { tag: 0, a0: i };
  }
  return NLS_NONE;
}
function nls_bytes_find_byte(b, v) {
  if (v < 0 || v > 255) return NLS_NONE;
  const i = b.data.subarray(0, b.len).indexOf(v);
  return i >= 0 ? { tag: 0, a0: i } : NLS_NONE;
}
function nls_bytes_starts(b, p) {
  if (p.len > b.len) return false;
  for (let i = 0; i < p.len; i++) if (b.data[i] !== p.data[i]) return false;
  return true;
}
function nls_bytes_ends(b, p) {
  if (p.len > b.len) return false;
  const o = b.len - p.len;
  for (let i = 0; i < p.len; i++) if (b.data[o + i] !== p.data[i]) return false;
  return true;
}
const NLS_HEX = "0123456789abcdef";
function nls_bytes_hex(b) {
  let r = "";
  for (let i = 0; i < b.len; i++) r += NLS_HEX[b.data[i] >> 4] + NLS_HEX[b.data[i] & 15];
  return r;
}
function nls_bytes_from_hex(s) {
  if (s.length % 2 || !/^[0-9a-fA-F]*$/.test(s)) return NLS_NONE;
  const b = new NlsBytes(s.length / 2);
  for (let i = 0; i < s.length; i += 2) b.data[i / 2] = parseInt(s.slice(i, i + 2), 16);
  b.len = s.length / 2;
  return { tag: 0, a0: b };
}
function nls_utf8_valid(p, n) {
  let i = 0;
  while (i < n) {
    const c = p[i];
    if (c < 0x80) {
      i++;
      continue;
    }
    let k, cp, min;
    if ((c & 0xe0) === 0xc0) [k, cp, min] = [1, c & 0x1f, 0x80];
    else if ((c & 0xf0) === 0xe0) [k, cp, min] = [2, c & 0x0f, 0x800];
    else if ((c & 0xf8) === 0xf0) [k, cp, min] = [3, c & 0x07, 0x10000];
    else return false;
    for (let j = 1; j <= k; j++) {
      if (i + j >= n || (p[i + j] & 0xc0) !== 0x80) return false;
      cp = (cp << 6) | (p[i + j] & 0x3f);
    }
    if (cp < min || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) return false;
    i += k + 1;
  }
  return true;
}
function nls_bytes_to_str(b) {
  return nls_utf8_valid(b.data, b.len) ? { tag: 0, a0: nls_bytes_text(b, 0, b.len) } : { tag: 1 };
}
function nls_bytes_repr(b) {
  let r = 'b"';
  for (let i = 0; i < b.len; i++) {
    const c = b.data[i];
    if (c === 34) r += '\\"';
    else if (c === 92) r += "\\\\";
    else if (c === 10) r += "\\n";
    else if (c === 9) r += "\\t";
    else if (c === 13) r += "\\r";
    else if (c >= 0x20 && c < 0x7f) r += String.fromCharCode(c);
    else r += "\\x" + NLS_HEX[c >> 4] + NLS_HEX[c & 15];
  }
  return r + '"';
}
function nls_bytes_fill(b, v, line) {
  if (v < 0 || v > 255) nls_bytes_value_err(v, line);
  b.data.fill(v, 0, b.len);
}
function nls_bytes_resize(b, n, line) {
  if (n < 0) nls_panic(line, `resize(${n}): the length is negative`);
  if (n > b.len) {
    b.reserve(n - b.len);
    b.data.fill(0, b.len, n);
  }
  b.len = n;
}
function nls_bytes_copy_from(b, at, src, line) {
  if (at < 0 || at > b.len || src.len > b.len - at) {
    nls_panic(line, `copy_from: ${src.len} bytes at ${at} do not fit in bytes of length ${b.len}`);
  }
  b.data.set(src.data.subarray(0, src.len), at);
}
function nls_bytes_remove_front(b, n, line) {
  nls_bytes_range_check(b, 0, n, "remove_front", line);
  b.data.copyWithin(0, n, b.len);
  b.len -= n;
}
function nls_bytes_field(b, at, n, line) {
  if (n < 1 || n > 8) nls_panic(line, `an integer field is 1 to 8 bytes wide, not ${n}`);
  if (at < 0 || at > b.len || n > b.len - at) nls_panic(line, `${n} bytes at ${at} do not fit in bytes of length ${b.len}`);
}
function nls_bytes_uint(b, at, n, big, line) {
  nls_bytes_field(b, at, n, line);
  let v = 0n;
  for (let k = 0; k < n; k++) v |= BigInt(b.data[at + k]) << BigInt(8 * (big ? n - 1 - k : k));
  return nls_norm(BigInt.asIntN(64, v), line, "");
}
function nls_bytes_uint_value(n, v, line) {
  if (n < 1 || n > 8) nls_panic(line, `an integer field is 1 to 8 bytes wide, not ${n}`);
  if (n < 8 && (v < 0 || v >= 2 ** (8 * n))) nls_panic(line, `${v} does not fit in ${n} unsigned bytes`);
}
function nls_bytes_write_uint(b, at, n, v, big) {
  const u = BigInt.asUintN(64, BigInt(v));
  for (let k = 0; k < n; k++) b.data[at + k] = Number((u >> BigInt(8 * (big ? n - 1 - k : k))) & 255n);
}
function nls_bytes_put_uint(b, at, n, v, big, line) {
  nls_bytes_uint_value(n, v, line);
  nls_bytes_field(b, at, n, line);
  nls_bytes_write_uint(b, at, n, v, big);
}
function nls_bytes_push_uint(b, n, v, big, line) {
  nls_bytes_uint_value(n, v, line);
  b.reserve(n);
  const at = b.len;
  b.len += n;
  nls_bytes_write_uint(b, at, n, v, big);
}

// -- functions the standard library declares with `extern fn` and the native runtime provides ------------------
function nls_str_join(parts, sep) {
  return parts.join(sep);
}
function nls_byte_at(s, i) {
  return i < 0 || i >= s.length ? -1 : s.charCodeAt(i);
}
function nls_json_scan(s, i) {
  while (i < s.length) {
    const c = s.charCodeAt(i);
    if (c === 34 || c === 92 || c < 0x20) break;
    i++;
  }
  return i;
}
// std.json's reader and writer helpers (lib/std/json.nls), as nls_sys.h has them natively
function nls_json_ws(s, i) {
  while (i < s.length) {
    const c = s.charCodeAt(i);
    if (c !== 32 && c !== 10 && c !== 13 && c !== 9) break;
    i++;
  }
  return i;
}
function nls_json_int(s, a, b) {
  // the int written in s[a..b], already checked to fit in 64 bits
  return nls_norm(BigInt(s.slice(a, b)), 0, "json");
}
function nls_json_float(s, a, b) {
  return Number(s.slice(a, b));
}
function nls_json_key(cache, s, a, b) {
  return s.slice(a, b);
}
function nls_json_put_raw(b, s) {
  b.reserve(s.length);
  for (let i = 0; i < s.length; i++) b.data[b.len++] = s.charCodeAt(i);
}
function nls_json_put_str(b, s) {
  nls_json_put_raw(b, nls_json_quote(s));
}
function nls_json_put_int(b, n) {
  nls_json_put_raw(b, String(n));
}
function nls_json_put_float(b, x) {
  nls_json_put_raw(b, isFinite(x) ? nls_float(x) : "null");
}
function nls_json_text(b) {
  return nls_bytes_text(b, 0, b.len);
}
function nls_json_quote(s) {
  if (!/[\x00-\x1f"\\]/.test(s)) return '"' + s + '"';
  let r = '"';
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c === 34) r += '\\"';
    else if (c === 92) r += "\\\\";
    else if (c === 10) r += "\\n";
    else if (c === 13) r += "\\r";
    else if (c === 9) r += "\\t";
    else if (c === 8) r += "\\b";
    else if (c === 12) r += "\\f";
    else if (c < 0x20) r += "\\u00" + NLS_HEX[c >> 4] + NLS_HEX[c & 15];
    else r += s[i];
  }
  return r + '"';
}
function nls_find_from(s, sub, from) {
  if (from < 0) from = 0;
  if (from > s.length) return -1;
  return s.indexOf(sub, from);
}
// std.web: a request with the platform's fetch; done gets the status and body (as byte strings), or the error
function nls_web_fetch(method, url, headers, body, done) {
  const h = {};
  for (const line of headers) {
    const t = nls_text(line);
    const i = t.indexOf(":");
    if (i > 0) h[t.slice(0, i).trim()] = t.slice(i + 1).trim();
  }
  const m = nls_text(method);
  const init = { method: m, headers: h };
  if (m !== "GET" && m !== "HEAD") init.body = nls_text(body);
  let r;
  try {
    r = fetch(nls_text(url), init);
  } catch (e) {
    Promise.resolve().then(() => done(0, "", nls_utf8(String((e && e.message) || e))));
    return;
  }
  r.then(
    (res) => res.text().then((t) => done(res.status, nls_utf8(t), "")),
    (e) => done(0, "", nls_utf8(String((e && e.message) || e))),
  );
}
// std.web: step(seconds since the last frame) before each frame the browser draws, while it returns true
function nls_web_frame(step) {
  const next = typeof requestAnimationFrame === "function" ? requestAnimationFrame : (f) => setTimeout(() => f(Date.now()), 16);
  let last = -1;
  const tick = (t) => {
    const dt = last < 0 ? 0 : (t - last) / 1000;
    last = t;
    if (step(dt)) next(tick);
  };
  next(tick);
}
// std.web: whether a CSS media query matches now (false without matchMedia)
function nls_web_matches(q) {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return false;
  return window.matchMedia(nls_text(q)).matches;
}
// std.web: seen(true) when the element comes on screen, seen(false) when it leaves; seen(true) once if unknown
function nls_web_on_visible(id, seen) {
  const doc = typeof document !== "undefined" ? document : null;
  const el = doc && doc.getElementById(nls_text(id));
  if (!el || typeof IntersectionObserver !== "function") {
    setTimeout(() => seen(true), 0);
    return;
  }
  let last = null;
  new IntersectionObserver((entries) => {
    const v = entries[entries.length - 1].isIntersecting;
    if (v !== last) {
      last = v;
      seen(v);
    }
  }).observe(el);
}
// std.web: focus the element with this id after the update under way is on the page
function nls_web_focus(id) {
  if (typeof document === "undefined") return;
  const t = nls_text(id);
  setTimeout(() => {
    const el = document.getElementById(t);
    if (el && typeof el.focus === "function") el.focus();
  }, 0);
}
// std.web: keep the page from scrolling behind a dialog
function nls_web_lock_scroll(on) {
  if (typeof document === "undefined") return;
  document.documentElement.style.overflow = on ? "hidden" : "";
}
// std.webgl: WebGL 2 objects in one table, handed to the program as numbers (0 is none); errors in nls_gl_err
const nls_gl = [null];
let nls_gl_err = "";
function nls_gl_keep(x) {
  nls_gl.push(x);
  return nls_gl.length - 1;
}
function nls_web_gl_open(id) {
  const doc = typeof document !== "undefined" ? document : null;
  const c = doc && doc.getElementById(nls_text(id));
  if (!c || typeof c.getContext !== "function") {
    nls_gl_err = nls_utf8("no <canvas> with the id " + nls_text(id) + " on the page");
    return 0;
  }
  const ctx = c.getContext("webgl2");
  if (!ctx) {
    nls_gl_err = nls_utf8("this browser has no WebGL 2");
    return 0;
  }
  return nls_gl_keep({ gl: ctx, canvas: c, err: "" });
}
function nls_web_gl_error(g) {
  return g ? nls_gl[g].err : nls_gl_err;
}
function nls_web_gl_program(g, vs, fs) {
  const o = nls_gl[g];
  const gl = o.gl;
  const shader = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, nls_text(src));
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      o.err = nls_utf8((type === gl.VERTEX_SHADER ? "vertex" : "fragment") + " shader: " + gl.getShaderInfoLog(sh));
      return null;
    }
    return sh;
  };
  const v = shader(gl.VERTEX_SHADER, vs);
  const f = v && shader(gl.FRAGMENT_SHADER, fs);
  if (!f) return 0;
  const p = gl.createProgram();
  gl.attachShader(p, v);
  gl.attachShader(p, f);
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    o.err = nls_utf8("program: " + gl.getProgramInfoLog(p));
    return 0;
  }
  return nls_gl_keep(p);
}
function nls_web_gl_buffer(g, data) {
  const gl = nls_gl[g].gl;
  const b = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
  return nls_gl_keep(b);
}
function nls_web_gl_indices(g, data) {
  const gl = nls_gl[g].gl;
  const b = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(data.map(Number)), gl.STATIC_DRAW);
  return nls_gl_keep(b);
}
function nls_web_gl_resize(g) {
  const o = nls_gl[g];
  const r = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;
  const w = Math.max(1, Math.round(o.canvas.clientWidth * r));
  const h = Math.max(1, Math.round(o.canvas.clientHeight * r));
  if (o.canvas.width !== w || o.canvas.height !== h) {
    o.canvas.width = w;
    o.canvas.height = h;
  }
  o.gl.viewport(0, 0, w, h);
  return [w, h];
}
function nls_web_gl_clear(g, r, gr, b, a) {
  const gl = nls_gl[g].gl;
  gl.clearColor(r, gr, b, a);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
}
function nls_web_gl_depth(g, on) {
  const gl = nls_gl[g].gl;
  if (on) gl.enable(gl.DEPTH_TEST);
  else gl.disable(gl.DEPTH_TEST);
}
function nls_web_gl_blend(g, mode) {
  const gl = nls_gl[g].gl;
  const m = nls_text(mode); // std.webgl checked the name
  if (m === "off") {
    gl.disable(gl.BLEND);
    return;
  }
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, m === "add" ? gl.ONE : gl.ONE_MINUS_SRC_ALPHA);
}
function nls_web_gl_use(g, p) {
  nls_gl[g].gl.useProgram(nls_gl[p]);
}
function nls_web_gl_attribute(g, p, name, b, size) {
  const gl = nls_gl[g].gl;
  const at = gl.getAttribLocation(nls_gl[p], nls_text(name));
  if (at < 0) return;
  gl.bindBuffer(gl.ARRAY_BUFFER, nls_gl[b]);
  gl.enableVertexAttribArray(at);
  gl.vertexAttribPointer(at, Number(size), gl.FLOAT, false, 0, 0);
}
function nls_web_gl_uniform(g, p, name, v) {
  const gl = nls_gl[g].gl;
  const at = gl.getUniformLocation(nls_gl[p], nls_text(name));
  if (at === null) return;
  if (v.length === 16) gl.uniformMatrix4fv(at, false, v);
  else if (v.length === 1) gl.uniform1f(at, v[0]);
  else if (v.length === 2) gl.uniform2fv(at, v);
  else if (v.length === 3) gl.uniform3fv(at, v);
  else gl.uniform4fv(at, v); // std.webgl checked the length
}
function nls_gl_mode(gl, m) {
  // std.webgl checked the name
  const modes = { triangles: gl.TRIANGLES, triangle_strip: gl.TRIANGLE_STRIP, triangle_fan: gl.TRIANGLE_FAN };
  const lines = { lines: gl.LINES, line_strip: gl.LINE_STRIP, points: gl.POINTS };
  return modes[m] !== undefined ? modes[m] : lines[m];
}
function nls_web_gl_draw(g, mode, n) {
  const gl = nls_gl[g].gl;
  gl.drawArrays(nls_gl_mode(gl, mode), 0, Number(n));
}
function nls_web_gl_draw_indexed(g, mode, b, n) {
  const gl = nls_gl[g].gl;
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, nls_gl[b]);
  gl.drawElements(nls_gl_mode(gl, mode), Number(n), gl.UNSIGNED_SHORT, 0);
}
// std.webgpu: devices, pipelines and buffers in the same table as std.webgl's objects
function nls_web_gpu_open(id, done) {
  const fail = (m) => Promise.resolve().then(() => done(0, nls_utf8(m)));
  const doc = typeof document !== "undefined" ? document : null;
  const c = doc && doc.getElementById(nls_text(id));
  if (!c) return fail("no <canvas> with the id " + nls_text(id) + " on the page");
  if (typeof navigator === "undefined" || !navigator.gpu) return fail("this browser has no WebGPU");
  navigator.gpu
    .requestAdapter()
    .then((a) => {
      if (!a) throw new Error("no WebGPU adapter on this machine");
      return a.requestDevice();
    })
    .then(
      (dev) => {
        const ctx = c.getContext("webgpu");
        const format = navigator.gpu.getPreferredCanvasFormat();
        ctx.configure({ device: dev, format, alphaMode: "premultiplied" });
        const o = { dev, ctx, canvas: c, format, err: "" };
        dev.addEventListener("uncapturederror", (e) => {
          o.err = nls_utf8(String((e.error && e.error.message) || e.error));
        });
        done(nls_gl_keep(o), "");
      },
      (e) => done(0, nls_utf8(String((e && e.message) || e))),
    );
}
function nls_web_gpu_error(g) {
  const e = nls_gl[g].err;
  nls_gl[g].err = "";
  return e;
}
function nls_web_gpu_pipeline(g, code, vs, fs, sizes) {
  const o = nls_gl[g];
  const m = o.dev.createShaderModule({ code: nls_text(code) });
  let at = 0;
  const attributes = sizes.map((n, i) => {
    const k = Number(n);
    const a = { shaderLocation: i, offset: at * 4, format: k === 1 ? "float32" : "float32x" + k };
    at += k;
    return a;
  });
  const p = o.dev.createRenderPipeline({
    layout: "auto",
    vertex: { module: m, entryPoint: nls_text(vs), buffers: [{ arrayStride: at * 4, attributes }] },
    fragment: { module: m, entryPoint: nls_text(fs), targets: [{ format: o.format }] },
    primitive: { topology: "triangle-list" },
  });
  return nls_gl_keep({ p, groups: new Map() });
}
function nls_web_gpu_buffer(g, data, uniform) {
  const d = nls_gl[g].dev;
  const a = new Float32Array(data);
  const usage = (uniform ? GPUBufferUsage.UNIFORM : GPUBufferUsage.VERTEX) | GPUBufferUsage.COPY_DST;
  const b = d.createBuffer({ size: Math.max(16, Math.ceil(a.byteLength / 16) * 16), usage });
  d.queue.writeBuffer(b, 0, a);
  return nls_gl_keep(b);
}
function nls_web_gpu_write(g, b, data) {
  nls_gl[g].dev.queue.writeBuffer(nls_gl[b], 0, new Float32Array(data));
}
function nls_web_gpu_resize(g) {
  const o = nls_gl[g];
  const r = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;
  const w = Math.max(1, Math.round(o.canvas.clientWidth * r));
  const h = Math.max(1, Math.round(o.canvas.clientHeight * r));
  if (o.canvas.width !== w || o.canvas.height !== h) {
    o.canvas.width = w;
    o.canvas.height = h;
  }
  return [w, h];
}
function nls_web_gpu_draw(g, p, vb, ub, n, clear) {
  const o = nls_gl[g];
  const pp = nls_gl[p];
  const enc = o.dev.createCommandEncoder();
  const pass = enc.beginRenderPass({
    colorAttachments: [
      {
        view: o.ctx.getCurrentTexture().createView(),
        clearValue: { r: clear[0], g: clear[1], b: clear[2], a: clear[3] },
        loadOp: "clear",
        storeOp: "store",
      },
    ],
  });
  pass.setPipeline(pp.p);
  if (ub) {
    let bg = pp.groups.get(ub);
    if (!bg) {
      const entries = [{ binding: 0, resource: { buffer: nls_gl[ub] } }];
      bg = o.dev.createBindGroup({ layout: pp.p.getBindGroupLayout(0), entries });
      pp.groups.set(ub, bg);
    }
    pass.setBindGroup(0, bg);
  }
  pass.setVertexBuffer(0, nls_gl[vb]);
  pass.draw(Number(n));
  pass.end();
  o.dev.queue.submit([enc.finish()]);
}
function nls_os_time_ms() {
  return Date.now();
}
function nls_os_clock_ns() {
  return NLS_NODE ? Number(process.hrtime.bigint()) : Math.round(performance.now() * 1e6);
}

// -- Option, Result and math helpers ---------------------------------------------------------------------------
function nls_q(v) {
  if (v.tag === 1) throw new NlsRet(v);
  return v.a0;
}
function nls_or(v, d) {
  return v.tag === 0 ? v.a0 : d;
}
function nls_unwrap(v, line, msg) {
  if (v.tag !== 0) nls_panic(line, msg === null ? "unwrap on None" : msg);
  return v.a0;
}
function nls_unwrap_res(v, want, line, msg, label, show) {
  if (v.tag !== want) nls_panic(line, msg === null ? label + show(v.a0) + ")" : msg + ": " + show(v.a0));
  return v.a0;
}
function nls_pow(x, y) {
  // C's pow where JavaScript's ** differs: 1 to any power, and -1 to an infinite power, are 1
  if (x === 1 || (x === -1 && (y === Infinity || y === -Infinity))) return 1;
  return Math.pow(x, y);
}
function nls_fmin(a, b) {
  return a !== a ? b : b !== b ? a : Math.min(a, b);
}
function nls_fmax(a, b) {
  return a !== a ? b : b !== b ? a : Math.max(a, b);
}
