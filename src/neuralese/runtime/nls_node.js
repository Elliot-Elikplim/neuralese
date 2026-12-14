// The operating system for JavaScript programs that run on Node.js as tools (jsgen.generate_host, `nlsc node`;
// decision 0045): the extern functions of std.fs, std.os, std.io and part of std.crypto, as nls_sys.h gives them to
// native programs, on node:fs, node:child_process and node:crypto. It is pasted after nls_core.js. An extern a
// program calls that is not defined here panics when it runs (nls_unsupported).
//
// The conventions are the native ones: a function that fails records a message that nls_sys_error() returns and
// clears, and returns an empty value or -1. Paths and file contents are Neuralese strings (one UTF-8 byte per code
// unit); paths are decoded to JavaScript strings for Node, and names read back are encoded again.

const nls_node_fs = require("fs");
const nls_node_path = require("path");
const nls_node_cp = require("child_process");
let nls_err = "";
let nls_run_code = 0;
let nls_file_st = 0; // nls_file_read_line: 0 a line, 2 the end of the file, 3 an error
const nls_files_open = new Map(); // handle -> {fd, at, buf} for std.io; 0, 1 and 2 are stdin, stdout and stderr
let nls_file_next = 3;

// the C library's message for a Node error code, as strerror gives it, else Node's own message
const NLS_ERRNO = {
  ENOENT: "No such file or directory",
  EEXIST: "File exists",
  EACCES: "Permission denied",
  EPERM: "Operation not permitted",
  EISDIR: "Is a directory",
  ENOTDIR: "Not a directory",
  ENOTEMPTY: "Directory not empty",
  EBUSY: "Device or resource busy",
  EINVAL: "Invalid argument",
  EMFILE: "Too many open files",
  ENOSPC: "No space left on device",
  EROFS: "Read-only file system",
  EXDEV: "Invalid cross-device link",
  ENAMETOOLONG: "File name too long",
  ELOOP: "Too many levels of symbolic links",
  EBADF: "Bad file descriptor",
  EPIPE: "Broken pipe",
};
function nls_fail(what, e) {
  const detail = e === null ? null : (e && e.code && NLS_ERRNO[e.code]) || (e && e.message) || String(e);
  nls_err = detail === null ? what : `${what}: ${detail}`;
}
function nls_sys_error() {
  const e = nls_err;
  nls_err = "";
  return e;
}
function nls_unsupported(line, msg) {
  nls_panic(line, `${nls_text(msg)} (this program runs on Node.js)`);
}
// Paths. The compiler works with POSIX paths, so on Windows a path crosses as /C:/Users/x: the working directory,
// arguments that name files and environment variables that hold a Windows path are given in that form, and every
// path handed to Node is turned back into C:/Users/x.
const NLS_WIN = process.platform === "win32";
function nls_p(path) {
  const p = nls_text(path);
  return NLS_WIN && /^\/[A-Za-z]:([\/\\]|$)/.test(p) ? p.slice(1) : p;
}
// A Windows path as the program sees it: / between parts, and /C:/ for a drive.
function nls_posix(p) {
  if (!NLS_WIN) return p;
  const q = p.replace(/\\/g, "/");
  return /^[A-Za-z]:(\/|$)/.test(q) ? "/" + q : q;
}
// An argument or environment value for another program: a path in it, alone or after NAME= or --flag=, in the
// system's own form.
function nls_native(v) {
  const t = nls_text(v);
  return NLS_WIN ? t.replace(/^((?:-*[A-Za-z0-9_.-]+=)?)\/([A-Za-z]:(?:[\/\\]|$))/, "$1$2") : t;
}
function nls_win_path(v) {
  return NLS_WIN && !v.includes(";") && (/^[A-Za-z]:[\/\\]/.test(v) || /\\/.test(v));
}
function nls_buf(s) {
  return Buffer.from(s, "latin1");
}

// -- std.fs ----------------------------------------------------------------------------------------------------
function nls_fs_read(path) {
  try {
    return nls_node_fs.readFileSync(nls_p(path)).toString("latin1");
  } catch (e) {
    nls_fail(path, e);
    return "";
  }
}
function nls_fs_read_lines(path) {
  const text = nls_fs_read(path);
  if (nls_err !== "" || text === "") return [];
  const lines = text.split("\n");
  if (lines[lines.length - 1] === "") lines.pop();
  return lines.map((l) => (l.includes("\r") ? l.replace(/\r/g, "") : l));
}
function nls_fs_write(path, data, append) {
  try {
    const b = nls_buf(data);
    if (append) nls_node_fs.appendFileSync(nls_p(path), b);
    else nls_node_fs.writeFileSync(nls_p(path), b);
    return b.length;
  } catch (e) {
    nls_fail(path, e);
    return -1;
  }
}
function nls_node_stat(path) {
  try {
    return nls_node_fs.statSync(nls_p(path));
  } catch (e) {
    return null;
  }
}
function nls_fs_exists(path) {
  return nls_node_stat(path) !== null;
}
function nls_fs_is_dir(path) {
  const st = nls_node_stat(path);
  return st !== null && st.isDirectory();
}
function nls_fs_is_file(path) {
  const st = nls_node_stat(path);
  return st !== null && st.isFile();
}
function nls_fs_size(path) {
  try {
    return nls_node_fs.statSync(nls_p(path)).size;
  } catch (e) {
    nls_fail(path, e);
    return -1;
  }
}
function nls_fs_list(path) {
  try {
    const names = nls_node_fs.readdirSync(nls_p(path)).map(nls_utf8);
    return names.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  } catch (e) {
    nls_fail(path, e);
    return [];
  }
}
function nls_fs_mkdir(path) {
  try {
    nls_node_fs.mkdirSync(nls_p(path), { recursive: true });
    return 0;
  } catch (e) {
    nls_fail(path, e);
    return -1;
  }
}
function nls_fs_remove(path) {
  try {
    const p = nls_p(path);
    if (nls_node_fs.lstatSync(p).isDirectory()) nls_node_fs.rmdirSync(p);
    else nls_node_fs.unlinkSync(p);
    return 0;
  } catch (e) {
    nls_fail(path, e);
    return -1;
  }
}
function nls_fs_rename(from, to) {
  try {
    nls_node_fs.renameSync(nls_p(from), nls_p(to));
    return 0;
  } catch (e) {
    nls_fail(from, e);
    return -1;
  }
}
function nls_fs_touch(path) {
  try {
    const now = new Date();
    nls_node_fs.utimesSync(nls_p(path), now, now);
    return 0;
  } catch (e) {
    nls_fail(path, e);
    return -1;
  }
}

// -- std.os ----------------------------------------------------------------------------------------------------
// The program's arguments, the program first: the script Node runs stands where the native executable would.
function nls_os_args() {
  return process.argv.slice(1).map((a) => {
    if (nls_win_path(a) && (nls_node_fs.existsSync(a) || nls_node_fs.existsSync(nls_node_path.dirname(a)))) {
      a = nls_posix(a);
    }
    return nls_utf8(a);
  });
}
function nls_os_has_env(name) {
  return Object.prototype.hasOwnProperty.call(process.env, nls_text(name));
}
function nls_os_env(name) {
  const v = process.env[nls_text(name)];
  return v === undefined ? "" : nls_utf8(nls_win_path(v) ? nls_posix(v) : v);
}
function nls_os_set_env(name, value) {
  try {
    process.env[nls_text(name)] = nls_text(value);
    return true;
  } catch (e) {
    return false;
  }
}
function nls_os_sleep_ms(ms) {
  if (ms > 0) Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
}
function nls_os_cpus() {
  const os = require("os");
  return typeof os.availableParallelism === "function" ? os.availableParallelism() : os.cpus().length || 1;
}
function nls_os_pid() {
  return process.pid;
}
function nls_os_cwd() {
  return nls_utf8(nls_posix(process.cwd()));
}
// A shell command (sh, or cmd.exe on Windows) and its standard output; its exit code is kept for nls_os_run_status.
function nls_os_run(cmd) {
  nls_flush();
  const r = nls_node_cp.spawnSync(nls_text(cmd), {
    shell: true,
    stdio: ["inherit", "pipe", "inherit"],
    maxBuffer: 1 << 30,
  });
  if (r.error) {
    nls_fail(cmd, r.error);
    nls_run_code = -1;
    return "";
  }
  nls_run_code = r.status === null ? -1 : r.status;
  return r.stdout.toString("latin1");
}
function nls_os_run_status() {
  return nls_run_code;
}
function nls_os_call(cmd) {
  nls_flush();
  const r = nls_node_cp.spawnSync(nls_text(cmd), { shell: true, stdio: "inherit" });
  if (r.error) {
    nls_fail(cmd, r.error);
    return -1;
  }
  return r.status === null ? -1 : r.status;
}

// A program run without a shell (std.os.exec). On Windows a program found on PATH may be a .cmd or .bat file
// (npm's commands are); Node runs those only through cmd.exe, so they are run that way with each argument quoted.
function nls_os_exec(argv, env, dir, input, capture) {
  nls_run_code = -1;
  if (argv.length === 0) {
    nls_err = "exec: no program given";
    return "";
  }
  nls_flush();
  const e = Object.assign({}, process.env);
  for (const kv of env) {
    const t = nls_native(kv);
    const i = t.indexOf("=");
    if (i > 0) e[t.slice(0, i)] = t.slice(i + 1);
  }
  const args = argv.map(nls_native);
  const opts = { env: e, stdio: capture ? "pipe" : "inherit", maxBuffer: 1 << 30 };
  if (capture) opts.input = nls_buf(input);
  if (dir !== "") opts.cwd = nls_p(dir);
  let r;
  const exe = NLS_WIN ? nls_win_find(args[0], e) : args[0];
  if (NLS_WIN && /\.(cmd|bat)$/i.test(exe)) {
    const q = (a) => '"' + a.replace(/"/g, '""') + '"';
    opts.shell = true;
    opts.windowsVerbatimArguments = true;
    r = nls_node_cp.spawnSync([q(exe)].concat(args.slice(1).map(q)).join(" "), opts);
  } else {
    r = nls_node_cp.spawnSync(exe, args.slice(1), opts);
  }
  if (r.error) {
    if (r.error.code === "ENOENT") {
      const msg = `cannot start ${args[0]}: No such file or directory\n`;
      nls_run_code = 127;
      if (capture) return nls_utf8(msg);
      process.stderr.write(msg);
      return "";
    }
    nls_fail(argv[0], r.error);
    return "";
  }
  nls_run_code = r.status === null ? 128 + (require("os").constants.signals[r.signal] || 0) : r.status;
  return capture ? r.stdout.toString("latin1") + r.stderr.toString("latin1") : "";
}
// argv[0] as Windows finds it on PATH with the extensions in PATHEXT, or as it is when it has a folder or is not found
function nls_win_find(name, env) {
  if (/[\/\\]/.test(name)) return name;
  const exts = (env.PATHEXT || ".COM;.EXE;.BAT;.CMD").split(";").filter((x) => x);
  const dirs = (env.PATH || env.Path || "").split(";").filter((x) => x);
  const has = /\.[^.]+$/.test(name);
  for (const d of dirs) {
    if (has && nls_node_fs.existsSync(nls_node_path.join(d, name))) return nls_node_path.join(d, name);
    for (const x of exts) {
      const f = nls_node_path.join(d, name + x.toLowerCase());
      if (nls_node_fs.existsSync(f)) return f;
    }
  }
  return name;
}
function nls_os_platform() {
  const p = process.platform;
  return p === "win32" ? "windows" : p === "darwin" ? "macos" : p === "linux" ? "linux" : p === "freebsd" ? "freebsd" : "unix";
}

// -- std.io ----------------------------------------------------------------------------------------------------
function nls_file_open(path, mode) {
  try {
    const fd = nls_node_fs.openSync(nls_p(path), mode === 0 ? "r" : mode === 1 ? "w" : "a");
    if (mode === 0 && nls_node_fs.fstatSync(fd).isDirectory()) {
      nls_node_fs.closeSync(fd);
      nls_fail(path, { code: "EISDIR" });
      return -1;
    }
    const h = nls_file_next++;
    nls_files_open.set(h, { fd: fd, at: mode === 2 ? null : 0, buf: "" });
    return h;
  } catch (e) {
    nls_fail(path, e);
    return -1;
  }
}
function nls_node_file(h) {
  if (h >= 0 && h <= 2) {
    if (!nls_files_open.has(h)) nls_files_open.set(h, { fd: h, at: null, buf: "" });
    return nls_files_open.get(h);
  }
  const f = nls_files_open.get(h);
  if (f === undefined) nls_fail("file", { code: "EBADF" });
  return f === undefined ? null : f;
}
function nls_node_write(h, buf) {
  const f = nls_node_file(h);
  if (f === null) return -1;
  if (h === 1 || h === 2) nls_flush();
  try {
    let off = 0;
    while (off < buf.length) {
      try {
        const n = nls_node_fs.writeSync(f.fd, buf, off, buf.length - off, f.at);
        off += n;
        if (f.at !== null) f.at += n;
      } catch (e) {
        if (e.code !== "EAGAIN") throw e;
      }
    }
    return buf.length;
  } catch (e) {
    nls_fail("write", e);
    return -1;
  }
}
function nls_file_write(h, data) {
  return nls_node_write(h, Buffer.from(data.data.buffer, data.data.byteOffset, data.len));
}
function nls_file_write_str(h, s) {
  return nls_node_write(h, nls_buf(s));
}
function nls_file_flush(h) {
  if (h === 1 || h === 2) nls_flush();
  return nls_node_file(h) === null ? -1 : 0;
}
// Up to n bytes from the file, after what read_line has read ahead.
function nls_node_read(f, n) {
  let ahead = "";
  if (f.buf.length > 0) {
    ahead = f.buf.slice(0, n);
    f.buf = f.buf.slice(ahead.length);
    if (ahead.length === n) return nls_bytes_from_str(ahead);
  }
  const b = Buffer.alloc(n - ahead.length);
  let got;
  for (;;) {
    try {
      got = nls_node_fs.readSync(f.fd, b, 0, b.length, f.at);
      break;
    } catch (e) {
      if (e.code === "EAGAIN") continue;
      if (e.code === "EOF") {
        got = 0;
        break;
      }
      throw e;
    }
  }
  if (f.at !== null) f.at += got;
  return nls_bytes_from_str(ahead + b.subarray(0, got).toString("latin1"));
}
function nls_file_read(h, n) {
  const f = nls_node_file(h);
  if (f === null) return nls_bytes_make([]);
  try {
    return nls_node_read(f, n);
  } catch (e) {
    nls_fail("read", e);
    return nls_bytes_make([]);
  }
}
function nls_file_read_full(h, n) {
  const f = nls_node_file(h);
  if (f === null) return nls_bytes_make([]);
  try {
    let s = "";
    while (s.length < n) {
      const b = nls_node_read(f, n - s.length);
      if (b.len === 0) break;
      s += nls_bytes_text(b, 0, b.len);
    }
    return nls_bytes_from_str(s);
  } catch (e) {
    nls_fail("read", e);
    return nls_bytes_make([]);
  }
}
function nls_file_read_all(h) {
  const f = nls_node_file(h);
  if (f === null) return nls_bytes_make([]);
  try {
    const parts = [f.buf];
    f.buf = "";
    for (;;) {
      const b = nls_node_read(f, 65536);
      if (b.len === 0) break;
      parts.push(nls_bytes_text(b, 0, b.len));
    }
    return nls_bytes_from_str(parts.join(""));
  } catch (e) {
    nls_fail("read", e);
    return nls_bytes_make([]);
  }
}
function nls_file_read_line(h) {
  const f = nls_node_file(h);
  if (f === null) {
    nls_file_st = 3;
    return "";
  }
  try {
    for (;;) {
      const j = f.buf.indexOf("\n");
      if (j >= 0) {
        let line = f.buf.slice(0, j);
        f.buf = f.buf.slice(j + 1);
        if (line.endsWith("\r")) line = line.slice(0, -1);
        nls_file_st = 0;
        return line;
      }
      const ahead = f.buf;
      f.buf = "";
      const b = nls_node_read(f, 65536);
      if (b.len === 0) {
        nls_file_st = ahead.length > 0 ? 0 : 2;
        return ahead.endsWith("\r") ? ahead.slice(0, -1) : ahead;
      }
      f.buf = ahead + nls_bytes_text(b, 0, b.len);
    }
  } catch (e) {
    nls_fail("read", e);
    nls_file_st = 3;
    return "";
  }
}
function nls_file_state() {
  return nls_file_st;
}
function nls_file_seek(h, pos, whence) {
  const f = nls_node_file(h);
  if (f === null) return -1;
  try {
    const cur = f.at === null ? 0 : f.at - f.buf.length;
    const end = nls_node_fs.fstatSync(f.fd).size;
    const at = whence === 0 ? pos : whence === 1 ? cur + pos : end + pos;
    if (at < 0) {
      nls_fail("seek", { code: "EINVAL" });
      return -1;
    }
    f.at = at;
    f.buf = "";
    return at;
  } catch (e) {
    nls_fail("seek", e);
    return -1;
  }
}
function nls_file_close(h) {
  const f = nls_node_file(h);
  if (f === null) return -1;
  if (h <= 2) return 0;
  nls_files_open.delete(h);
  try {
    nls_node_fs.closeSync(f.fd);
    return 0;
  } catch (e) {
    nls_fail("close", e);
    return -1;
  }
}

// -- std.crypto (hashes and random bytes) ----------------------------------------------------------------------
function nls_node_hash(alg, data) {
  const h = require("crypto").createHash(alg);
  h.update(data.data.subarray(0, data.len));
  return nls_bytes_make(h.digest());
}
function nls_crypto_sha2(data, bits) {
  return nls_node_hash(bits === 224 ? "sha224" : bits === 384 ? "sha384" : bits === 512 ? "sha512" : "sha256", data);
}
function nls_crypto_sha3(data, bits) {
  return nls_node_hash(`sha3-${bits}`, data);
}
function nls_crypto_random(n) {
  return nls_bytes_make(require("crypto").randomBytes(n));
}

// -- std.bits --------------------------------------------------------------------------------------------------
function nls_bits_wrapping_add(a, b) {
  return nls_bits(BigInt(a) + BigInt(b));
}
function nls_bits_wrapping_sub(a, b) {
  return nls_bits(BigInt(a) - BigInt(b));
}
function nls_bits_wrapping_mul(a, b) {
  return nls_bits(BigInt(a) * BigInt(b));
}
function nls_bits_popcount(x) {
  let v = BigInt.asUintN(64, BigInt(x));
  let n = 0;
  while (v) {
    n += Number(v & 1n);
    v >>= 1n;
  }
  return n;
}
function nls_bits_leading_zeros(x) {
  const v = BigInt.asUintN(64, BigInt(x));
  return v === 0n ? 64 : 64 - v.toString(2).length;
}
function nls_bits_trailing_zeros(x) {
  let v = BigInt.asUintN(64, BigInt(x));
  if (v === 0n) return 64;
  let n = 0;
  while (!(v & 1n)) {
    n++;
    v >>= 1n;
  }
  return n;
}
function nls_bits_f64(x) {
  const d = new DataView(new ArrayBuffer(8));
  d.setFloat64(0, x);
  return nls_bits(d.getBigInt64(0));
}
function nls_bits_f32(x) {
  const d = new DataView(new ArrayBuffer(4));
  d.setFloat32(0, x);
  return d.getUint32(0);
}
