#!/usr/bin/env node
// The `neuralese` command through npm and npx. It runs Neuralese in one of two ways (decision 0045):
//
//   - The compiler compiled to JavaScript (lib/nlsc.js, with the standard library and runtime next to it), run by
//     this Node.js. It needs no download and no C compiler, and works on every system Node.js runs on. The web
//     commands use it everywhere: js, web, build --web and run --js. Where there is no native download (Windows,
//     macOS), check, c, new and lint use it too.
//   - The native release for Linux on x86_64, for everything else there: the first run downloads the release of this
//     package's version from GitHub, checks it against its published SHA-256 and unpacks it into a cache folder.
//
// Either way the arguments go to the `neuralese` command and its exit code is this command's exit code. The cache
// is $NEURALESE_CACHE, else $XDG_CACHE_HOME/neuralese, else ~/.cache/neuralese, one folder per version.
// NEURALESE_NPM=js or native picks one way for every command.
"use strict";

const { spawnSync } = require("node:child_process");
const crypto = require("node:crypto");
const fs = require("node:fs");
const https = require("node:https");
const os = require("node:os");
const path = require("node:path");

const REPO = "Elliot-Elikplim/neuralese";
const VERSION = require("../package.json").version;
const NAME = `neuralese-${VERSION}-linux-x86_64`;
const LIB = path.join(__dirname, "..", "lib");
const NATIVE = process.platform === "linux" && process.arch === "x64";

function fail(msg) {
  process.stderr.write(`neuralese: ${msg}\n`);
  process.exit(1);
}

function exitLike(run, what) {
  if (run.error) fail(`could not run ${what}: ${run.error.message}`);
  if (run.signal) process.kill(process.pid, run.signal);
  process.exit(run.status === null ? 1 : run.status);
}

// The command the arguments name: the first one that is not an option ("" for none, as in `neuralese --version`).
function command(args) {
  for (const a of args) if (!a.startsWith("-")) return a;
  return "";
}

// Whether the JavaScript compiler runs these arguments.
function useJs(args) {
  if (process.env.NEURALESE_NPM === "js") return true;
  if (process.env.NEURALESE_NPM === "native") return false;
  const cmd = command(args);
  if (cmd === "js" || cmd === "web") return true;
  if (cmd === "build" && args.includes("--web")) return true;
  if (cmd === "run" && args.includes("--js")) return true;
  if (NATIVE) return false;
  return ["", "help", "check", "c", "new", "lint"].includes(cmd);
}

function runJs(args) {
  const env = Object.assign({}, process.env);
  env.NEURALESE_STD = env.NEURALESE_STD || path.join(LIB, "std");
  env.NEURALESE_RUNTIME = env.NEURALESE_RUNTIME || path.join(LIB, "runtime");
  env.NEURALESE_VERSION = VERSION;
  env.NEURALESE_NODE = env.NEURALESE_NODE || process.execPath;
  // The compiler recurses as deep as the programs it reads nest; run --js gives programs the same stack.
  const run = spawnSync(process.execPath, ["--stack-size=4000", path.join(LIB, "nlsc.js"), "neuralese", ...args], {
    stdio: "inherit",
    env: env,
  });
  exitLike(run, "the Neuralese compiler");
}

function cacheRoot() {
  if (process.env.NEURALESE_CACHE) return process.env.NEURALESE_CACHE;
  const base = process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache");
  return path.join(base, "neuralese");
}

// The body of url, following GitHub's redirects to its download host.
function download(url, redirects = 5) {
  return new Promise((resolve, reject) => {
    const req = https.get(url, { headers: { "User-Agent": "neuralese-npm" } }, (res) => {
      if ([301, 302, 303, 307, 308].includes(res.statusCode) && res.headers.location && redirects > 0) {
        res.resume();
        resolve(download(new URL(res.headers.location, url).toString(), redirects - 1));
        return;
      }
      if (res.statusCode !== 200) {
        res.resume();
        reject(new Error(`${url} answered ${res.statusCode}`));
        return;
      }
      const parts = [];
      res.on("data", (c) => parts.push(c));
      res.on("end", () => resolve(Buffer.concat(parts)));
      res.on("error", reject);
    });
    req.setTimeout(120000, () => req.destroy(new Error(`${url} took too long`)));
    req.on("error", reject);
  });
}

async function install(dir) {
  const url = `https://github.com/${REPO}/releases/download/v${VERSION}/${NAME}.tar.gz`;
  process.stderr.write(`neuralese: downloading Neuralese ${VERSION} (once)\n`);
  const [archive, sums] = await Promise.all([download(url), download(`${url}.sha256`)]);
  const want = sums.toString("utf8").trim().split(/\s+/)[0];
  const got = crypto.createHash("sha256").update(archive).digest("hex");
  if (!/^[0-9a-f]{64}$/.test(want) || got !== want) fail(`the download does not match its checksum (${url})`);

  fs.mkdirSync(path.dirname(dir), { recursive: true });
  const tmp = fs.mkdtempSync(path.join(path.dirname(dir), `.${VERSION}-`));
  try {
    const file = path.join(tmp, `${NAME}.tar.gz`);
    fs.writeFileSync(file, archive);
    const tar = spawnSync("tar", ["-xzf", file, "-C", tmp], { stdio: "inherit" });
    if (tar.error || tar.status !== 0) fail("could not unpack the download (is tar installed?)");
    try {
      fs.renameSync(path.join(tmp, NAME), dir);
    } catch (e) {
      if (!fs.existsSync(path.join(dir, "bin", "neuralese"))) throw e; // another run installed it first
    }
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

async function main() {
  const args = process.argv.slice(2);
  if (useJs(args)) return runJs(args);
  if (!NATIVE) {
    fail(
      `\`neuralese ${command(args)}\` needs the native compiler, which the npm package has for Linux on x86_64 ` +
        `only; this is ${process.platform} on ${process.arch}. Here the package runs js, web, build --web, ` +
        `run --js, check, c, new and lint. For native programs use WSL on Windows, or build from source: ` +
        `https://github.com/${REPO}#getting-started`,
    );
  }
  const dir = path.join(cacheRoot(), VERSION);
  const exe = path.join(dir, "bin", "neuralese");
  if (!fs.existsSync(exe)) await install(dir);
  exitLike(spawnSync(exe, args, { stdio: "inherit" }), exe);
}

main().catch((e) => fail(e.message));
