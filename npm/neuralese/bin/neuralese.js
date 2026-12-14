#!/usr/bin/env node
// The `neuralese` command through npm and npx. The first run downloads the release of this package's version for
// Linux on x86_64 from GitHub, checks it against its published SHA-256 and unpacks it into a cache folder; every run
// then hands its arguments to that installation's `neuralese` command and exits with its exit code.
//
// The cache is $NEURALESE_CACHE, else $XDG_CACHE_HOME/neuralese, else ~/.cache/neuralese, one folder per version.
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

function fail(msg) {
  process.stderr.write(`neuralese: ${msg}\n`);
  process.exit(1);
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
  if (process.platform !== "linux" || process.arch !== "x64") {
    fail(
      `the npm package runs on Linux on x86_64; this is ${process.platform} on ${process.arch}. ` +
        `On Windows use WSL; elsewhere build from source: https://github.com/${REPO}#getting-started`,
    );
  }
  const dir = path.join(cacheRoot(), VERSION);
  const exe = path.join(dir, "bin", "neuralese");
  if (!fs.existsSync(exe)) await install(dir);
  const run = spawnSync(exe, process.argv.slice(2), { stdio: "inherit" });
  if (run.error) fail(`could not run ${exe}: ${run.error.message}`);
  if (run.signal) process.kill(process.pid, run.signal);
  process.exit(run.status === null ? 1 : run.status);
}

main().catch((e) => fail(e.message));
