#!/usr/bin/env node

import { spawnSync } from "node:child_process";
import {
  closeSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  readdirSync,
  readSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

import { appPackageTarget, CLOUDFLARED_VERSION } from "./app-package-targets.mjs";
import { writeAppLicenseNotices } from "./package-licenses.mjs";

const { values } = parseArgs({
  options: {
    version: { type: "string" },
    revision: { type: "string" },
    "official-zip": { type: "string" },
    out: { type: "string" },
    "skip-web-build": { type: "boolean", default: false },
  },
});

if (!values.version || !values.revision || !values["official-zip"] || !values.out) {
  throw new Error(
    "Usage: node scripts/fy1-build-windows-app.mjs --version <ver> --revision <sha> --official-zip <zip> --out <dir>",
  );
}
if (!/^[0-9a-f]{40}$/.test(values.revision)) {
  throw new Error(`Invalid full revision SHA: ${values.revision}`);
}

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const officialZip = resolve(values["official-zip"]);
const outDir = resolve(values.out);
if (!existsSync(officialZip)) {
  throw new Error(`Official Windows App archive does not exist: ${officialZip}`);
}
mkdirSync(outDir, { recursive: true });

function run(command, args, cwd, env = process.env) {
  const result = spawnSync(command, args, {
    cwd,
    env,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  });
  if (result.error) throw result.error;
  if (result.status !== 0) {
    throw new Error(`${command} ${args.join(" ")} failed:\n${result.stderr || result.stdout}`);
  }
  return result.stdout.trim();
}

function assertWindowsPe64(filePath) {
  const fd = openSync(filePath, "r");
  try {
    const dos = Buffer.alloc(64);
    if (readSync(fd, dos, 0, 64, 0) < 64 || dos[0] !== 0x4d || dos[1] !== 0x5a) {
      throw new Error(`Invalid PE header (missing MZ): ${filePath}`);
    }
    const peOffset = dos.readUInt32LE(0x3c);
    const pe = Buffer.alloc(6);
    if (
      readSync(fd, pe, 0, 6, peOffset) < 6 ||
      !pe.subarray(0, 4).equals(Buffer.from("PE\0\0")) ||
      pe.readUInt16LE(4) !== 0x8664
    ) {
      throw new Error(`Invalid PE64 machine signature: ${filePath}`);
    }
  } finally {
    closeSync(fd);
  }
}

function locateAppRoot(extractDir) {
  if (existsSync(join(extractDir, "piik-app.exe"))) {
    return extractDir;
  }
  for (const entry of readdirSync(extractDir)) {
    const candidate = join(extractDir, entry);
    if (statSync(candidate).isDirectory() && existsSync(join(candidate, "piik-app.exe"))) {
      return candidate;
    }
  }
  throw new Error("Could not locate piik-app.exe inside official Windows App archive");
}

const webDistIndex = join(repoRoot, "internal", "server", "webassets", "dist", "index.html");
if (!values["skip-web-build"] || !existsSync(webDistIndex)) {
  const webEnv = {
    ...process.env,
    VITE_PIIK_VERSION: values.version,
    VITE_PIIK_REVISION: values.revision,
  };
  if (process.platform === "win32") {
    run(process.env.ComSpec || "cmd.exe", ["/d", "/s", "/c", "npm run build:web"], repoRoot, webEnv);
  } else {
    run("npm", ["run", "build:web"], repoRoot, webEnv);
  }
}

const stage = mkdtempSync(join(tmpdir(), "piik-fy1-winapp-"));
try {
  run("unzip", ["-q", officialZip, "-d", stage], repoRoot);
  const appRoot = locateAppRoot(stage);

  const captureExe = join(appRoot, "runtime", "native", "piik-capture.exe");
  const tunnelExe = join(appRoot, "runtime", "tunnel", "cloudflared.exe");
  if (!existsSync(captureExe) || !existsSync(tunnelExe)) {
    throw new Error("Official Windows App archive is missing runtime/native/piik-capture.exe or runtime/tunnel/cloudflared.exe");
  }
  assertWindowsPe64(captureExe);
  assertWindowsPe64(tunnelExe);

  const goCommand = process.env.PIIK_GO?.trim() || "go";
  const appExe = join(appRoot, "piik-app.exe");
  run(
    goCommand,
    [
      "build",
      "-trimpath",
      "-ldflags",
      `-s -w -X github.com/TNTcraftHIM/Piik/internal/app/buildinfo.Revision=${values.revision} -X github.com/TNTcraftHIM/Piik/internal/app/buildinfo.Release=${values.version}`,
      "-o",
      appExe,
      "./cmd/piik-app",
    ],
    repoRoot,
    {
      ...process.env,
      CGO_ENABLED: "0",
      GOOS: "windows",
      GOARCH: "amd64",
    },
  );
  assertWindowsPe64(appExe);

  writeFileSync(join(appRoot, "REVISION"), `${values.revision}\n`, "ascii");
  copyFileSync(join(repoRoot, "LICENSE"), join(appRoot, "LICENSE"));

  const target = appPackageTarget("windows-amd64");
  if (!target) {
    throw new Error("Missing windows-amd64 target definition in app-package-targets.mjs");
  }
  writeAppLicenseNotices(repoRoot, appRoot, goCommand, target, CLOUDFLARED_VERSION);

  const outZip = join(outDir, "piik-app-windows-amd64.zip");
  rmSync(outZip, { force: true });
  run("zip", ["-q", "-r", outZip, "."], stage);
  console.log(JSON.stringify({ version: values.version, revision: values.revision, artifact: outZip }, null, 2));
} finally {
  rmSync(stage, { recursive: true, force: true });
}
