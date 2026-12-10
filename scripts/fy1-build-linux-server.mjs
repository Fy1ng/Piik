#!/usr/bin/env node

import { spawnSync } from "node:child_process";
import {
  chmodSync,
  closeSync,
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  readSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

import { writeServerLicenseNotices } from "./package-licenses.mjs";

const TARGETS = [
  { goos: "linux", goarch: "amd64", cgo: false, elfMachine: 0x3e },
  { goos: "linux", goarch: "arm64", cgo: false, elfMachine: 0xb7 },
];

const { values } = parseArgs({
  options: {
    version: { type: "string" },
    revision: { type: "string" },
    out: { type: "string" },
  },
});

if (!values.version || !values.revision || !values.out) {
  throw new Error("Usage: node scripts/fy1-build-linux-server.mjs --version <ver> --revision <sha> --out <dir>");
}
if (!/^[0-9a-f]{40}$/.test(values.revision)) {
  throw new Error(`Invalid full revision SHA: ${values.revision}`);
}

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const outDir = resolve(values.out);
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

function assertLinuxElf(filePath, expectedMachine) {
  const fd = openSync(filePath, "r");
  try {
    const header = Buffer.alloc(20);
    const bytes = readSync(fd, header, 0, 20, 0);
    if (
      bytes < 20 ||
      !header.subarray(0, 4).equals(Buffer.from([0x7f, 0x45, 0x4c, 0x46])) ||
      header[4] !== 2 ||
      header[5] !== 1 ||
      header.readUInt16LE(18) !== expectedMachine
    ) {
      throw new Error(`Built binary does not match Linux ELF machine 0x${expectedMachine.toString(16)}: ${filePath}`);
    }
  } finally {
    closeSync(fd);
  }
}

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

const goCommand = process.env.PIIK_GO?.trim() || "go";
const built = [];

for (const target of TARGETS) {
  const stage = mkdtempSync(join(tmpdir(), `piik-fy1-server-${target.goarch}-`));
  try {
    const binaryPath = join(stage, "piik-server");
    run(
      goCommand,
      [
        "build",
        "-trimpath",
        "-ldflags",
        `-s -w -X main.BuildVersion=${values.version} -X main.BuildRevision=${values.revision}`,
        "-o",
        binaryPath,
        "./cmd/piik-server",
      ],
      repoRoot,
      {
        ...process.env,
        CGO_ENABLED: "0",
        GOOS: target.goos,
        GOARCH: target.goarch,
      },
    );
    chmodSync(binaryPath, 0o755);
    assertLinuxElf(binaryPath, target.elfMachine);

    writeFileSync(join(stage, "REVISION"), `${values.revision}\n`, "ascii");
    copyFileSync(join(repoRoot, "LICENSE"), join(stage, "LICENSE"));

    const noticePath = join(stage, "THIRD-PARTY-NOTICES.txt");
    writeServerLicenseNotices(repoRoot, noticePath, goCommand, target);

    const archiveName = `piik-${values.version}-linux-${target.goarch}-server.tar.gz`;
    const archivePath = join(outDir, archiveName);
    run(
      "tar",
      ["-czf", archivePath, "-C", stage, "piik-server", "REVISION", "LICENSE", "THIRD-PARTY-NOTICES.txt"],
      repoRoot,
    );
    built.push(archivePath);
  } finally {
    rmSync(stage, { recursive: true, force: true });
  }
}

console.log(JSON.stringify({ version: values.version, revision: values.revision, artifacts: built }, null, 2));
