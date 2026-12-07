// Builds the native addon with cargo and installs it as
// `maplebpe.<platform>-<arch>.node` in the package root.
//
// This replaces a third-party build tool on purpose: the only inputs are
// cargo's own JSON output and a file copy.

import { spawnSync } from "node:child_process";
import { copyFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const debug = process.argv.includes("--debug");

const args = ["build", "--message-format=json-render-diagnostics"];
if (!debug) {
  args.push("--release");
}
if (existsSync(join(root, "Cargo.lock"))) {
  args.push("--locked");
}

const result = spawnSync("cargo", args, {
  cwd: root,
  stdio: ["inherit", "pipe", "inherit"],
  encoding: "utf8",
  maxBuffer: 64 * 1024 * 1024,
});
if (result.error) {
  console.error(`could not run cargo: ${result.error.message}`);
  process.exit(1);
}
if (result.status !== 0) {
  process.exit(result.status ?? 1);
}

let library;
for (const line of result.stdout.split("\n")) {
  if (!line.startsWith("{")) {
    continue;
  }
  let message;
  try {
    message = JSON.parse(line);
  } catch {
    continue;
  }
  if (message.reason === "compiler-artifact" && message.target?.name === "maplebpe_node") {
    library = message.filenames.find((file) => /\.(dylib|so|dll)$/.test(file));
  }
}
if (library === undefined) {
  console.error("cargo did not report a maplebpe_node library");
  process.exit(1);
}

const destination = join(root, `maplebpe.${process.platform}-${process.arch}.node`);
copyFileSync(library, destination);
console.log(`installed ${destination}`);
