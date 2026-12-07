// Runs before `npm pack` / `npm publish`: compiles the TypeScript and copies
// the licence files into the package. (npm does not follow symlinks, so the
// copies are made here and ignored by git.)

import { spawnSync } from "node:child_process";
import { copyFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const repository = join(root, "..", "..");

for (const file of ["LICENSE", "NOTICE"]) {
  copyFileSync(join(repository, file), join(root, file));
}

const npm = process.platform === "win32" ? "npm.cmd" : "npm";
const result = spawnSync(npm, ["run", "build:ts"], { cwd: root, stdio: "inherit" });
process.exit(result.status ?? 1);
