/**
 * Loads the compiled addon and describes its (private) interface.
 *
 * Nothing here is exported from the package. The public API validates every
 * argument first, because the addon trusts what it is given.
 */

import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";

/** The addon's tokenizer handle. */
export interface NativeModel {
  readonly kind: string;
  readonly vocabSize: number;
  tokenBytes(tokenId: number): Uint8Array | null;
  toKdl(): string;
  save(path: string, overwrite: boolean): void;
  encode(text: string): Uint32Array;
  encodeBatch(texts: string[], threads: number): Uint32Array[];
  decode(ids: Uint32Array): Uint8Array;
  decodeStr(ids: Uint32Array): string;
  decodeChecked(ids: Uint32Array, hidden: string): string;
}

/** What `require()` of the addon returns. */
export interface NativeBinding {
  readonly Model: {
    train(kind: string, text: string, vocabSize: number, specials: string[]): NativeModel;
    load(path: string, trustModelSecurity: boolean): NativeModel;
    fromKdl(text: string, trustModelSecurity: boolean): NativeModel;
  };
  nativeVersion(): string;
}

interface PackageManifest {
  readonly name: string;
  readonly version: string;
}

function findPackageRoot(): string {
  let directory = __dirname;
  for (let depth = 0; depth < 4; depth += 1) {
    const candidate = join(directory, "package.json");
    if (existsSync(candidate)) {
      return directory;
    }
    directory = dirname(directory);
  }
  throw new Error("maplebpe: cannot locate the package root");
}

function readManifest(root: string): PackageManifest {
  const parsed: unknown = JSON.parse(readFileSync(join(root, "package.json"), "utf8"));
  if (
    typeof parsed !== "object" ||
    parsed === null ||
    typeof (parsed as Record<string, unknown>)["name"] !== "string" ||
    typeof (parsed as Record<string, unknown>)["version"] !== "string"
  ) {
    throw new Error("maplebpe: package.json is malformed");
  }
  return parsed as PackageManifest;
}

function isBinding(value: unknown): value is NativeBinding {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const candidate = value as Record<string, unknown>;
  // The addon exports a class, which is a function carrying static methods.
  const model: unknown = candidate["Model"];
  if (typeof model !== "function") {
    return false;
  }
  const statics = model as unknown as Record<string, unknown>;
  return (
    typeof candidate["nativeVersion"] === "function" &&
    typeof statics["train"] === "function" &&
    typeof statics["load"] === "function" &&
    typeof statics["fromKdl"] === "function"
  );
}

/** Version of this package, read from `package.json`. */
export const VERSION: string = readManifest(findPackageRoot()).version;

function loadBinding(): NativeBinding {
  const root = findPackageRoot();
  const file = `maplebpe.${process.platform}-${process.arch}.node`;
  const path = join(root, file);
  if (!existsSync(path)) {
    throw new Error(
      `maplebpe: no native build for ${process.platform}-${process.arch} (expected ${file}). ` +
        "Build it with `npm run build:native`.",
    );
  }
  // The addon is a native module, which only `require` can load.
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  const loaded: unknown = require(path);
  if (!isBinding(loaded)) {
    throw new Error(`maplebpe: ${file} does not look like a maplebpe addon`);
  }
  if (loaded.nativeVersion() !== VERSION) {
    throw new Error(
      `maplebpe: ${file} is version ${loaded.nativeVersion()} but the package is ${VERSION}; rebuild it`,
    );
  }
  return loaded;
}

/** The loaded addon. */
export const native: NativeBinding = loadBinding();
