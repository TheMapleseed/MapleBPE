import { InvalidArgumentError, translateNativeError } from "./errors.js";
import { type NativeModel, native } from "./native.js";

/** The two tokenizer families. */
export type Kind = "bpe" | "char";

/** Options for {@link Tokenizer.train}. */
export interface TrainOptions {
  /** Special tokens to reserve ids for. Defaults to none. */
  readonly specials?: readonly string[];
  /** Tokenizer family. Defaults to `"bpe"`. */
  readonly kind?: Kind;
}

/** Options for {@link Tokenizer.load} and {@link Tokenizer.fromKdl}. */
export interface LoadOptions {
  /**
   * Accept a model that relaxes the default security settings. Leave this off
   * unless you wrote or fully trust the model.
   */
  readonly trustModelSecurity?: boolean;
}

/** Options for {@link Tokenizer.encodeBatch}. */
export interface BatchOptions {
  /** Worker threads, `0` for every core. Output does not depend on it. */
  readonly threads?: number;
}

/** Options for {@link Tokenizer.save}. */
export interface SaveOptions {
  /** Replace an existing file. Defaults to refusing. */
  readonly overwrite?: boolean;
}

/** Options for {@link Tokenizer.decodeChecked}. */
export interface DecodeCheckedOptions {
  /**
   * What to do with hidden characters and lone carriage returns in the
   * decoded text: `"reject"` (default), `"strip"`, or `"allow"`.
   */
  readonly hidden?: "reject" | "strip" | "allow";
}

/** Token ids, as accepted by `decode`. */
export type Ids = Uint32Array | readonly number[];

const MAX_U32 = 0xffff_ffff;
const CONSTRUCT: unique symbol = Symbol("maplebpe.Tokenizer.construct");

function describe(value: unknown): string {
  if (value === null) {
    return "null";
  }
  return Array.isArray(value) ? "array" : typeof value;
}

function expectString(name: string, value: unknown): string {
  if (typeof value !== "string") {
    throw new TypeError(`${name} must be a string, not ${describe(value)}`);
  }
  // The addon converts strings to UTF-8, which would silently replace a lone
  // surrogate with U+FFFD. Refuse it instead of encoding something the caller
  // did not write.
  if (!value.isWellFormed()) {
    throw new InvalidArgumentError(
      "INVALID_ARGUMENT",
      `${name} contains a lone surrogate, so it is not valid Unicode text`,
    );
  }
  return value;
}

function expectStrings(name: string, value: unknown): string[] {
  if (!Array.isArray(value)) {
    throw new TypeError(`${name} must be an array of strings, not ${describe(value)}`);
  }
  const items: unknown[] = value;
  return items.map((item, position) => expectString(`${name}[${position}]`, item));
}

function expectU32(name: string, value: unknown): number {
  if (typeof value !== "number") {
    throw new TypeError(`${name} must be a number, not ${describe(value)}`);
  }
  if (!Number.isInteger(value) || value < 0 || value > MAX_U32) {
    throw new InvalidArgumentError(
      "INVALID_ARGUMENT",
      `${name} must be an integer from 0 to ${MAX_U32}, got ${String(value)}`,
    );
  }
  return value;
}

function expectBoolean(name: string, value: unknown): boolean {
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean, not ${describe(value)}`);
  }
  return value;
}

function expectKind(value: unknown): Kind {
  if (value !== "bpe" && value !== "char") {
    throw new InvalidArgumentError(
      "INVALID_ARGUMENT",
      `kind must be "bpe" or "char", got ${JSON.stringify(value) ?? "undefined"}`,
    );
  }
  return value;
}

function expectPath(name: string, value: unknown): string {
  const path = expectString(name, value);
  if (path.length === 0 || path.includes("\0")) {
    throw new InvalidArgumentError(
      "INVALID_ARGUMENT",
      `${name} must be a non-empty path without NUL characters`,
    );
  }
  return path;
}

function expectIds(value: unknown): Uint32Array {
  if (value instanceof Uint32Array) {
    return value;
  }
  if (!Array.isArray(value)) {
    throw new TypeError(`ids must be a Uint32Array or an array of numbers, not ${describe(value)}`);
  }
  const items: unknown[] = value;
  const ids = new Uint32Array(items.length);
  items.forEach((item, position) => {
    ids[position] = expectU32(`ids[${position}]`, item);
  });
  return ids;
}

/**
 * The caller's own options, copied onto an object with no prototype.
 *
 * Options such as `trustModelSecurity` and `overwrite` switch protections off,
 * so they must come from the object the caller passed, never from anything
 * inherited. If another package pollutes `Object.prototype`, a plain
 * `options["trustModelSecurity"]` would read the polluted value and turn the
 * protection off for every later call. Only own enumerable properties are
 * copied, and the copy inherits nothing.
 */
function expectOptions(name: string, value: unknown): Record<string, unknown> {
  const own: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  if (value === undefined) {
    return own;
  }
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new TypeError(`${name} must be an object, not ${describe(value)}`);
  }
  const given = value as Record<string, unknown>;
  for (const key of Object.keys(given)) {
    own[key] = given[key];
  }
  return own;
}

function rejectUnknownOptions(name: string, options: Record<string, unknown>, known: readonly string[]): void {
  for (const key of Object.keys(options)) {
    if (!known.includes(key)) {
      throw new TypeError(`${name} has no option "${key}"`);
    }
  }
}

/** Run a native call and report any failure as a typed error. */
function guard<T>(call: () => T): T {
  try {
    return call();
  } catch (error) {
    throw translateNativeError(error);
  }
}

/**
 * A trained or loaded tokenizer.
 *
 * Instances are immutable. Create one with {@link Tokenizer.train},
 * {@link Tokenizer.load}, or {@link Tokenizer.fromKdl}.
 *
 * Calls run on the calling thread and block it until they finish. For very
 * large inputs, use `encodeBatch` (which uses every core) or run the tokenizer
 * in a worker thread.
 */
export class Tokenizer {
  readonly #model: NativeModel;

  private constructor(token: typeof CONSTRUCT, model: NativeModel) {
    if (token !== CONSTRUCT) {
      throw new TypeError("Tokenizer cannot be constructed directly; use Tokenizer.train, load, or fromKdl");
    }
    this.#model = model;
    Object.freeze(this);
  }

  static #wrap(model: NativeModel): Tokenizer {
    return new Tokenizer(CONSTRUCT, model);
  }

  /**
   * Train a tokenizer from `text`.
   *
   * Hidden characters in `text` are rejected.
   */
  static train(text: string, vocabSize: number, options?: TrainOptions): Tokenizer {
    const opts = expectOptions("options", options);
    rejectUnknownOptions("options", opts, ["specials", "kind"]);
    const specials = opts["specials"] === undefined ? [] : expectStrings("specials", opts["specials"]);
    const kind = opts["kind"] === undefined ? "bpe" : expectKind(opts["kind"]);
    const checkedText = expectString("text", text);
    const size = expectU32("vocabSize", vocabSize);
    return Tokenizer.#wrap(guard(() => native.Model.train(kind, checkedText, size, specials)));
  }

  /** Read a `.kdl` model file. */
  static load(path: string, options?: LoadOptions): Tokenizer {
    const opts = expectOptions("options", options);
    rejectUnknownOptions("options", opts, ["trustModelSecurity"]);
    const trust = opts["trustModelSecurity"] === undefined ? false : expectBoolean("trustModelSecurity", opts["trustModelSecurity"]);
    const checkedPath = expectPath("path", path);
    return Tokenizer.#wrap(guard(() => native.Model.load(checkedPath, trust)));
  }

  /** Read a model from KDL text. */
  static fromKdl(text: string, options?: LoadOptions): Tokenizer {
    const opts = expectOptions("options", options);
    rejectUnknownOptions("options", opts, ["trustModelSecurity"]);
    const trust = opts["trustModelSecurity"] === undefined ? false : expectBoolean("trustModelSecurity", opts["trustModelSecurity"]);
    const checkedText = expectString("text", text);
    return Tokenizer.#wrap(guard(() => native.Model.fromKdl(checkedText, trust)));
  }

  /** `"bpe"` or `"char"`. */
  get kind(): Kind {
    return expectKind(this.#model.kind);
  }

  /** Number of defined tokens. */
  get vocabSize(): number {
    return this.#model.vocabSize;
  }

  /** Encode one text. Throws {@link HiddenCharacterError} for hidden characters. */
  encode(text: string): Uint32Array {
    const checked = expectString("text", text);
    return guard(() => this.#model.encode(checked));
  }

  /**
   * Encode many texts across worker threads. Results are in input order. If
   * any text fails, the error's `index` says which.
   */
  encodeBatch(texts: readonly string[], options?: BatchOptions): Uint32Array[] {
    const opts = expectOptions("options", options);
    rejectUnknownOptions("options", opts, ["threads"]);
    const threads = opts["threads"] === undefined ? 0 : expectU32("threads", opts["threads"]);
    const checked = expectStrings("texts", texts);
    return guard(() => this.#model.encodeBatch(checked, threads));
  }

  /** Concatenate the bytes of `ids`. */
  decode(ids: Ids): Uint8Array {
    const checked = expectIds(ids);
    return guard(() => this.#model.decode(checked));
  }

  /** Concatenate the bytes of `ids`, which must be valid UTF-8. */
  decodeString(ids: Ids): string {
    const checked = expectIds(ids);
    return guard(() => this.#model.decodeStr(checked));
  }

  /**
   * Decode to text and apply the hidden-character policy.
   *
   * Encoding already refuses hidden characters in input. Decoded text can
   * still hold them when `ids` come from elsewhere (for example a language
   * model's output), because the byte tokens can spell any sequence.
   */
  decodeChecked(ids: Ids, options?: DecodeCheckedOptions): string {
    const opts = expectOptions("options", options);
    rejectUnknownOptions("options", opts, ["hidden"]);
    const hidden =
      opts["hidden"] === undefined
        ? "reject"
        : expectString("hidden", opts["hidden"]);
    if (hidden !== "reject" && hidden !== "strip" && hidden !== "allow") {
      throw new InvalidArgumentError(
        "INVALID_ARGUMENT",
        `hidden must be "reject", "strip", or "allow", not ${JSON.stringify(hidden)}`,
      );
    }
    const checked = expectIds(ids);
    return guard(() => this.#model.decodeChecked(checked, hidden));
  }

  /** The bytes of one token, or `null` if the id is not defined. */
  tokenBytes(tokenId: number): Uint8Array | null {
    const id = expectU32("tokenId", tokenId);
    return guard(() => this.#model.tokenBytes(id));
  }

  /** The model as KDL text. */
  toKdl(): string {
    return guard(() => this.#model.toKdl());
  }

  /**
   * Write the model to `path` as KDL. An existing file is never replaced
   * unless `overwrite` is true. The write is atomic.
   */
  save(path: string, options?: SaveOptions): void {
    const opts = expectOptions("options", options);
    rejectUnknownOptions("options", opts, ["overwrite"]);
    const overwrite = opts["overwrite"] === undefined ? false : expectBoolean("overwrite", opts["overwrite"]);
    const checkedPath = expectPath("path", path);
    guard(() => {
      this.#model.save(checkedPath, overwrite);
    });
  }

  toString(): string {
    return `Tokenizer(kind=${JSON.stringify(this.kind)}, vocabSize=${this.vocabSize})`;
  }
}
