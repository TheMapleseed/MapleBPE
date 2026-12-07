import assert from "node:assert/strict";
import { mkdtempSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, describe, it } from "node:test";

import * as maplebpe from "../ts/index.js";
import {
  CombiningMarkRunError,
  DecodeError,
  HiddenCharacterError,
  InvalidArgumentError,
  InvalidUtf8Error,
  IoError,
  MapleBpeError,
  ModelError,
  Tokenizer,
  UnknownTokenError,
  UntrustedModelError,
  VERSION,
} from "../ts/index.js";

const CORPUS = "the cat sat on the mat. the cat ate the rat. ".repeat(20);

const asText = (bytes: Uint8Array): string => new TextDecoder("utf-8", { fatal: true }).decode(bytes);

/** Run `body`, require it to throw, and hand back the thrown value. */
function thrown(body: () => unknown): unknown {
  try {
    body();
  } catch (error) {
    return error;
  }
  assert.fail("expected the call to throw");
}

describe("maplebpe", () => {
  let bpe: Tokenizer;
  let chars: Tokenizer;
  let scratch: string;

  before(() => {
    bpe = Tokenizer.train(CORPUS, 300, { specials: ["<e>"] });
    chars = Tokenizer.train(CORPUS, 300, { kind: "char" });
    scratch = mkdtempSync(join(tmpdir(), "maplebpe-test-"));
  });

  after(() => {
    rmSync(scratch, { recursive: true, force: true });
  });

  it("exports a version and the error hierarchy", () => {
    assert.match(VERSION, /^\d+\.\d+\.\d+/);
    assert.ok(maplebpe.Tokenizer);
    assert.ok(new HiddenCharacterError("HIDDEN_CHARACTER", "x") instanceof MapleBpeError);
    assert.ok(new CombiningMarkRunError("COMBINING_MARK_RUN", "x") instanceof HiddenCharacterError);
    assert.ok(new UntrustedModelError("UNTRUSTED_MODEL", "x") instanceof ModelError);
    assert.ok(new UnknownTokenError("UNKNOWN_TOKEN", "x") instanceof DecodeError);
    assert.ok(new InvalidUtf8Error("INVALID_UTF8", "x") instanceof DecodeError);
  });

  it("round-trips for both kinds", () => {
    for (const tokenizer of [bpe, chars]) {
      const ids = tokenizer.encode("the cat sat");
      assert.ok(ids instanceof Uint32Array);
      assert.equal(tokenizer.decodeString(ids), "the cat sat");
      assert.equal(asText(tokenizer.decode(ids)), "the cat sat");
      assert.ok(tokenizer.vocabSize > 0);
    }
    assert.equal(bpe.kind, "bpe");
    assert.equal(chars.kind, "char");
    assert.equal(bpe.toString(), `Tokenizer(kind="bpe", vocabSize=${bpe.vocabSize})`);
  });

  it("accepts plain arrays of ids as well as Uint32Array", () => {
    const ids = bpe.encode("the cat");
    assert.equal(bpe.decodeString(Array.from(ids)), "the cat");
  });

  it("cannot be constructed directly", () => {
    const forged = Tokenizer as unknown as new (token: unknown, model: unknown) => Tokenizer;
    assert.throws(() => new forged(Symbol("forged"), {}), TypeError);
  });

  it("treats special tokens in user text as plain text by default", () => {
    const ids = bpe.encode("a <e> b");
    assert.equal(bpe.decodeString(ids), "a <e> b");
    assert.ok(ids.length > 3);
  });

  it("rejects hidden characters and says where", () => {
    const error = thrown(() => bpe.encode("a\u200bb"));
    assert.ok(error instanceof HiddenCharacterError);
    assert.equal(error.code, "HIDDEN_CHARACTER");
    assert.equal(error.codepoint, 0x200b);
    assert.equal(error.byteOffset, 1);
    assert.equal(error.index, null);
    assert.match(error.message, /U\+200B/);
    assert.ok(!error.message.includes("|"), "the transport prefix must not leak");
  });

  it("reports long runs of combining marks as a hidden-character error", () => {
    const error = thrown(() => bpe.encode("e" + "\u0301".repeat(40)));
    assert.ok(error instanceof CombiningMarkRunError);
    assert.ok(error instanceof HiddenCharacterError);
    assert.equal(error.code, "COMBINING_MARK_RUN");
  });

  it("keeps batch order and names the failing item", () => {
    const texts = ["the cat", "the mat", "the rat"];
    assert.deepEqual(bpe.encodeBatch(texts), texts.map((text) => bpe.encode(text)));
    assert.deepEqual(bpe.encodeBatch(texts, { threads: 1 }), bpe.encodeBatch(texts, { threads: 4 }));
    assert.deepEqual(bpe.encodeBatch([]), []);

    const error = thrown(() => bpe.encodeBatch(["fine", "bad\u202e", "worse\u200b"], { threads: 2 }));
    assert.ok(error instanceof HiddenCharacterError);
    assert.equal(error.index, 1);
    assert.ok(error.message.startsWith("item 1:"));
  });

  it("bounds thread counts", () => {
    assert.deepEqual(bpe.encodeBatch(["x"], { threads: 1024 }), [bpe.encode("x")]);
    assert.throws(() => bpe.encodeBatch(["x"], { threads: 1025 }), InvalidArgumentError);
    assert.throws(() => bpe.encodeBatch(["x"], { threads: -1 }), InvalidArgumentError);
    assert.throws(() => bpe.encodeBatch(["x"], { threads: 1.5 }), InvalidArgumentError);
    assert.throws(() => bpe.encodeBatch(["x"], { threads: 2 ** 32 }), InvalidArgumentError);
    assert.throws(() => bpe.encodeBatch(["x"], { threads: NaN }), InvalidArgumentError);
  });

  it("types decode failures", () => {
    assert.throws(() => bpe.decode([2 ** 32 - 1]), UnknownTokenError);
    const error = thrown(() => bpe.decodeString([0xc3]));
    assert.ok(error instanceof InvalidUtf8Error);
    assert.ok(error instanceof DecodeError);
    assert.deepEqual(Array.from(bpe.decode([0xc3])), [0xc3]);
  });

  it("checks decoded text for hidden characters", () => {
    // Byte tokens spelling "ok" + U+E0068 (tag letter h).
    const smuggled = Uint32Array.from([0x6f, 0x6b, 0xf3, 0xa0, 0x81, 0xa8]);
    const error = thrown(() => bpe.decodeChecked(smuggled));
    assert.ok(error instanceof HiddenCharacterError);
    assert.equal(error.codepoint, 0xe0068);
    assert.equal(bpe.decodeChecked(smuggled, { hidden: "strip" }), "ok");
    const loneCr = thrown(() => bpe.decodeChecked(Uint32Array.from([0x61, 0x0d, 0x62])));
    assert.ok(loneCr instanceof HiddenCharacterError);
    assert.equal(loneCr.codepoint, 0x000d);
    assert.ok(bpe.encode("a\r\nb"));
    assert.throws(() => bpe.decodeChecked([97], { hidden: "nope" as "reject" }), InvalidArgumentError);
  });

  it("never lets an id wrap around or change type", () => {
    // 2**32 would truncate to 0 (a valid id) if it reached the addon.
    assert.throws(() => bpe.decode([2 ** 32]), InvalidArgumentError);
    assert.throws(() => bpe.decode([-1]), InvalidArgumentError);
    assert.throws(() => bpe.decode([1.5]), InvalidArgumentError);
    assert.throws(() => bpe.decode([NaN]), InvalidArgumentError);
    assert.throws(() => bpe.decode([Infinity]), InvalidArgumentError);
    assert.throws(() => bpe.decode(["a"] as unknown as number[]), TypeError);
    assert.throws(() => bpe.decode("abc" as unknown as number[]), TypeError);
    assert.throws(() => bpe.decode(new Uint8Array([97]) as unknown as number[]), TypeError);
    assert.throws(() => bpe.decode(null as unknown as number[]), TypeError);
  });

  it("refuses bare strings where a list is required", () => {
    assert.throws(() => bpe.encodeBatch("abc" as unknown as string[]), TypeError);
    assert.throws(() => Tokenizer.train(CORPUS, 300, { specials: "<e>" as unknown as string[] }), TypeError);
    assert.throws(() => bpe.encode(5 as unknown as string), TypeError);
  });

  it("refuses text that is not well-formed Unicode instead of silently changing it", () => {
    const error = thrown(() => bpe.encode("a\ud800b"));
    assert.ok(error instanceof InvalidArgumentError);
    assert.match(error.message, /lone surrogate/);
    assert.throws(() => bpe.encodeBatch(["fine", "x\udfff"]), InvalidArgumentError);
    assert.throws(() => Tokenizer.train("a\ud800", 300), InvalidArgumentError);
  });

  it("rejects unknown options so typos do not pass silently", () => {
    assert.throws(() => bpe.encodeBatch(["x"], { thread: 2 } as never), TypeError);
    assert.throws(() => Tokenizer.train(CORPUS, 300, { special: [] } as never), TypeError);
    assert.throws(() => bpe.save(join(scratch, "x.kdl"), { overwrites: true } as never), TypeError);
    assert.throws(() => bpe.encodeBatch(["x"], [] as never), TypeError);
  });

  it("reads token bytes", () => {
    assert.deepEqual(Array.from(bpe.tokenBytes(97) ?? []), [97]);
    assert.equal(bpe.tokenBytes(2 ** 32 - 1), null);
    assert.throws(() => bpe.tokenBytes(-1), InvalidArgumentError);
  });

  it("validates training arguments", () => {
    assert.throws(() => Tokenizer.train(CORPUS, 10), InvalidArgumentError);
    assert.throws(() => Tokenizer.train(CORPUS, 300, { specials: ["<e>", "<e>"] }), InvalidArgumentError);
    assert.throws(() => Tokenizer.train(CORPUS, 300, { kind: "word" as never }), InvalidArgumentError);
    assert.throws(() => Tokenizer.train(CORPUS, 300.5), InvalidArgumentError);
    assert.throws(() => Tokenizer.train("a\u200bb", 300), HiddenCharacterError);
  });

  it("round-trips KDL text", () => {
    for (const tokenizer of [bpe, chars]) {
      const restored = Tokenizer.fromKdl(tokenizer.toKdl());
      assert.equal(restored.kind, tokenizer.kind);
      assert.deepEqual(restored.encode("the cat"), tokenizer.encode("the cat"));
    }
    assert.throws(() => Tokenizer.fromKdl("not a model"), ModelError);
    assert.throws(() => Tokenizer.fromKdl(""), ModelError);
  });

  it("saves atomically, never overwrites by accident, and keeps files private", () => {
    const path = join(scratch, "model.kdl");
    bpe.save(path);
    const error = thrown(() => bpe.save(path));
    assert.ok(error instanceof IoError);
    assert.match(error.message, /already exists/);
    bpe.save(path, { overwrite: true });
    assert.deepEqual(Tokenizer.load(path).encode("the cat"), bpe.encode("the cat"));
    if (process.platform !== "win32") {
      assert.equal(statSync(path).mode & 0o777, 0o600);
    }
    assert.throws(() => Tokenizer.load(join(scratch, "missing.kdl")), IoError);
  });

  it("validates paths", () => {
    assert.throws(() => Tokenizer.load(""), InvalidArgumentError);
    assert.throws(() => Tokenizer.load("a\0b"), InvalidArgumentError);
    assert.throws(() => Tokenizer.load(42 as unknown as string), TypeError);
    assert.throws(() => bpe.save("", { overwrite: true }), InvalidArgumentError);
  });

  it("refuses a model that weakens security unless it is explicitly trusted", () => {
    const text = Tokenizer.train(CORPUS, 300).toKdl();
    assert.ok(text.includes('hidden="reject"'));
    const weakened = text.replace('hidden="reject"', 'hidden="strip"');
    assert.notEqual(weakened, text);

    const error = thrown(() => Tokenizer.fromKdl(weakened));
    assert.ok(error instanceof UntrustedModelError);
    assert.ok(error instanceof ModelError);
    assert.equal(error.code, "UNTRUSTED_MODEL");

    const trusted = Tokenizer.fromKdl(weakened, { trustModelSecurity: true });
    assert.deepEqual(trusted.encode("the\u200b cat"), trusted.encode("the cat"));

    const path = join(scratch, "weak.kdl");
    writeFileSync(path, weakened, "utf8");
    assert.throws(() => Tokenizer.load(path), UntrustedModelError);
    assert.equal(Tokenizer.load(path, { trustModelSecurity: true }).kind, "bpe");
    assert.throws(
      () => Tokenizer.fromKdl(weakened, { trustModelSecurity: "yes" as unknown as boolean }),
      TypeError,
    );
  });

  it("ignores options inherited through a polluted Object.prototype", () => {
    const weakened = Tokenizer.train(CORPUS, 300).toKdl().replace('hidden="reject"', 'hidden="strip"');
    const path = join(scratch, "pollution.kdl");
    writeFileSync(path, weakened, "utf8");
    const existing = join(scratch, "pollution-existing.kdl");
    bpe.save(existing);
    const polluted = Object.prototype as Record<string, unknown>;
    polluted["trustModelSecurity"] = true;
    polluted["overwrite"] = true;
    try {
      // The protections stay on: nothing the caller wrote asked to turn them off.
      assert.throws(() => Tokenizer.fromKdl(weakened), UntrustedModelError);
      assert.throws(() => Tokenizer.load(path), UntrustedModelError);
      assert.throws(() => Tokenizer.load(path, {}), UntrustedModelError);
      assert.ok(thrown(() => bpe.save(existing)) instanceof IoError);
      assert.ok(thrown(() => bpe.save(existing, {})) instanceof IoError);
      // An option the caller does pass still works.
      assert.equal(Tokenizer.load(path, { trustModelSecurity: true }).kind, "bpe");
      bpe.save(existing, { overwrite: true });
    } finally {
      delete polluted["trustModelSecurity"];
      delete polluted["overwrite"];
    }
  });

  it("round-trips unicode", () => {
    const text = "naïve café 你好 🙂 \u00a0 end";
    assert.equal(bpe.decodeString(bpe.encode(text)), text);
  });

  it("gives the same answer for any thread count on large input", () => {
    const lines = CORPUS.repeat(200)
      .split(". ")
      .filter((line) => line.length > 0);
    assert.deepEqual(bpe.encodeBatch(lines, { threads: 1 }), bpe.encodeBatch(lines, { threads: 8 }));
    const big = CORPUS.repeat(200);
    assert.equal(bpe.decodeString(bpe.encode(big)), big);
  });

  it("is immutable", () => {
    assert.ok(Object.isFrozen(bpe));
  });
});
