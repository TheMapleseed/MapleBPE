/**
 * Every failure this package reports is a {@link MapleBpeError} with a stable
 * {@link MapleBpeError.code}. Catch the specific subclass you care about, or
 * the base class to catch them all.
 */

/** Stable, machine-readable names of every failure. */
export type ErrorCode =
  | "HIDDEN_CHARACTER"
  | "COMBINING_MARK_RUN"
  | "UNKNOWN_TOKEN"
  | "INVALID_UTF8"
  | "INVALID_MODEL"
  | "UNTRUSTED_MODEL"
  | "INVALID_ARGUMENT"
  | "LIMIT_EXCEEDED"
  | "IO"
  | "UNSUPPORTED"
  | "INTERNAL";

/** Optional detail that some failures carry. */
export interface ErrorDetail {
  /** Unicode scalar value of the offending character. */
  readonly codepoint?: number | undefined;
  /** Byte offset of the problem in the input. */
  readonly byteOffset?: number | undefined;
  /** Position of the failing text in a batch. */
  readonly index?: number | undefined;
  /** The underlying error, if this one wraps another. */
  readonly cause?: unknown;
}

/** Base class of every error raised by this package. */
export class MapleBpeError extends Error {
  /** Stable, machine-readable name of this failure. */
  readonly code: ErrorCode;
  /** Unicode scalar value of the offending character, for hidden characters. */
  readonly codepoint: number | null;
  /** Byte offset of the problem in the input, when there is one. */
  readonly byteOffset: number | null;
  /** Position of the failing text in a batch, when the call was a batch. */
  readonly index: number | null;

  constructor(code: ErrorCode, message: string, detail: ErrorDetail = {}) {
    super(message, detail.cause === undefined ? undefined : { cause: detail.cause });
    this.name = new.target.name;
    this.code = code;
    this.codepoint = detail.codepoint ?? null;
    this.byteOffset = detail.byteOffset ?? null;
    this.index = detail.index ?? null;
  }
}

/** Text held an invisible or formatting character the policy rejects. */
export class HiddenCharacterError extends MapleBpeError {}

/** Text stacked too many combining marks in a row. */
export class CombiningMarkRunError extends HiddenCharacterError {}

/** Ids could not be turned back into text or bytes. */
export class DecodeError extends MapleBpeError {}

/** An id is not defined by the model. */
export class UnknownTokenError extends DecodeError {}

/** The decoded bytes are not valid UTF-8. Use `decode` to get the raw bytes. */
export class InvalidUtf8Error extends DecodeError {}

/** A model file or text is malformed or inconsistent. */
export class ModelError extends MapleBpeError {}

/**
 * A model relaxes the default security settings (it allows or strips hidden
 * characters, or parses special tokens) and was not explicitly trusted.
 */
export class UntrustedModelError extends ModelError {}

/** An argument was out of range or unusable. */
export class InvalidArgumentError extends MapleBpeError {}

/** An input, or the work it implies, exceeded a hard limit. */
export class LimitExceededError extends MapleBpeError {}

/** A filesystem operation failed. */
export class IoError extends MapleBpeError {}

/** A valid request this library does not support. */
export class UnsupportedError extends MapleBpeError {}

/** A bug in this library, not a bad input. Please report it. */
export class InternalError extends MapleBpeError {}

type ErrorClass = new (code: ErrorCode, message: string, detail?: ErrorDetail) => MapleBpeError;

const BY_CODE: Readonly<Record<ErrorCode, ErrorClass>> = {
  HIDDEN_CHARACTER: HiddenCharacterError,
  COMBINING_MARK_RUN: CombiningMarkRunError,
  UNKNOWN_TOKEN: UnknownTokenError,
  INVALID_UTF8: InvalidUtf8Error,
  INVALID_MODEL: ModelError,
  UNTRUSTED_MODEL: UntrustedModelError,
  INVALID_ARGUMENT: InvalidArgumentError,
  LIMIT_EXCEEDED: LimitExceededError,
  IO: IoError,
  UNSUPPORTED: UnsupportedError,
  INTERNAL: InternalError,
};

function isErrorCode(value: unknown): value is ErrorCode {
  return typeof value === "string" && Object.hasOwn(BY_CODE, value);
}

/** Build the right error class for a code. */
export function buildError(code: ErrorCode, message: string, detail: ErrorDetail = {}): MapleBpeError {
  return new BY_CODE[code](code, message, detail);
}

function optionalNumber(text: string): number | undefined {
  if (!/^[0-9]{1,15}$/.test(text)) {
    return undefined;
  }
  return Number(text);
}

/**
 * Convert whatever the native addon threw into a typed error.
 *
 * The addon reports `"<codepoint>|<byteOffset>|<index>|<text>"` as the message
 * and the stable code as `code` (see `src/lib.rs`). Anything that does not
 * follow that shape is not ours to interpret, so it becomes an
 * {@link InternalError} that keeps the original as `cause`.
 */
export function translateNativeError(error: unknown): MapleBpeError {
  if (error instanceof MapleBpeError) {
    return error;
  }
  if (error instanceof Error) {
    const code: unknown = (error as { code?: unknown }).code;
    if (isErrorCode(code)) {
      const parts = error.message.split("|");
      if (parts.length >= 4) {
        const [codepoint, byteOffset, index] = parts;
        return buildError(code, parts.slice(3).join("|"), {
          codepoint: optionalNumber(codepoint ?? ""),
          byteOffset: optionalNumber(byteOffset ?? ""),
          index: optionalNumber(index ?? ""),
        });
      }
    }
    return new InternalError("INTERNAL", `unexpected native failure: ${error.message}`, {
      cause: error,
    });
  }
  return new InternalError("INTERNAL", "unexpected native failure", { cause: error });
}
