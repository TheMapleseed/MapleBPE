/**
 * maplebpe: a strict, fast tokenizer.
 *
 * Byte-level BPE with SuperBPE training and a character-level tokenizer.
 * Hidden and formatting characters are rejected by default.
 *
 * @packageDocumentation
 */

export { VERSION } from "./native.js";
export {
  CombiningMarkRunError,
  DecodeError,
  HiddenCharacterError,
  InternalError,
  InvalidArgumentError,
  InvalidUtf8Error,
  IoError,
  LimitExceededError,
  MapleBpeError,
  ModelError,
  UnknownTokenError,
  UnsupportedError,
  UntrustedModelError,
  type ErrorCode,
  type ErrorDetail,
} from "./errors.js";
export {
  Tokenizer,
  type BatchOptions,
  type Ids,
  type Kind,
  type LoadOptions,
  type SaveOptions,
  type TrainOptions,
} from "./tokenizer.js";
