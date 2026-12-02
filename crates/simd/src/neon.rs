//! NEON implementation for aarch64. NEON is part of the aarch64 baseline, so
//! these functions need no runtime feature check.
//!
//! Each 16-byte block is classified in registers. A block that is entirely in
//! the class is skipped; the first block that is not is finished by the scalar
//! code, which finds the exact stop byte.

use std::arch::aarch64::{
    uint8x16_t, vandq_u8, vcgeq_u8, vceqq_u8, vcleq_u8, vdupq_n_u8, vld1q_u8, vminvq_u8,
    vmvnq_u8, vorrq_u8,
};

use crate::scalar;

const BLOCK: usize = 16;

/// Load a 16-byte block. The argument is a slice of exactly 16 bytes, so the
/// read stays inside the borrowed memory.
#[inline]
fn load(chunk: &[u8; BLOCK]) -> uint8x16_t {
    // SAFETY: `chunk` points to 16 readable bytes, and `vld1q_u8` has no
    // alignment requirement. NEON is part of the aarch64 baseline.
    unsafe { vld1q_u8(chunk.as_ptr()) }
}

/// Lanes holding an ASCII letter. `byte | 0x20` maps `A-Z` onto `a-z` and no
/// other byte into that range; bytes `>= 0x80` stay above `z`.
#[inline]
fn letter_mask(v: uint8x16_t) -> uint8x16_t {
    // SAFETY: NEON is part of the aarch64 baseline; these operate on register
    // values only and touch no memory.
    unsafe {
        let lower = vorrq_u8(v, vdupq_n_u8(0x20));
        vandq_u8(
            vcgeq_u8(lower, vdupq_n_u8(b'a')),
            vcleq_u8(lower, vdupq_n_u8(b'z')),
        )
    }
}

/// Lanes holding an ASCII digit.
#[inline]
fn digit_mask(v: uint8x16_t) -> uint8x16_t {
    // SAFETY: NEON baseline; register-only operations.
    unsafe {
        vandq_u8(
            vcgeq_u8(v, vdupq_n_u8(b'0')),
            vcleq_u8(v, vdupq_n_u8(b'9')),
        )
    }
}

/// Lanes holding `\s` as ASCII defines it: `0x09..=0x0D` and space.
#[inline]
fn space_mask(v: uint8x16_t) -> uint8x16_t {
    // SAFETY: NEON baseline; register-only operations.
    unsafe {
        let controls = vandq_u8(
            vcgeq_u8(v, vdupq_n_u8(0x09)),
            vcleq_u8(v, vdupq_n_u8(0x0D)),
        );
        vorrq_u8(controls, vceqq_u8(v, vdupq_n_u8(0x20)))
    }
}

/// Lanes holding an ASCII byte (`< 0x80`) that is neither whitespace, letter,
/// nor digit.
#[inline]
fn other_mask(v: uint8x16_t) -> uint8x16_t {
    // SAFETY: NEON baseline; register-only operations.
    unsafe {
        let non_ascii = vcgeq_u8(v, vdupq_n_u8(0x80));
        let excluded = vorrq_u8(
            vorrq_u8(letter_mask(v), digit_mask(v)),
            vorrq_u8(space_mask(v), non_ascii),
        );
        vmvnq_u8(excluded)
    }
}

/// Lanes holding visible ASCII, tab, LF, or CR.
#[inline]
fn visible_mask(v: uint8x16_t) -> uint8x16_t {
    // SAFETY: NEON baseline; register-only operations.
    unsafe {
        let printable = vandq_u8(
            vcgeq_u8(v, vdupq_n_u8(0x20)),
            vcleq_u8(v, vdupq_n_u8(0x7E)),
        );
        let controls = vorrq_u8(
            vceqq_u8(v, vdupq_n_u8(b'\t')),
            vorrq_u8(
                vceqq_u8(v, vdupq_n_u8(b'\n')),
                vceqq_u8(v, vdupq_n_u8(b'\r')),
            ),
        );
        vorrq_u8(printable, controls)
    }
}

/// True when every lane of `mask` is set. Lanes are `0xFF` or `0x00`, so the
/// minimum across lanes is `0xFF` only when all of them are set.
#[inline]
fn all_lanes(mask: uint8x16_t) -> bool {
    // SAFETY: NEON baseline; register-only reduction.
    unsafe { vminvq_u8(mask) == 0xFF }
}

/// Shared block loop: skip whole blocks inside the class, then finish with the
/// scalar predicate from the first block that is not entirely inside it.
#[inline]
fn run_end(
    bytes: &[u8],
    start: usize,
    mask: impl Fn(uint8x16_t) -> uint8x16_t,
    pred: fn(u8) -> bool,
) -> usize {
    let mut at = start;
    while let Some(chunk) = bytes.get(at..).and_then(<[u8]>::first_chunk::<BLOCK>) {
        if !all_lanes(mask(load(chunk))) {
            break;
        }
        at += BLOCK;
    }
    scalar::run_end(bytes, at, pred)
}

pub(crate) fn letters_end(bytes: &[u8], start: usize) -> usize {
    run_end(bytes, start, letter_mask, scalar::is_letter)
}

pub(crate) fn other_end(bytes: &[u8], start: usize) -> usize {
    run_end(bytes, start, other_mask, scalar::is_other)
}

pub(crate) fn visible_end(bytes: &[u8], start: usize) -> usize {
    run_end(bytes, start, visible_mask, scalar::is_visible)
}
