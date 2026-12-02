//! SSE2 implementation for x86_64. SSE2 is part of the x86_64 baseline, so
//! these functions need no runtime feature check.
//!
//! Each 16-byte block is classified in registers. A block that is entirely in
//! the class is skipped; the first block that is not is finished by the scalar
//! code, which finds the exact stop byte.

use std::arch::x86_64::{
    __m128i, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi8, _mm_cmpgt_epi8, _mm_cmplt_epi8,
    _mm_loadu_si128, _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi8,
};

use crate::scalar;

const BLOCK: usize = 16;

/// Load a 16-byte block. The argument is a slice of exactly 16 bytes, so the
/// read stays inside the borrowed memory.
#[inline]
fn load(chunk: &[u8; BLOCK]) -> __m128i {
    // SAFETY: `chunk` points to 16 readable bytes, and `_mm_loadu_si128` has no
    // alignment requirement. SSE2 is part of the x86_64 baseline.
    unsafe { _mm_loadu_si128(chunk.as_ptr().cast()) }
}

/// Lanes holding an ASCII letter. `byte | 0x20` maps `A-Z` onto `a-z` and
/// maps no other byte into that range. The compares are signed, so bytes
/// `>= 0x80` are negative and fall outside both bounds.
#[inline]
fn letter_mask(v: __m128i) -> __m128i {
    // SAFETY: SSE2 baseline; register-only operations.
    unsafe {
        let lower = _mm_or_si128(v, _mm_set1_epi8(0x20));
        _mm_and_si128(
            _mm_cmpgt_epi8(lower, _mm_set1_epi8(0x60)),
            _mm_cmplt_epi8(lower, _mm_set1_epi8(0x7B)),
        )
    }
}

/// Lanes holding an ASCII digit.
#[inline]
fn digit_mask(v: __m128i) -> __m128i {
    // SAFETY: SSE2 baseline; register-only operations.
    unsafe {
        _mm_and_si128(
            _mm_cmpgt_epi8(v, _mm_set1_epi8(0x2F)),
            _mm_cmplt_epi8(v, _mm_set1_epi8(0x3A)),
        )
    }
}

/// Lanes holding `\s` as ASCII defines it: `0x09..=0x0D` and space.
#[inline]
fn space_mask(v: __m128i) -> __m128i {
    // SAFETY: SSE2 baseline; register-only operations.
    unsafe {
        let controls = _mm_and_si128(
            _mm_cmpgt_epi8(v, _mm_set1_epi8(0x08)),
            _mm_cmplt_epi8(v, _mm_set1_epi8(0x0E)),
        );
        _mm_or_si128(controls, _mm_cmpeq_epi8(v, _mm_set1_epi8(0x20)))
    }
}

/// Lanes holding an ASCII byte (`< 0x80`) that is neither whitespace, letter,
/// nor digit.
#[inline]
fn other_mask(v: __m128i) -> __m128i {
    // SAFETY: SSE2 baseline; register-only operations.
    unsafe {
        let non_ascii = _mm_cmplt_epi8(v, _mm_set1_epi8(0));
        let excluded = _mm_or_si128(
            _mm_or_si128(letter_mask(v), digit_mask(v)),
            _mm_or_si128(space_mask(v), non_ascii),
        );
        _mm_andnot_si128(excluded, _mm_cmpeq_epi8(v, v))
    }
}

/// Lanes holding visible ASCII, tab, LF, or CR.
#[inline]
fn visible_mask(v: __m128i) -> __m128i {
    // SAFETY: SSE2 baseline; register-only operations.
    unsafe {
        let printable = _mm_and_si128(
            _mm_cmpgt_epi8(v, _mm_set1_epi8(0x1F)),
            _mm_cmplt_epi8(v, _mm_set1_epi8(0x7F)),
        );
        let controls = _mm_or_si128(
            _mm_or_si128(
                _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\t' as i8)),
                _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\n' as i8)),
            ),
            _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\r' as i8)),
        );
        _mm_or_si128(printable, controls)
    }
}

/// True when every lane of `mask` is set: the movemask has all 16 bits.
#[inline]
fn all_lanes(mask: __m128i) -> bool {
    // SAFETY: SSE2 baseline; register-only movemask.
    let bits = unsafe { _mm_movemask_epi8(mask) };
    (bits as u32) & 0xFFFF == 0xFFFF
}

/// Shared block loop: skip whole blocks inside the class, then finish with the
/// scalar predicate from the first block that is not entirely inside it.
#[inline]
fn run_end(
    bytes: &[u8],
    start: usize,
    mask: impl Fn(__m128i) -> __m128i,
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
