//! Portable reference implementations. These define the semantics; the SIMD
//! modules must agree with them byte for byte.

/// Run of bytes satisfying `pred`, starting at `start`. A `start` past the end
/// returns `start`.
#[inline]
pub(crate) fn run_end(bytes: &[u8], start: usize, pred: impl Fn(u8) -> bool) -> usize {
    let mut end = start;
    while let Some(&byte) = bytes.get(end) {
        if !pred(byte) {
            break;
        }
        end += 1;
    }
    end
}

/// ASCII letter `[A-Za-z]`.
#[inline]
pub(crate) fn is_letter(byte: u8) -> bool {
    byte.is_ascii_alphabetic()
}

/// ASCII digit `[0-9]`.
#[inline]
pub(crate) fn is_digit(byte: u8) -> bool {
    byte.is_ascii_digit()
}

/// ASCII whitespace as `\s` defines it: tab, LF, VT, FF, CR, and space.
#[inline]
pub(crate) fn is_space(byte: u8) -> bool {
    matches!(byte, b'\t' | b'\n' | 0x0B | 0x0C | b'\r' | b' ')
}

/// ASCII that is neither whitespace, a letter, nor a digit.
#[inline]
pub(crate) fn is_other(byte: u8) -> bool {
    byte < 0x80 && !is_space(byte) && !is_letter(byte) && !is_digit(byte)
}

/// Visible ASCII, tab, line feed, or carriage return.
#[inline]
pub(crate) fn is_visible(byte: u8) -> bool {
    (0x20..0x7F).contains(&byte) || matches!(byte, b'\t' | b'\n' | b'\r')
}

// The whole-buffer functions are the public behaviour on targets without a SIMD
// module, and the reference that tests compare the SIMD modules against.
#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
pub(crate) fn letters_end(bytes: &[u8], start: usize) -> usize {
    run_end(bytes, start, is_letter)
}

#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
pub(crate) fn other_end(bytes: &[u8], start: usize) -> usize {
    run_end(bytes, start, is_other)
}

#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
pub(crate) fn visible_end(bytes: &[u8], start: usize) -> usize {
    run_end(bytes, start, is_visible)
}
