//! Deterministic work-stealing multithreading helpers powered by Rayon.
//!
//! Every helper here returns the exact same result regardless of thread count.
//! Rayon's indexed parallel iterators steal work dynamically across uneven
//! inputs while collecting outputs strictly in input order.
//!
//! A thread count of `0` runs on Rayon's global pool, which has one worker per
//! logical CPU, so every core the machine reports is used. An explicit count
//! runs at most that many workers at a time on the same global pool. No threads
//! are created or cached per count, so the OS thread total is set by the machine,
//! not by callers.

use std::num::NonZero;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use rayon::prelude::*;

use crate::limits::MAX_THREADS;

/// Smallest text worth splitting across threads.
pub const MIN_SHARD_BYTES: usize = 16 * 1024;

/// Number of logical CPUs, at least 1.
#[must_use]
pub fn available_cores() -> usize {
    thread::available_parallelism()
        .map(NonZero::get)
        .unwrap_or(1)
}

/// Number of workers to use for `items` units of work.
///
/// `requested == 0` uses every core: the size of Rayon's global pool. An
/// explicit request is clamped to `1..=MAX_THREADS`. Either way the result is
/// at most `items` (and at least 1).
#[must_use]
pub fn worker_count(requested: usize, items: usize) -> usize {
    let wanted = if requested == 0 {
        rayon::current_num_threads().max(available_cores())
    } else {
        requested.clamp(1, MAX_THREADS)
    };
    wanted.min(items.max(1))
}

/// Apply `f` to every item across up to `threads` Rayon workers.
///
/// When `threads == 0`, work runs on Rayon's global work-stealing pool with no
/// thread-spawn overhead. Results are returned in input order. If a worker
/// panics, Rayon propagates the panic to the calling thread.
pub fn map<T, R, F>(items: &[T], threads: usize, f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    let workers = worker_count(threads, items.len());
    if workers <= 1 || items.len() < 2 {
        return items.iter().map(f).collect();
    }
    if threads == 0 {
        return items.par_iter().map(&f).collect();
    }
    bounded(workers, |next| {
        let mut out = Vec::new();
        while let Some(index) = claim(next, items.len()) {
            out.push((index, f(&items[index])));
        }
        out
    })
}

/// Apply `f` to every item across up to `threads` Rayon workers, giving each
/// split its own reusable per-worker state created by `init`.
///
/// Useful for amortizing scratch buffers and caches across thousands of items
/// without synchronization. Results are returned in input order.
pub fn map_with_init<T, S, R, Init, F>(items: &[T], threads: usize, init: Init, f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    Init: Fn() -> S + Sync + Send,
    F: Fn(&mut S, &T) -> R + Sync,
{
    let workers = worker_count(threads, items.len());
    if workers <= 1 || items.len() < 2 {
        let mut state = init();
        return items.iter().map(|item| f(&mut state, item)).collect();
    }
    if threads == 0 {
        return items.par_iter().map_init(&init, &f).collect();
    }
    bounded(workers, |next| {
        let mut state = init();
        let mut out = Vec::new();
        while let Some(index) = claim(next, items.len()) {
            out.push((index, f(&mut state, &items[index])));
        }
        out
    })
}

/// Smallest total element count worth copying in parallel in [`flatten_into`].
const PARALLEL_FLATTEN_ELEMENTS: usize = 64 * 1024;

/// Copy every slice in `parts` consecutively into `out`, reusing `out`'s
/// existing capacity and avoiding redundant zeroing of already-initialized
/// elements. Large outputs are copied into disjoint slices across Rayon workers.
pub fn flatten_into<T>(parts: &[Vec<T>], threads: usize, out: &mut Vec<T>)
where
    T: Copy + Default + Send + Sync,
{
    let total: usize = parts.iter().map(Vec::len).sum();
    if out.len() >= total {
        out.truncate(total);
    } else {
        out.resize(total, T::default());
    }
    if total == 0 {
        return;
    }
    let workers = worker_count(threads, parts.len());
    if total < PARALLEL_FLATTEN_ELEMENTS || workers <= 1 || parts.len() < 2 {
        let mut dest = out.as_mut_slice();
        for part in parts {
            let (head, tail) = dest.split_at_mut(part.len());
            head.copy_from_slice(part);
            dest = tail;
        }
        return;
    }
    let mut slices = Vec::with_capacity(parts.len());
    let mut dest = out.as_mut_slice();
    for part in parts {
        let (head, tail) = dest.split_at_mut(part.len());
        slices.push((head, part.as_slice()));
        dest = tail;
    }
    if threads == 0 {
        slices
            .into_par_iter()
            .for_each(|(dst, src)| dst.copy_from_slice(src));
        return;
    }
    // Group the copies so that at most `workers` groups run at once.
    let per_group = slices.len().div_ceil(workers);
    let mut groups = Vec::with_capacity(workers);
    while !slices.is_empty() {
        let at = slices.len().saturating_sub(per_group);
        groups.push(slices.split_off(at));
    }
    groups.into_par_iter().for_each(|group| {
        for (dst, src) in group {
            dst.copy_from_slice(src);
        }
    });
}

/// Claim the next unprocessed index below `len`, or `None` when all are taken.
fn claim(next: &AtomicUsize, len: usize) -> Option<usize> {
    let index = next.fetch_add(1, Ordering::Relaxed);
    (index < len).then_some(index)
}

/// Run `drivers` loops on the global pool, each pulling indices from a shared
/// counter, and return their results in index order.
///
/// Only `drivers` loops exist, so at most that many items are in flight. Each
/// index is claimed exactly once, and sorting by index makes the output
/// independent of scheduling.
fn bounded<R: Send>(
    drivers: usize,
    driver: impl Fn(&AtomicUsize) -> Vec<(usize, R)> + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let mut pairs: Vec<(usize, R)> = (0..drivers)
        .into_par_iter()
        .flat_map_iter(|_| driver(&next))
        .collect();
    pairs.sort_unstable_by_key(|(index, _)| *index);
    pairs.into_iter().map(|(_, result)| result).collect()
}

/// Split `text` into at most `parts` pieces, each ending just after a newline
/// that is followed by a letter or digit.
///
/// Pieces concatenate back to `text`. Texts under [`MIN_SHARD_BYTES`] are not split.
///
/// The cut is placed only where the next character is alphanumeric. For the
/// `Subword`, `Superword`, and `Cl100k` pretokenizers, no match starts before
/// such a newline and continues past it, so pretokenizing each shard gives the
/// same pieces as pretokenizing the whole text. The GPT-2 pattern has a
/// lookahead without an earlier newline branch that can see across this cut;
/// use [`shard_at_word_spaces`] for it.
#[must_use]
pub fn shard_at_newlines(text: &str, parts: usize) -> Vec<&str> {
    shard_with(text, parts, next_newline_cut)
}

/// Split `text` into at most `parts` pieces, each ending just after an ASCII
/// letter that is followed by a space.
///
/// Pieces concatenate back to `text`. Texts under [`MIN_SHARD_BYTES`] are not split.
///
/// For the `Gpt2`, `Cl100k`, and `Subword` patterns, every alternative that can
/// contain a letter ends at the last letter of a run (contractions end in a
/// letter, and letter runs stop before a space), and no alternative looks
/// behind. A match therefore always ends at such a letter and the next one
/// starts at the space, so each shard pretokenizes to the same pieces as the
/// whole text.
#[must_use]
pub fn shard_at_word_spaces(text: &str, parts: usize) -> Vec<&str> {
    shard_with(text, parts, next_word_space_cut)
}

/// Split `text` into at most `parts` pieces at character boundaries.
///
/// Pieces concatenate back to `text`. Texts under [`MIN_SHARD_BYTES`] are not
/// split. This suits tokenizers with no context across characters, such as a
/// character-level tokenizer.
#[must_use]
pub fn shard_at_chars(text: &str, parts: usize) -> Vec<&str> {
    shard_with(text, parts, |text, from| {
        (from > 0 && from < text.len() && text.is_char_boundary(from)).then_some(from)
    })
}

/// Split at up to `parts - 1` cuts found by `next_cut`, each searched from an
/// evenly spaced target.
fn shard_with(text: &str, parts: usize, next_cut: fn(&str, usize) -> Option<usize>) -> Vec<&str> {
    // Finer shards than MIN_SHARD_BYTES only add overhead, and the clamp also
    // bounds the allocation below for any `parts` a caller passes.
    let parts = parts.min(text.len() / MIN_SHARD_BYTES);
    if parts <= 1 {
        return vec![text];
    }
    let mut shards = Vec::with_capacity(parts);
    let mut start = 0;
    for index in 1..parts {
        let Some(mut target) = proportional(text.len(), index, parts) else {
            break;
        };
        while target < text.len() && !text.is_char_boundary(target) {
            target += 1;
        }
        if target <= start || target >= text.len() {
            continue;
        }
        let Some(cut) = next_cut(text, target) else {
            break;
        };
        if cut > start && cut < text.len() {
            shards.push(&text[start..cut]);
            start = cut;
        }
    }
    shards.push(&text[start..]);
    shards
}

/// `len * index / parts` without intermediate overflow on any pointer width.
fn proportional(len: usize, index: usize, parts: usize) -> Option<usize> {
    let wide = (len as u128)
        .checked_mul(index as u128)?
        .checked_div(parts as u128)?;
    usize::try_from(wide).ok()
}

/// First position at or after `from` that is just past a newline followed by
/// an alphanumeric character.
fn next_newline_cut(text: &str, from: usize) -> Option<usize> {
    let mut search = from;
    loop {
        let relative = text.get(search..)?.find('\n')?;
        let cut = search + relative + 1;
        match text.get(cut..)?.chars().next() {
            Some(next) if next.is_alphanumeric() => return Some(cut),
            Some(_) => search = cut,
            None => return None,
        }
    }
}

/// First position at or after `from` (and after the first byte) holding a
/// space whose previous byte is an ASCII letter.
fn next_word_space_cut(text: &str, from: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    (from.max(1)..bytes.len()).find(|&index| {
        bytes.get(index) == Some(&b' ')
            && bytes
                .get(index - 1)
                .is_some_and(|byte| byte.is_ascii_alphabetic())
    })
}

#[cfg(test)]
mod tests {
    use super::{
        MIN_SHARD_BYTES, flatten_into, map, map_with_init, proportional, shard_at_chars,
        shard_at_newlines, shard_at_word_spaces,
    };

    #[test]
    fn map_preserves_order_for_any_thread_count() {
        let items: Vec<u64> = (0..1000).collect();
        let expected: Vec<u64> = items.iter().map(|x| x * x).collect();
        for threads in [0, 1, 2, 3, 8, 64, 200] {
            assert_eq!(
                map(&items, threads, |x| x * x),
                expected,
                "threads={threads}"
            );
            assert_eq!(
                map_with_init(
                    &items,
                    threads,
                    || 0u64,
                    |acc, x| {
                        *acc = acc.wrapping_add(1);
                        x * x
                    }
                ),
                expected,
                "map_with_init threads={threads}"
            );
        }
    }

    #[test]
    fn shards_concatenate_back_to_the_input() {
        let line = "a line of text with ünïcode 你好 and\n";
        let text = line.repeat(10_000);
        for parts in [1, 2, 5, 16, usize::MAX] {
            let shards = shard_at_newlines(&text, parts);
            assert_eq!(shards.concat(), text, "parts={parts}");
            for shard in &shards[..shards.len() - 1] {
                assert!(shard.ends_with('\n'));
            }
            let spaced = shard_at_word_spaces(&text, parts);
            assert_eq!(spaced.concat(), text, "word spaces parts={parts}");
            for shard in &spaced[1..] {
                assert!(shard.starts_with(' '));
            }
            let chars = shard_at_chars(&text, parts);
            assert_eq!(chars.concat(), text, "chars parts={parts}");
            if parts > 1 {
                assert!(chars.len() > 1, "chars parts={parts}");
            }
        }
    }

    #[test]
    fn huge_part_counts_do_not_allocate_or_overflow() {
        let text = "word ".repeat(20_000);
        assert!(shard_at_newlines(&text, usize::MAX).len() <= text.len() / MIN_SHARD_BYTES);
        assert_eq!(
            proportional(usize::MAX, usize::MAX, usize::MAX),
            Some(usize::MAX)
        );
        assert_eq!(proportional(10, 3, 0), None);
    }

    #[test]
    fn flatten_into_reuses_buffers_and_preserves_order() {
        let parts: Vec<Vec<u32>> = (0..16u32)
            .map(|chunk| (chunk * 5000..(chunk + 1) * 5000).collect())
            .collect();
        let expected: Vec<u32> = (0..80_000).collect();
        let mut out = vec![999u32; 100_000];
        flatten_into(&parts, 0, &mut out);
        assert_eq!(out, expected);
        for threads in [2, 3, 7, 64] {
            let mut bounded_out = vec![999u32; 100_000];
            flatten_into(&parts, threads, &mut bounded_out);
            assert_eq!(bounded_out, expected, "threads={threads}");
        }
        flatten_into(&parts[..2], 1, &mut out);
        assert_eq!(out, (0..10_000).collect::<Vec<u32>>());
    }

    #[test]
    fn short_text_is_not_sharded() {
        assert_eq!(shard_at_newlines("short\ntext", 8), vec!["short\ntext"]);
        assert_eq!(shard_at_word_spaces("short text", 8), vec!["short text"]);
    }
}
