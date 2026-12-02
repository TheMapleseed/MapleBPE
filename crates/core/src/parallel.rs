//! Deterministic multithreading helpers.
//!
//! Every helper here returns the same result regardless of thread count.
//! Work is split into contiguous chunks and joined in order, so parallel
//! output is identical to sequential output.

use std::num::NonZero;
use std::thread;

use crate::limits::MAX_THREADS;

/// Smallest text worth splitting across threads.
const MIN_SHARD_BYTES: usize = 64 * 1024;

/// Number of workers to use for `items` units of work.
///
/// `requested == 0` picks the machine's available parallelism. The result is
/// clamped to `1..=MAX_THREADS` and to `items`.
#[must_use]
pub fn worker_count(requested: usize, items: usize) -> usize {
    let auto = thread::available_parallelism()
        .map(NonZero::get)
        .unwrap_or(1);
    let wanted = if requested == 0 { auto } else { requested };
    wanted.clamp(1, MAX_THREADS).min(items.max(1))
}

/// Apply `f` to every item across up to `threads` workers.
///
/// Results are returned in input order. If a worker panics, the panic is
/// re-raised on the calling thread.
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
    let chunk = items.len().div_ceil(workers);
    thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|part| {
                let f = &f;
                scope.spawn(move || part.iter().map(f).collect::<Vec<R>>())
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| match handle.join() {
                Ok(results) => results,
                Err(panic) => std::panic::resume_unwind(panic),
            })
            .collect()
    })
}

/// Split `text` into at most `parts` pieces, each ending just after a newline
/// that is followed by a letter or digit.
///
/// Pieces concatenate back to `text`. Texts under 64 KiB are not split.
///
/// The cut is placed only where the next character is alphanumeric. For the
/// `Subword` and `Superword` pretokenizers, which training uses, no match
/// starts before such a newline and continues past it, so pretokenizing each
/// shard gives the same pieces as pretokenizing the whole text. (The GPT-2
/// pattern has a lookahead that can see across a cut, so it is not covered;
/// training never uses it.)
#[must_use]
pub fn shard_at_newlines(text: &str, parts: usize) -> Vec<&str> {
    if parts <= 1 || text.len() < MIN_SHARD_BYTES {
        return vec![text];
    }
    let mut shards = Vec::with_capacity(parts);
    let mut start = 0;
    for index in 1..parts {
        let mut target = text.len() * index / parts;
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

/// First position at or after `from` that is just past a newline followed by
/// an alphanumeric character.
fn next_cut(text: &str, from: usize) -> Option<usize> {
    let mut search = from;
    loop {
        let relative = text[search..].find('\n')?;
        let cut = search + relative + 1;
        match text[cut..].chars().next() {
            Some(next) if next.is_alphanumeric() => return Some(cut),
            Some(_) => search = cut,
            None => return None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{map, shard_at_newlines};

    #[test]
    fn map_preserves_order_for_any_thread_count() {
        let items: Vec<u64> = (0..1000).collect();
        let expected: Vec<u64> = items.iter().map(|x| x * x).collect();
        for threads in [0, 1, 2, 3, 8, 64] {
            assert_eq!(
                map(&items, threads, |x| x * x),
                expected,
                "threads={threads}"
            );
        }
    }

    #[test]
    fn shards_concatenate_back_to_the_input() {
        let line = "a line of text with ünïcode 你好 and\n";
        let text = line.repeat(10_000);
        for parts in [1, 2, 5, 16] {
            let shards = shard_at_newlines(&text, parts);
            assert_eq!(shards.concat(), text, "parts={parts}");
            for shard in &shards[..shards.len() - 1] {
                assert!(shard.ends_with('\n'));
            }
        }
    }

    #[test]
    fn short_text_is_not_sharded() {
        assert_eq!(shard_at_newlines("short\ntext", 8), vec!["short\ntext"]);
    }
}
