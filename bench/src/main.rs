//! Encoding benchmark: tok-bpe against tiktoken-rs, Hugging Face tokenizers,
//! and a naive minbpe-style reference, all on the same vocabulary.
//!
//! Usage: tok-bench <model.kdl> <cl100k_base.tiktoken> <tokenizer.json> <text> [iterations]
//!
//! Every implementation must produce identical ids before it is timed.

use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::time::{Duration, Instant};

use base64::Engine as _;
use rustc_hash::FxHashMap;
use tok_bpe::{Bpe, Pretokenizer};
use tok_core::Tokenizer;

type BoxResult<T> = Result<T, Box<dyn Error>>;

fn main() -> BoxResult<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        return Err(
            "usage: tok-bench <model.kdl> <cl100k_base.tiktoken> <tokenizer.json> <text> [iterations]"
                .into(),
        );
    }
    let iterations: usize = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(5);

    let model = match tok_formats::load(&args[1])? {
        tok_formats::Loaded::Bpe(model) => *model,
        tok_formats::Loaded::Char(_) => return Err("expected a BPE model".into()),
    };
    let text = fs::read_to_string(&args[4])?;
    let bytes = text.len() as f64;
    let lines: Vec<&str> = text.lines().collect();
    let threads = std::thread::available_parallelism()?.get();

    println!(
        "text: {} bytes, {} lines, {} threads",
        text.len(),
        lines.len(),
        threads
    );
    println!(
        "model: {} tokens, pretokenizer {}",
        model.vocab_size(),
        model.pretokenizer().name()
    );

    let tiktoken = load_tiktoken(&args[2], model.pretokenizer())?;
    let hf = load_hf(&args[3])?;
    let naive = Naive::new(&model);

    // Every implementation must agree before any timing is reported.
    let reference = model.encode(&text)?;
    assert_eq!(
        model.encode_parallel(&text, 0)?,
        reference,
        "tok-bpe encode_parallel disagrees"
    );
    assert_eq!(
        tiktoken.encode_ordinary(&text),
        reference,
        "tiktoken-rs disagrees"
    );
    assert_eq!(naive.encode(&text)?, reference, "naive reference disagrees");
    let mut hf_ids = Vec::new();
    hf.encode_into(
        &text,
        &tokenizers::pipeline::EncodeOptions::default(),
        &mut hf_ids,
    )
    .map_err(|e| format!("{e:?}"))?;
    assert_eq!(hf_ids, reference, "Hugging Face tokenizers disagrees");
    println!("all implementations agree on {} tokens", reference.len());
    println!();

    report("tok-bpe      1 thread ", bytes, iterations, || {
        black_box(model.encode(&text).map(|ids| ids.len()).unwrap_or(0))
    });
    report(
        &format!("tok-bpe      doc   {threads:>2}t"),
        bytes,
        iterations,
        || {
            black_box(
                model
                    .encode_parallel(&text, 0)
                    .map(|ids| ids.len())
                    .unwrap_or(0),
            )
        },
    );
    report(
        &format!("tok-bpe      batch {threads:>2}t"),
        bytes,
        iterations,
        || model.encode_batch(&lines, 0).len(),
    );
    report("  stage: pretokenize  ", bytes, iterations, || {
        model.pretokenizer().split(&text).map(|p| p.len()).unwrap_or(0)
    });
    let pieces = model.pretokenizer().split(&text)?;
    report("  stage: merges (raw) ", bytes, iterations, || {
        pieces.iter().map(|p| model.encode_piece(p.as_bytes()).len()).sum()
    });
    report("tiktoken-rs  1 thread ", bytes, iterations, || {
        black_box(tiktoken.encode_ordinary(&text).len())
    });
    report(
        &format!("tiktoken-rs  batch {threads:>2}t"),
        bytes,
        iterations,
        || parallel_lines(&lines, threads, |line| tiktoken.encode_ordinary(line).len()),
    );
    report("huggingface  1 thread ", bytes, iterations, || {
        let mut out = Vec::new();
        hf.encode_into(
            &text,
            &tokenizers::pipeline::EncodeOptions::default(),
            &mut out,
        )
        .map(|()| black_box(out.len()))
        .unwrap_or(0)
    });
    report(
        &format!("huggingface  batch {threads:>2}t"),
        bytes,
        iterations,
        || {
            hf.encode(
                lines.as_slice(),
                &tokenizers::pipeline::EncodeOptions::default(),
            )
            .wait()
            .map(|enc| black_box(enc.len()))
            .unwrap_or(0)
        },
    );
    report("naive minbpe 1 thread ", bytes, iterations, || {
        naive.encode(&text).map(|ids| ids.len()).unwrap_or(0)
    });
    Ok(())
}

/// Median throughput over `iterations` runs, after one warm-up run.
fn report(label: &str, bytes: f64, iterations: usize, mut run: impl FnMut() -> usize) {
    black_box(run());
    let mut times: Vec<Duration> = (0..iterations)
        .map(|_| {
            let start = Instant::now();
            black_box(run());
            start.elapsed()
        })
        .collect();
    times.sort();
    let median = times[times.len() / 2];
    let mb_per_s = bytes / 1_000_000.0 / median.as_secs_f64();
    println!(
        "{label}  {:>8.2} MB/s  (median {:>8.1} ms)",
        mb_per_s,
        median.as_secs_f64() * 1000.0
    );
}

/// Count tokens over `lines` split across `threads` scoped workers.
fn parallel_lines(lines: &[&str], threads: usize, count: impl Fn(&str) -> usize + Sync) -> usize {
    let chunk = lines.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = lines
            .chunks(chunk)
            .map(|part| {
                let count = &count;
                scope.spawn(move || part.iter().map(|line| count(line)).sum::<usize>())
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or(0)).sum()
    })
}

/// Read a tiktoken file into the encoder map that tiktoken-rs expects.
fn load_tiktoken(path: &str, pretokenizer: Pretokenizer) -> BoxResult<tiktoken_rs::CoreBPE> {
    let text = fs::read_to_string(path)?;
    let mut encoder: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let (token, rank) = line.split_once(' ').ok_or("bad tiktoken line")?;
        encoder.insert(
            base64::engine::general_purpose::STANDARD.decode(token)?,
            rank.parse()?,
        );
    }
    Ok(tiktoken_rs::CoreBPE::new(
        encoder,
        FxHashMap::default(),
        pretokenizer.pattern(),
    )?)
}

/// Load a `tokenizer.json`. Files from older writers go through the upgrade
/// pass first, because the reader only accepts the canonical form.
fn load_hf(path: &str) -> BoxResult<tokenizers::pipeline::Tokenizer> {
    let canonical = tokenizers::canonicalize_file(path).map_err(|e| format!("{e:?}"))?;
    Ok(tokenizers::from_json(&canonical).map_err(|e| format!("{e:?}"))?)
}

/// minbpe-style reference: for each piece, repeatedly merge every occurrence
/// of the lowest-ranked adjacent pair until no pair is mergeable.
struct Naive<'a> {
    model: &'a Bpe,
    byte_ids: [u32; 256],
    pairs: FxHashMap<(u32, u32), u32>,
    pair_of: FxHashMap<u32, (u32, u32)>,
}

impl<'a> Naive<'a> {
    fn new(model: &'a Bpe) -> Self {
        let pairs: FxHashMap<(u32, u32), u32> = model
            .merges()
            .iter()
            .map(|m| ((m.left, m.right), m.id))
            .collect();
        let pair_of = pairs.iter().map(|(pair, id)| (*id, *pair)).collect();
        Self {
            model,
            byte_ids: model.byte_ids(),
            pairs,
            pair_of,
        }
    }

    fn encode(&self, text: &str) -> BoxResult<Vec<u32>> {
        let mut out = Vec::new();
        // Use the regex pretokenizer so Naive reflects a typical unoptimized pipeline.
        for piece in self.model.pretokenizer().split_regex(text)? {
            let mut ids: Vec<u32> = piece.bytes().map(|b| self.byte_ids[usize::from(b)]).collect();
            loop {
                let best = ids
                    .windows(2)
                    .filter_map(|w| self.pairs.get(&(w[0], w[1])).copied())
                    .min();
                let Some(best) = best else { break };
                let pair = self.pair_of[&best];
                let mut merged = Vec::with_capacity(ids.len());
                let mut i = 0;
                while i < ids.len() {
                    if i + 1 < ids.len() && (ids[i], ids[i + 1]) == pair {
                        merged.push(best);
                        i += 2;
                    } else {
                        merged.push(ids[i]);
                        i += 1;
                    }
                }
                ids = merged;
            }
            out.extend(ids);
        }
        Ok(out)
    }
}
