//! Encoding benchmark: maplebpe-bpe against tiktoken-rs, Hugging Face tokenizers,
//! and a naive minbpe-style reference, all on the same vocabulary.
//!
//! Usage: maplebpe-bench <model.kdl> <cl100k_base.tiktoken> <text> [iterations]
//!
//! The Hugging Face tokenizer is built in memory from the same `.kdl` model,
//! so no `.json` file is written or read.
//!
//! Every implementation must produce identical ids before it is timed.

#![forbid(unsafe_code)]

mod hf_export;

use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::time::{Duration, Instant};

use base64::Engine as _;
use rustc_hash::FxHashMap;
use maplebpe_bpe::{Bpe, Pretokenizer};
use maplebpe_core::Tokenizer;

type BoxResult<T> = Result<T, Box<dyn Error>>;

fn main() -> BoxResult<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err(
            "usage: maplebpe-bench <model.kdl> <cl100k_base.tiktoken> <text> [iterations]".into(),
        );
    }
    let iterations: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(5);
    if iterations == 0 {
        return Err("iterations must be at least 1".into());
    }

    let model = match maplebpe_formats::load(&args[1])? {
        maplebpe_formats::Loaded::Bpe(model) => *model,
        maplebpe_formats::Loaded::Char(_) => return Err("expected a BPE model".into()),
    };
    let text = fs::read_to_string(&args[3])?;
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
    let hf = build_hf(&model)?;
    let naive = Naive::new(&model);

    // Every implementation must agree before any timing is reported.
    let reference = model.encode(&text)?;
    assert_eq!(
        model.encode_parallel(&text, 1)?,
        reference,
        "maplebpe-bpe 1-thread disagrees with default all-core encode"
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

    // Batch correctness: every line must encode identically in every library
    // and in our own batch path, otherwise the batch timings would compare
    // different work.
    let ours_per_line: Vec<Vec<u32>> = lines
        .iter()
        .map(|line| model.encode(line))
        .collect::<Result<_, _>>()?;
    let ours_batch: Vec<Vec<u32>> = model
        .encode_batch(&lines, 0)
        .into_iter()
        .collect::<Result<_, _>>()?;
    assert_eq!(ours_batch, ours_per_line, "maplebpe-bpe encode_batch disagrees");
    let hf_batch = hf
        .encode(
            lines.as_slice(),
            &tokenizers::pipeline::EncodeOptions::default(),
        )
        .wait()
        .map_err(|e| format!("{e:?}"))?;
    assert_eq!(hf_batch.len(), lines.len(), "Hugging Face batch length");
    for (index, (enc, ours)) in hf_batch.iter().zip(&ours_per_line).enumerate() {
        let theirs: Vec<u32> = enc.ids().iter().map(|token| token.id()).collect();
        assert_eq!(
            theirs, *ours,
            "batch line {index} disagrees with Hugging Face"
        );
    }
    for (index, line) in lines.iter().enumerate() {
        let theirs = tiktoken.encode_ordinary(line);
        assert_eq!(
            theirs, ours_per_line[index],
            "batch line {index} disagrees with tiktoken-rs"
        );
    }
    println!("batch ids agree with Hugging Face and tiktoken-rs on every line");
    println!();

    let mut reuse = Vec::new();
    report(
        &format!("maplebpe-bpe      doc   {threads:>2}t"),
        bytes,
        iterations,
        || {
            model
                .encode_into(&text, &mut reuse)
                .map(|()| black_box(reuse.len()))
                .unwrap_or(0)
        },
    );
    report("maplebpe-bpe      1 thread ", bytes, iterations, || {
        model
            .encode_parallel_into(&text, 1, &mut reuse)
            .map(|()| black_box(reuse.len()))
            .unwrap_or(0)
    });
    report(
        &format!("maplebpe-bpe      batch {threads:>2}t"),
        bytes,
        iterations,
        || model.encode_batch(&lines, 0).len(),
    );
    report("  stage: hidden scan  ", bytes, iterations, || {
        maplebpe_core::hidden::apply(&text, maplebpe_core::HiddenPolicy::Reject)
            .map(|clean| clean.len())
            .unwrap_or(0)
    });
    report("  stage: pretokenize  ", bytes, iterations, || {
        let mut count = 0usize;
        model.pretokenizer().for_each_piece(&text, |_| count += 1);
        count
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

    // Interleaved batch head-to-head, with each library's own parallelism on.
    paired(
        "maplebpe-bpe batch",
        || model.encode_batch(&lines, 0).len(),
        "huggingface batch",
        || {
            hf.encode(
                lines.as_slice(),
                &tokenizers::pipeline::EncodeOptions::default(),
            )
            .wait()
            .map(|enc| enc.len())
            .unwrap_or(0)
        },
        bytes,
        iterations,
    );
    paired(
        "maplebpe-bpe batch",
        || model.encode_batch(&lines, 0).len(),
        "tiktoken-rs batch",
        || parallel_lines(&lines, threads, |line| tiktoken.encode_ordinary(line).len()),
        bytes,
        iterations,
    );

    // Interleaved single-document head-to-head, each library's default encode_into.
    let mut ours_buf = Vec::new();
    let mut hf_buf = Vec::new();
    paired(
        "maplebpe-bpe doc",
        || {
            model
                .encode_into(&text, &mut ours_buf)
                .map(|()| ours_buf.len())
                .unwrap_or(0)
        },
        "huggingface doc",
        || {
            hf_buf.clear();
            hf.encode_into(
                &text,
                &tokenizers::pipeline::EncodeOptions::default(),
                &mut hf_buf,
            )
            .map(|()| hf_buf.len())
            .unwrap_or(0)
        },
        bytes,
        iterations,
    );

    // Interleaved, explicit single-thread head-to-head for reference.
    paired(
        "maplebpe-bpe 1t",
        || {
            model
                .encode_parallel_into(&text, 1, &mut ours_buf)
                .map(|()| ours_buf.len())
                .unwrap_or(0)
        },
        "huggingface 1t",
        || {
            hf_buf.clear();
            hf.encode_into(
                &text,
                &tokenizers::pipeline::EncodeOptions::default(),
                &mut hf_buf,
            )
            .map(|()| hf_buf.len())
            .unwrap_or(0)
        },
        bytes,
        iterations,
    );
    Ok(())
}

/// Run two implementations alternately and report the median of the per-pair
/// time ratio. Interleaving makes both see the same machine conditions, which
/// matters on laptops whose clock speed drifts during a run.
fn paired(
    name_a: &str,
    mut run_a: impl FnMut() -> usize,
    name_b: &str,
    mut run_b: impl FnMut() -> usize,
    bytes: f64,
    iterations: usize,
) {
    black_box(run_a());
    black_box(run_b());
    let mut times_a = Vec::with_capacity(iterations);
    let mut times_b = Vec::with_capacity(iterations);
    let mut ratios = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        black_box(run_a());
        let a = start.elapsed();
        let start = Instant::now();
        black_box(run_b());
        let b = start.elapsed();
        ratios.push(a.as_secs_f64() / b.as_secs_f64());
        times_a.push(a);
        times_b.push(b);
    }
    for (name, times) in [(name_a, &mut times_a), (name_b, &mut times_b)] {
        times.sort();
        let median = times[times.len() / 2];
        println!(
            "paired  {name:<14} {:>8.2} MB/s  (median {:>8.1} ms, best {:>8.1} ms)",
            bytes / 1_000_000.0 / median.as_secs_f64(),
            median.as_secs_f64() * 1000.0,
            times[0].as_secs_f64() * 1000.0,
        );
    }
    ratios.sort_by(f64::total_cmp);
    let median_ratio = ratios[ratios.len() / 2];
    println!(
        "paired  {name_a} / {name_b}: median time ratio {median_ratio:.2} ({:.2}x {} )",
        if median_ratio < 1.0 {
            1.0 / median_ratio
        } else {
            median_ratio
        },
        if median_ratio < 1.0 {
            "faster"
        } else {
            "slower"
        }
    );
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
    let best = times[0];
    let mb_per_s = bytes / 1_000_000.0 / median.as_secs_f64();
    let best_mb_per_s = bytes / 1_000_000.0 / best.as_secs_f64();
    println!(
        "{label}  {:>8.2} MB/s  (median {:>8.1} ms)   best {:>8.2} MB/s",
        mb_per_s,
        median.as_secs_f64() * 1000.0,
        best_mb_per_s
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

/// Build the Hugging Face tokenizer for `model` in memory: export it as a
/// `tokenizer.json` string, run the upgrade pass (a no-op for current output,
/// kept so the reader always gets the canonical form), and load it.
fn build_hf(model: &Bpe) -> BoxResult<tokenizers::pipeline::Tokenizer> {
    let json = hf_export::export(model).map_err(|e| format!("{e}"))?;
    let canonical = tokenizers::canonicalize_str(&json).map_err(|e| format!("{e:?}"))?;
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
            let mut ids: Vec<u32> = piece
                .bytes()
                .map(|b| self.byte_ids[usize::from(b)])
                .collect();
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
