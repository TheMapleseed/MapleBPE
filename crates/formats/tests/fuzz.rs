//! Randomized checks of the model file parsers. Each parser takes damaged or
//! hostile input and must return an error or a model that works. It must never
//! panic. Seeded, so every run checks the same inputs.

use maplebpe_bpe::{Bpe, Pretokenizer, Tokenizer};
use maplebpe_char::{CharTokenizer, Config};
use maplebpe_formats::{bpe_from_kdl, bpe_to_kdl, char_from_kdl, char_to_kdl, hf, tiktoken};

const CASES: u64 = 400;

/// Characters that are meaningful to the KDL, JSON, and tiktoken parsers,
/// plus multi-byte text and hidden characters.
const PUNCTUATION: &[&str] = &[
    "{", "}", "[", "]", "(", ")", "\"", "\\", ":", ",", "=", "#", " ", "\n", "\r", "\t", "0", "1",
    "7", "9", "-", ".", "a", "b", "é", "中", "\u{0}", "\u{FEFF}", "\u{200B}", "\u{202E}",
    "\u{FFFD}", "bpe", "model", "version", "merge", "token", "null", "true", "false",
];

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }

    fn piece(&mut self) -> &'static str {
        PUNCTUATION[self.below(PUNCTUATION.len())]
    }
}

/// Apply one to four random edits (replace, delete a run, insert, truncate).
/// Edits work on characters, so the result is always valid UTF-8.
fn mutate(rng: &mut Rng, base: &str) -> String {
    let mut chars: Vec<char> = base.chars().collect();
    for _ in 0..=rng.below(4) {
        let len = chars.len();
        let at = rng.below(len + 1);
        match rng.below(4) {
            0 if at < len => {
                chars[at] = rng.piece().chars().next().unwrap_or('?');
            }
            1 => {
                let end = (at + 1 + rng.below(24)).min(len);
                chars.drain(at..end);
            }
            2 => {
                let inserted: String = (0..=rng.below(3)).map(|_| rng.piece()).collect();
                chars.splice(at..at, inserted.chars());
            }
            _ => chars.truncate(at),
        }
    }
    chars.into_iter().collect()
}

fn garbage(rng: &mut Rng) -> String {
    let pieces = rng.below(200);
    (0..pieces).map(|_| rng.piece()).collect()
}

/// A loaded model must be usable: encoding works, and whatever it produces
/// decodes back.
fn exercise(model: &dyn Tokenizer) {
    for sample in ["the cat", "fn main() {}", "é 中 😀", ""] {
        if let Ok(ids) = model.encode(sample) {
            assert!(model.decode(&ids).is_ok(), "encoded ids do not decode");
        }
    }
}

fn bpe_base() -> String {
    let model = Bpe::train(
        &"the cat sat on the mat fn main() {}\n".repeat(8),
        300,
        &["<e>"],
    )
    .unwrap();
    bpe_to_kdl(&model)
}

#[test]
fn damaged_bpe_model_files_never_panic() {
    let base = bpe_base();
    let mut loaded = 0;
    for seed in 1..=CASES {
        let mut rng = Rng(seed);
        let damaged = mutate(&mut rng, &base);
        if let Ok(model) = bpe_from_kdl(&damaged) {
            exercise(&model);
            loaded += 1;
        }
    }
    // Some edits leave a valid model, so the success path runs too.
    assert!(
        loaded > 0,
        "no damaged file loaded; the success path is untested"
    );
}

#[test]
fn damaged_char_model_files_never_panic() {
    let config = Config::new(60, &["<s>"]);
    let model = CharTokenizer::train("hello world, héllo 你好 fn main()", &config).unwrap();
    let base = char_to_kdl(&model);
    for seed in 1..=CASES {
        let mut rng = Rng(seed ^ 0xC0FF_EE00);
        let damaged = mutate(&mut rng, &base);
        if let Ok(model) = char_from_kdl(&damaged) {
            exercise(&model);
        }
    }
}

#[test]
fn damaged_hugging_face_json_never_panics() {
    let model = Bpe::train(&"the cat sat on the mat\n".repeat(8), 300, &["<e>"]).unwrap();
    let base = hf::export(&model).unwrap();
    for seed in 1..=CASES {
        let mut rng = Rng(seed ^ 0x51DE_0001);
        let damaged = mutate(&mut rng, &base);
        if let Ok(model) = hf::import(&damaged) {
            exercise(&model);
        }
    }
}

#[test]
fn damaged_tiktoken_files_never_panic() {
    let model = Bpe::train(&"the cat sat on the mat\n".repeat(8), 300, &[]).unwrap();
    let base = tiktoken::export(&model).unwrap();
    for seed in 1..=CASES {
        let mut rng = Rng(seed ^ 0x7117_0001);
        let damaged = mutate(&mut rng, &base);
        if let Ok(model) = tiktoken::import(&damaged, Pretokenizer::Cl100k, Vec::new()) {
            exercise(&model);
        }
    }
}

#[test]
fn garbage_never_panics_in_any_parser() {
    for seed in 1..=CASES {
        let mut rng = Rng(seed ^ 0x6A2B_AE00);
        let text = garbage(&mut rng);
        if let Ok(model) = bpe_from_kdl(&text) {
            exercise(&model);
        }
        let _ = char_from_kdl(&text);
        let _ = hf::import(&text);
        let _ = tiktoken::import(&text, Pretokenizer::Gpt2, Vec::new());
    }
}
