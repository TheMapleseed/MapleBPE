//! Randomized checks of the encoder: round trips, refusals, and parallel
//! agreement. Seeded, so every run checks the same inputs.

use maplebpe_bpe::{Bpe, Tokenizer};
use maplebpe_core::hidden::{self, HiddenPolicy, is_hidden};

const CASES: u64 = 300;

const CLEAN: &[&str] = &[
    "a", "b", "t", "h", "e", " ", "  ", "\n", "\t", "é", "中", "😀", "1", "23", ".", ",", "(", ")",
    "fn ", "let ", "<e>", "\u{00A0}", "\u{3000}", "_", "'s",
];

/// `CLEAN` plus hidden characters and combining marks.
const ALL: &[&str] = &[
    "a", " ", "\n", "é", "中", "😀", "\u{00A0}", "\u{200B}", "\u{202E}", "\u{FEFF}", "\u{0}",
    "\u{0301}", "<e>", "x", "fn ",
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
}

fn random_text(rng: &mut Rng, alphabet: &[&str], max_pieces: usize) -> String {
    let pieces = rng.below(max_pieces + 1);
    let mut text = String::new();
    for _ in 0..pieces {
        text.push_str(alphabet[rng.below(alphabet.len())]);
    }
    text
}

fn model() -> Bpe {
    let corpus = "the cat sat on the mat. fn main() { let x = 1; }\n\
                  café 中文 😀 the the the cat's hat, 12 345\n";
    Bpe::train(&corpus.repeat(20), 400, &["<e>"]).unwrap()
}

#[test]
fn clean_text_round_trips_exactly() {
    let model = model();
    for seed in 1..=CASES {
        let mut rng = Rng(seed);
        let text = random_text(&mut rng, CLEAN, 60);
        let ids = model
            .encode(&text)
            .unwrap_or_else(|error| panic!("seed {seed}: {error}"));
        let bytes = model.decode(&ids).unwrap();
        assert_eq!(bytes, text.as_bytes(), "seed {seed}: {text:?}");
    }
}

#[test]
fn encoding_is_refused_only_for_hidden_or_mark_heavy_text() {
    let model = model();
    for seed in 1..=CASES {
        let mut rng = Rng(seed ^ 0x9E37_79B9);
        let text = random_text(&mut rng, ALL, 60);
        match model.encode(&text) {
            Ok(ids) => {
                assert!(
                    !text.chars().any(is_hidden),
                    "seed {seed}: {text:?} accepted"
                );
                assert_eq!(model.decode(&ids).unwrap(), text.as_bytes(), "seed {seed}");
            }
            Err(_) => assert!(
                hidden::apply(&text, HiddenPolicy::Reject).is_err(),
                "seed {seed}: {text:?} refused for a reason other than hidden text"
            ),
        }
    }
}

#[test]
fn parallel_and_batch_encoding_match_sequential() {
    let model = model();
    for seed in 1..=CASES / 10 {
        let mut rng = Rng(seed.wrapping_mul(0x51_7CC1_B727_220A) | 1);
        // Long enough that the parallel path shards the text on some seeds.
        let text = random_text(&mut rng, CLEAN, 30_000);
        let sequential = model.encode_parallel(&text, 1).unwrap();
        assert_eq!(
            model.encode(&text).unwrap(),
            sequential,
            "seed {seed}: default all-core encode differs from 1-thread"
        );
        assert_eq!(
            model.encode_parallel(&text, 4).unwrap(),
            sequential,
            "seed {seed}: 4-thread parallel differs from 1-thread"
        );
    }
    let texts: Vec<String> = (1..=32)
        .map(|seed| random_text(&mut Rng(seed), CLEAN, 200))
        .collect();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let batch = model.encode_batch(&refs, 4);
    for (text, result) in texts.iter().zip(batch) {
        assert_eq!(result.unwrap(), model.encode(text).unwrap());
    }
}

#[test]
fn encode_into_matches_encode_and_clears_its_buffer() {
    let model = model();
    let mut buffer = vec![u32::MAX; 8];
    for seed in 1..=CASES {
        let mut rng = Rng(seed);
        let text = random_text(&mut rng, CLEAN, 40);
        model.encode_into(&text, &mut buffer).unwrap();
        assert_eq!(buffer, model.encode(&text).unwrap(), "seed {seed}");
    }
}
