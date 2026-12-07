//! Randomized checks of the hidden-character and space-folding rules.
//!
//! The generator is seeded, so every run checks the same inputs and a failure
//! reproduces exactly. Each case is printed on failure through the assertion
//! message.

use maplebpe_core::hidden::{self, HiddenPolicy, MAX_COMBINING_MARKS, is_hidden};
use maplebpe_core::{Security, spaces};

const CASES: u64 = 2_000;

/// Characters that exercise every rule: visible text, space lookalikes,
/// hidden characters, combining marks, and multi-byte text.
const ALPHABET: &[&str] = &[
    "a", "Z", "7", " ", "\n", "\t", "é", "中", "😀", "\u{00A0}", "\u{3000}", "\u{2003}",
    "\u{200B}", "\u{202E}", "\u{FEFF}", "\u{00AD}", "\u{E000}", "\u{FFFE}", "\u{0}", "\u{7F}",
    "\u{200D}", "\u{FE0F}", "\u{0301}", "\u{0308}",
];

/// Xorshift64* generator. Seeds must be non-zero.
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

fn random_text(rng: &mut Rng, max_pieces: usize) -> String {
    let pieces = rng.below(max_pieces + 1);
    let mut text = String::new();
    for _ in 0..pieces {
        text.push_str(ALPHABET[rng.below(ALPHABET.len())]);
    }
    text
}

/// Length of the longest run of U+0300..U+036F marks, the only marks in the
/// alphabet.
fn longest_mark_run(text: &str) -> usize {
    let mut longest = 0;
    let mut run = 0;
    for ch in text.chars() {
        if ('\u{0300}'..='\u{036F}').contains(&ch) {
            run += 1;
            longest = longest.max(run);
        } else {
            run = 0;
        }
    }
    longest
}

#[test]
fn strip_removes_hidden_characters_and_is_idempotent() {
    for seed in 1..=CASES {
        let mut rng = Rng(seed);
        let text = random_text(&mut rng, 48);
        let once = hidden::apply(&text, HiddenPolicy::Strip)
            .unwrap_or_else(|error| panic!("seed {seed}: {error}"));
        assert!(
            !once.chars().any(is_hidden),
            "seed {seed}: hidden character kept in {once:?}"
        );
        assert!(
            longest_mark_run(&once) <= MAX_COMBINING_MARKS,
            "seed {seed}: mark run kept in {once:?}"
        );
        assert!(once.len() <= text.len(), "seed {seed}: Strip grew the text");
        let twice = hidden::apply(&once, HiddenPolicy::Strip).unwrap();
        assert_eq!(once, twice, "seed {seed}: Strip is not idempotent");
    }
}

#[test]
fn reject_accepts_only_clean_text_and_names_what_it_refuses() {
    for seed in 1..=CASES {
        let mut rng = Rng(seed);
        let text = random_text(&mut rng, 48);
        match hidden::apply(&text, HiddenPolicy::Reject) {
            Ok(checked) => {
                assert_eq!(checked, text, "seed {seed}");
                assert!(
                    !text.chars().any(is_hidden),
                    "seed {seed}: {text:?} accepted"
                );
            }
            Err(_) => assert!(
                text.chars().any(is_hidden) || longest_mark_run(&text) > MAX_COMBINING_MARKS,
                "seed {seed}: clean text {text:?} refused"
            ),
        }
    }
}

#[test]
fn allow_never_changes_text() {
    for seed in 1..=CASES {
        let mut rng = Rng(seed);
        let text = random_text(&mut rng, 48);
        let allowed = hidden::apply(&text, HiddenPolicy::Allow).unwrap();
        assert_eq!(allowed, text, "seed {seed}");
    }
}

#[test]
fn folding_leaves_no_space_lookalikes_and_is_idempotent() {
    for seed in 1..=CASES {
        let mut rng = Rng(seed);
        let text = random_text(&mut rng, 48);
        let folded = spaces::fold(&text).into_owned();
        assert_eq!(
            spaces::fold(&folded),
            folded,
            "seed {seed}: fold is not idempotent"
        );
        assert!(
            folded.len() <= text.len(),
            "seed {seed}: fold grew the text"
        );
        for ch in folded.chars() {
            let single = ch.to_string();
            assert_eq!(
                spaces::fold(&single),
                single,
                "seed {seed}: lookalike {ch:?} survived in {folded:?}"
            );
        }
    }
}

#[test]
fn security_clean_is_hidden_policy_then_folding() {
    let security = Security {
        hidden: HiddenPolicy::Strip,
        parse_specials: false,
        fold_spaces: true,
    };
    for seed in 1..=CASES {
        let mut rng = Rng(seed);
        let text = random_text(&mut rng, 48);
        let expected =
            spaces::fold(&hidden::apply(&text, HiddenPolicy::Strip).unwrap()).into_owned();
        let cleaned = security.clean(&text).unwrap();
        assert_eq!(cleaned, expected, "seed {seed}");
    }
}
