//! The facade exposes model files when the `formats` feature is on.

#![cfg(feature = "formats")]

use maplebpe::formats::{bpe_from_kdl, bpe_to_kdl};
use maplebpe::{Bpe, Tokenizer};

#[test]
fn a_model_survives_a_round_trip_through_kdl() {
    let model = Bpe::train("hello hello world world", 270, &[]).unwrap();
    let restored = bpe_from_kdl(&bpe_to_kdl(&model)).unwrap();
    assert_eq!(restored, model);
    let ids = restored.encode("hello world").unwrap();
    assert_eq!(model.encode("hello world").unwrap(), ids);
    assert_eq!(restored.decode_to_string(&ids).unwrap(), "hello world");
}
