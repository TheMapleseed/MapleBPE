//! Building the id-indexed base token table shared by every importer.

use maplebpe_core::Error;
use maplebpe_core::limits::MAX_VOCAB_SIZE;

/// Put `bytes` at slot `id` of `base`, growing it as needed.
///
/// Refuses ids at or above [`MAX_VOCAB_SIZE`], so the table can never grow
/// past the vocabulary cap, and refuses an id that is already taken.
pub(crate) fn place(base: &mut Vec<Option<Vec<u8>>>, id: u32, bytes: Vec<u8>) -> Result<(), Error> {
    let slot = usize::try_from(id)
        .ok()
        .filter(|&slot| slot < MAX_VOCAB_SIZE)
        .ok_or_else(|| {
            Error::Model(format!(
                "token id {id} is above the maximum {}",
                MAX_VOCAB_SIZE - 1
            ))
        })?;
    if base.len() <= slot {
        base.resize(slot + 1, None);
    }
    if base[slot].is_some() {
        return Err(Error::Model(format!("token id {id} is used twice")));
    }
    base[slot] = Some(bytes);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::place;

    #[test]
    fn place_grows_rejects_duplicates_and_caps_ids() {
        let mut base = Vec::new();
        place(&mut base, 3, b"x".to_vec()).unwrap();
        assert_eq!(base.len(), 4);
        assert!(place(&mut base, 3, b"y".to_vec()).is_err());
        assert!(place(&mut base, u32::MAX, b"z".to_vec()).is_err());
    }
}
