# maplebpe-bpe

Byte-level BPE with [SuperBPE](https://arxiv.org/abs/2503.13423) training,
parallel training, and batch encoding. Large inputs are encoded across every
core with the same ids for any thread count.

Most programs should depend on [`maplebpe`](https://crates.io/crates/maplebpe)
instead, which re-exports this crate.

Licensed GPL-3.0-or-later. Source: <https://github.com/TheMapleseed/MapleBPE>
