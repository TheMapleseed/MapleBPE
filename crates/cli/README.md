# maplebpe-cli

The `bpe` command-line tool: train, encode, decode, inspect, import, and export
tokenizers.

```sh
cargo install maplebpe-cli          # installs the `bpe` binary

bpe train --vocab-size 32000 --output model.kdl corpus.txt
bpe encode --model model.kdl --text "hello world"
bpe help
```

Invisible Unicode is rejected by default, input is read under size limits, and
a model file cannot quietly turn the security checks off.

Licensed GPL-3.0-or-later. Source: <https://github.com/TheMapleseed/MapleBPE>
