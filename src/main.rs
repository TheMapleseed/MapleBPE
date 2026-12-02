//! Byte-level byte pair encoder.

#![forbid(unsafe_code)]

mod cli;

fn main() -> std::process::ExitCode {
    cli::exit_code(cli::run())
}
