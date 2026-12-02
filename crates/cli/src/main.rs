//! Command-line tool for the tokenizer workspace. The binary is `bpe`.

#![forbid(unsafe_code)]

mod args;
mod commands;

use std::process::ExitCode;

fn main() -> ExitCode {
    let raw = match unicode_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("error: {message}");
            return ExitCode::from(2);
        }
    };
    match args::parse(&raw).and_then(commands::run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            eprintln!("error: {failure}");
            ExitCode::from(failure.exit_code())
        }
    }
}

/// Command-line arguments after the program name, rejecting any that are not
/// valid Unicode instead of silently mangling them.
fn unicode_args() -> Result<Vec<String>, String> {
    let mut args = Vec::new();
    for (index, arg) in std::env::args_os().enumerate().skip(1) {
        match arg.into_string() {
            Ok(text) => args.push(text),
            Err(_) => return Err(format!("argument {index} is not valid Unicode")),
        }
    }
    Ok(args)
}
