//! Command-line tool for the tokenizer workspace. The binary is `bpe`.

#![forbid(unsafe_code)]

mod args;
mod commands;

use std::process::ExitCode;

use commands::status;

fn main() -> ExitCode {
    let raw = match unicode_args() {
        Ok(args) => args,
        Err(message) => {
            status(&format!("error: {message}"));
            return ExitCode::from(2);
        }
    };
    let parsed = match args::parse(&raw) {
        Ok(command) => command,
        Err(failure) => {
            status(&format!("error: {failure}"));
            return ExitCode::from(failure.exit_code());
        }
    };
    let runtime = match tokio::runtime::Builder::new_multi_thread().build() {
        Ok(rt) => rt,
        Err(error) => {
            status(&format!("error: starting the async runtime: {error}"));
            return ExitCode::from(1);
        }
    };
    let outcome = runtime.block_on(commands::run(parsed));
    // A blocking stdin read cannot be cancelled; waiting for it would hang the
    // exit until the user sends EOF. Everything the command needed has
    // finished by now, so leftover tasks are abandoned.
    runtime.shutdown_background();
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) if failure.is_broken_pipe() => ExitCode::SUCCESS,
        Err(failure) => {
            status(&format!("error: {failure}"));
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
