//! `finterp` — the reference interpreter. Runs the program **unoptimized**
//! (the ground-truth baseline for differential testing) straight from the
//! front end's IR, with a `Vec<i64>` data stack, `Vec<i64>` return stack,
//! and a linear `Vec<u8>` RAM buffer (1 MiB initial, growable to 1 GiB).
//!
//! `finterp program.f` executes the file; `finterp` with no arguments
//! starts an interactive REPL (multi-line `:` definitions supported).

use forth_core::errors::RunError;
use forth_core::{Frontend, FeedResult};
use std::io::{BufRead, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("usage: finterp [program.f]

Runs program.f with the reference interpreter (unoptimized IR).
With no arguments, starts an interactive REPL.");
        return ExitCode::SUCCESS;
    }
    match args.len() {
        0 => repl(),
        1 => run_file(&args[0]),
        _ => {
            eprintln!("usage: finterp [program.f]");
            ExitCode::FAILURE
        }
    }
}

fn run_file(path: &str) -> ExitCode {
    let source = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("finterp: couldn't read {path}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut fe = Frontend::new(true);
    let program = match fe.compile_source(&source, path) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("compile error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut engine = forth_core::engine::Engine::new(&program);
    match engine.run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(RunError::Exit(code)) => ExitCode::from(code as u8),
        Err(err) => {
            let mut err_out = std::io::stderr();
            let _ = err_out.write_all(format!("runtime error: {}\n", err.message()).as_bytes());
            let _ = err_out.flush();
            ExitCode::FAILURE
        }
    }
}

fn repl() -> ExitCode {
    println!("forthfry REPL — : WORD ... ; definitions span lines, BYE exits");
    let mut fe = Frontend::new(true);
    let stdin = std::io::stdin();
    let mut line_no = 0u32;
    loop {
        print!(">>> ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break, // EOF
            Ok(_) => {}
            Err(_) => break,
        }
        line_no += 1;
        match fe.feed_line(&line) {
            Ok(FeedResult::Empty) => continue,
            Ok(FeedResult::DefOpen) => {
                println!("...");
                continue;
            }
            Ok(FeedResult::Compiled) => {
                let program = fe.snapshot();
                let mut engine = forth_core::engine::Engine::new(&program);
                let outcome = engine.run();
                engine.flush();
                match outcome {
                    Ok(()) => println!(" ok"),
                    Err(RunError::Exit(0)) => {
                        println!(" ok");
                        break;
                    }
                    Err(RunError::Exit(code)) => {
                        println!(" ok [{code}]");
                        break;
                    }
                    Err(err) => {
                        eprintln!("runtime error: {}", err.message());
                    }
                }
                fe.reset_scratch();
            }
            Err(err) => {
                eprintln!("compile error: {err}");
                // A broken `:` in the middle of a multi-line definition has
                // to be abandoned entirely: reset to the top level.
                fe.abandon_definition();
            }
        }
    }
    ExitCode::SUCCESS
}
