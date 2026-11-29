//! `fjit-run` — JIT CLI. Compiles `.f` source (or loads `.fbc` bytecode)
//! and runs it through the in-process JIT.

#[cfg(unix)]
use std::io::Write;
#[cfg(unix)]
use std::path::Path;
use std::process::ExitCode;

#[cfg(unix)]
const USAGE: &str = "usage: fjit-run [options] <program.f | program.fbc>

options:
      --no-opt           disable the IR optimizer
  -h, --help             show this help";

#[cfg(unix)]
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut input: Option<String> = None;
    let mut opt = true;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            "--no-opt" => opt = false,
            other => {
                if other.starts_with('-') && other != "-" {
                    eprintln!("fjit-run: unknown option {other}\n\n{USAGE}");
                    return ExitCode::FAILURE;
                }
                if input.is_some() {
                    eprintln!("fjit-run: multiple inputs not supported\n\n{USAGE}");
                    return ExitCode::FAILURE;
                }
                input = Some(other.to_string());
            }
        }
        i += 1;
    }
    let input = match input {
        Some(p) => p,
        None => {
            eprintln!("{USAGE}");
            return ExitCode::FAILURE;
        }
    };

    let bytes = match std::fs::read(&input) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("fjit-run: couldn't read {input}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let program = if Path::new(&input).extension().is_some_and(|e| e == "fbc") {
        match forth_core::bytecode::deserialize(&bytes) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("fjit-run: invalid bytecode: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let source = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => {
                eprintln!("fjit-run: source file is not valid UTF-8");
                return ExitCode::FAILURE;
            }
        };
        let mut fe = forth_core::Frontend::new(true);
        match fe.compile_source(&source, &input) {
            Ok(mut p) => {
                if opt {
                    forth_core::optimize::optimize_program(&mut p);
                }
                p
            }
            Err(err) => {
                eprintln!("compile error: {err}");
                return ExitCode::FAILURE;
            }
        }
    };

    let code = fjit::run(&program);
    let _ = std::io::stdout().flush();
    ExitCode::from(code as u8)
}

#[cfg(not(unix))]
fn main() -> ExitCode {
    eprintln!("fjit-run is only available on Unix hosts");
    ExitCode::FAILURE
}
