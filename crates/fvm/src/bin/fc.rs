//! `fc` — compiles `.f` source into the compact `.fbc` bytecode format
//! (magic header, version tag, static data section, resolved jump offsets).

use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: fc [options] <input.f>

options:
  -o, --output <file>    output path (default: input with .fbc)
      --no-opt           disable the IR optimizer
  -h, --help             show this help";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut opt = true;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            "-o" | "--output" => {
                i += 1;
                match args.get(i) {
                    Some(o) => output = Some(o.clone()),
                    None => {
                        eprintln!("fc: -o needs a value\n\n{USAGE}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--no-opt" => opt = false,
            other => {
                if other.starts_with('-') {
                    eprintln!("fc: unknown option {other}\n\n{USAGE}");
                    return ExitCode::FAILURE;
                }
                if input.is_some() {
                    eprintln!("fc: multiple inputs not supported\n\n{USAGE}");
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
    let output = output.unwrap_or_else(|| {
        let stem = Path::new(&input).extension().is_some();
        if stem {
            input.trim_end_matches(".f").to_string() + ".fbc"
        } else {
            input.clone() + ".fbc"
        }
    });

    let source = match std::fs::read_to_string(&input) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("fc: couldn't read {input}: {err}");
            return ExitCode::FAILURE;
        }
    };
    match fvm::compile_to_bytecode(&source, &input, opt) {
        Ok(bytes) => match std::fs::write(&output, bytes) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("fc: couldn't write {output}: {err}");
                ExitCode::FAILURE
            }
        },
        Err(err) => {
            eprintln!("compile error: {err}");
            ExitCode::FAILURE
        }
    }
}
