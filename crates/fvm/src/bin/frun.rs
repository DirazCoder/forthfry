//! `frun` — validates `.fbc` headers and jump bounds, then executes the
//! bytecode quickly in the stack VM.

use std::io::Write;
use std::process::ExitCode;

const USAGE: &str = "usage: frun <program.fbc>";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if args.len() != 1 {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    }
    let bytes = match std::fs::read(&args[0]) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("frun: couldn't read {}: {err}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    let program = match fvm::load_bytecode(&bytes) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("frun: invalid bytecode: {err}");
            return ExitCode::FAILURE;
        }
    };
    let code = fvm::run(&program);
    let _ = std::io::stdout().flush();
    ExitCode::from(code as u8)
}
