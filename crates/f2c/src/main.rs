//! `f2c` — compiles a `.f` program to standalone C99 source.
//!
//! Same front end and optimizer as every other backend in this
//! workspace; the output is a `.c` file you hand to a real compiler,
//! which is the whole point: `fjit`/`fnative` emit machine code
//! themselves for exactly two architectures with deliberately clean
//! baseline code generators, while `f2c` lets gcc/clang/MSVC spend
//! decades of optimizer engineering (register allocation, inlining,
//! unrolling, auto-vectorization) on the program — and runs anywhere a
//! C compiler exists. See `codegen`'s module docs for the byte-exact
//! lowering contract.

use std::fs;
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: f2c [options] <input.f>

options:
  -o, --output <file>    output path (default: input with .c extension)
      --no-opt           disable the IR optimizer
  -h, --help             show this help

Transpiles a .f program to standalone C99 through the shared front end
and IR optimizer. Compile the result with any C compiler and run it:

  cc -O2 -o program program.c -ldl && ./program";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }

    let (input, output, opt) = match parse_args(&args) {
        Ok(parsed) => parsed,
        Err(message) => {
            eprintln!("{message}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };

    let source = match fs::read_to_string(&input) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("couldn't read {input}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let c = match f2c::transpile(&source, &input, opt) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("compile error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let output = output.unwrap_or_else(|| default_output_path(&input));
    if let Err(err) = fs::write(&output, c) {
        eprintln!("couldn't write {output}: {err}");
        return ExitCode::FAILURE;
    }

    println!("compiled {input} -> {output}");
    ExitCode::SUCCESS
}

fn parse_args(args: &[String]) -> Result<(String, Option<String>, bool), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut opt = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output = Some(args.get(i).ok_or("--output needs a value")?.clone());
            }
            "--no-opt" => opt = false,
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {other}"));
            }
            other => {
                if input.is_some() {
                    return Err("more than one input file given".to_string());
                }
                input = Some(other.to_string());
            }
        }
        i += 1;
    }

    Ok((input.ok_or("no input file given")?, output, opt))
}

fn default_output_path(input: &str) -> String {
    Path::new(input)
        .with_extension("c")
        .to_string_lossy()
        .into_owned()
}
