//! `fwasm` — compiles a `.f` program to a standalone WASI preview 1
//! `.wasm` module or a self-contained browser `.js` bundle.
//!
//! Same front end and optimizer as every other backend in this
//! workspace; the hand-encoding rule is the one `bfwasm` holds itself to
//! as well: no `wat2wasm`, no `wasm-bindgen`, no Emscripten. The module
//! runs as-is under any WASI-preview-1-capable runtime (`wasmtime run`,
//! `wasmer run`, Node's `node:wasi` API, ...), and the browser bundle
//! runs under plain `node` with no flags or dependencies. See `codegen`'s
//! module docs for the byte-exact lowering contract.

use fwasm::{browser, compile_wasm};
use std::fs;
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: fwasm [options] <input.f>

options:
  --target <target>      output target: wasi (default) or browser
  -o, --output <file>    output path (default extension follows target)
      --split            with a browser target, write the .wasm module
                         beside a loader .js that fetches it
      --no-opt           disable the IR optimizer
  -h, --help             show this help

Compiles to a standalone WASI preview 1 .wasm module by default, runnable
under any WASI runtime:

  fwasm program.f
  wasmtime run program.wasm

Use --target browser to write a self-contained JavaScript file with the
module embedded and a minimal WASI shim, runnable under plain Node:

  fwasm program.f --target browser
  node program.js

An output path ending in .js also selects browser mode unless --target
wasi is explicit.";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if has_help_flag(&args) {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }

    let (input, output, target, split, opt) = match parse_args(args) {
        Ok(parsed) => parsed,
        Err(message) => {
            eprintln!("{message}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };

    let source = match fs::read_to_string(&input) {
        Ok(source) => source,
        Err(err) => {
            eprintln!("couldn't read {input}: {err}");
            return ExitCode::FAILURE;
        }
    };

    // Same pipeline every other backend runs (see lib.rs); a compile
    // failure is the front end's text with this exact prefix, exit 1.
    let module = match compile_wasm(&source, &input, opt) {
        Ok(module) => module,
        Err(err) => {
            eprintln!("compile error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let output_path = match output {
        Some(output) => output,
        None => default_output_path(&input, target),
    };

    if split {
        let (wasm_output_path, wasm_filename) = match split_wasm_path(&output_path) {
            Ok(paths) => paths,
            Err(message) => {
                eprintln!("{message}\n\n{USAGE}");
                return ExitCode::FAILURE;
            }
        };
        if let Err(err) = fs::write(&wasm_output_path, &module) {
            eprintln!("couldn't write {wasm_output_path}: {err}");
            return ExitCode::FAILURE;
        }
        // The split loader references the module by adjacent filename;
        // the bytes were compiled once above and reused.
        let loader = browser::compile_split(&wasm_filename);
        if let Err(err) = fs::write(&output_path, loader) {
            eprintln!("couldn't write {output_path}: {err}");
            return ExitCode::FAILURE;
        }
        println!("compiled {input} -> {output_path} and {wasm_output_path}");
        return ExitCode::SUCCESS;
    }

    let output_bytes = match target {
        Target::Wasi => module,
        Target::Browser => browser::compile(&module).into_bytes(),
    };
    if let Err(err) = fs::write(&output_path, output_bytes) {
        eprintln!("couldn't write {output_path}: {err}");
        return ExitCode::FAILURE;
    }

    println!("compiled {input} -> {output_path}");
    ExitCode::SUCCESS
}

fn has_help_flag(args: &[String]) -> bool {
    args.iter().any(|arg| arg == "-h" || arg == "--help")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    Wasi,
    Browser,
}

fn parse_target(value: &str) -> Result<Target, String> {
    match value {
        "wasi" => Ok(Target::Wasi),
        "browser" => Ok(Target::Browser),
        other => Err(format!("unknown target: {other}")),
    }
}

/// An explicit target wins; otherwise a `.js` output path implies the
/// browser bundle, since that's the only thing a .js file can usefully
/// hold here.
fn resolve_target(explicit: Option<Target>, output: Option<&str>) -> Target {
    explicit.unwrap_or_else(|| {
        if output.is_some_and(|path| {
            Path::new(path)
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("js"))
        }) {
            Target::Browser
        } else {
            Target::Wasi
        }
    })
}

fn parse_args(args: Vec<String>) -> Result<(String, Option<String>, Target, bool, bool), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut target: Option<Target> = None;
    let mut split = false;
    let mut opt = true;

    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--target" => {
                let value = args.next().ok_or("--target needs a value")?;
                target = Some(parse_target(&value)?);
            }
            "--split" => split = true,
            "--no-opt" => opt = false,
            "-o" | "--output" => output = Some(args.next().ok_or("--output needs a value")?),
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
    }

    let input = input.ok_or("no input file given")?;
    let target = resolve_target(target, output.as_deref());
    if split && target != Target::Browser {
        return Err("--split requires the browser target".into());
    }
    Ok((input, output, target, split, opt))
}

/// A `--split` loader writes the module next to itself; the loader path
/// obviously can't *be` the .wasm, and it must name a file.
fn split_wasm_path(js_output_path: &str) -> Result<(String, String), String> {
    let js_path = Path::new(js_output_path);
    if js_path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("wasm"))
    {
        return Err("--split cannot use a .wasm loader path".into());
    }
    let wasm_path = js_path.with_extension("wasm");
    let wasm_filename = wasm_path
        .file_name()
        .ok_or("--split output path must include a filename")?
        .to_string_lossy()
        .into_owned();
    Ok((wasm_path.to_string_lossy().into_owned(), wasm_filename))
}

fn default_output_path(input_path: &str, target: Target) -> String {
    Path::new(input_path)
        .with_extension(match target {
            Target::Wasi => "wasm",
            Target::Browser => "js",
        })
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_flag_is_recognized() {
        assert!(has_help_flag(&["-h".into()]));
        assert!(has_help_flag(&["--help".into()]));
        assert!(!has_help_flag(&["program.f".into()]));
    }

    #[test]
    fn target_names_are_validated() {
        assert_eq!(parse_target("wasi"), Ok(Target::Wasi));
        assert_eq!(parse_target("browser"), Ok(Target::Browser));
        assert_eq!(
            parse_target("unknown"),
            Err("unknown target: unknown".into())
        );
    }

    #[test]
    fn output_extension_selects_browser_unless_target_is_explicit() {
        assert_eq!(resolve_target(None, Some("program.js")), Target::Browser);
        assert_eq!(resolve_target(None, Some("program.JS")), Target::Browser);
        assert_eq!(resolve_target(None, Some("program.wasm")), Target::Wasi);
        assert_eq!(resolve_target(None, Some("program")), Target::Wasi);
        assert_eq!(resolve_target(None, None), Target::Wasi);
        assert_eq!(
            resolve_target(Some(Target::Wasi), Some("program.js")),
            Target::Wasi
        );
        assert_eq!(
            resolve_target(Some(Target::Browser), Some("program.wasm")),
            Target::Browser
        );
    }

    #[test]
    fn option_errors_are_the_flag_names() {
        assert_eq!(
            parse_args(vec!["program.f".into(), "--target".into()]),
            Err("--target needs a value".into())
        );
        assert_eq!(
            parse_args(vec!["program.f".into(), "-o".into()]),
            Err("--output needs a value".into())
        );
        assert_eq!(
            parse_args(vec!["program.f".into(), "--bogus".into()]),
            Err("unknown option: --bogus".into())
        );
        assert_eq!(parse_args(vec![]), Err("no input file given".into()));
        assert_eq!(
            parse_args(vec!["a.f".into(), "b.f".into(),]),
            Err("more than one input file given".into())
        );
    }

    #[test]
    fn target_and_opt_flags_parse() {
        assert_eq!(
            parse_args(vec![
                "program.f".into(),
                "--target".into(),
                "browser".into(),
                "--no-opt".into()
            ]),
            Ok(("program.f".into(), None, Target::Browser, false, false))
        );
    }

    #[test]
    fn split_requires_browser_target_after_extension_inference() {
        assert_eq!(
            parse_args(vec![
                "program.f".into(),
                "--target".into(),
                "browser".into(),
                "--split".into()
            ]),
            Ok(("program.f".into(), None, Target::Browser, true, true))
        );
        assert_eq!(
            parse_args(vec![
                "program.f".into(),
                "-o".into(),
                "program.js".into(),
                "--split".into()
            ]),
            Ok((
                "program.f".into(),
                Some("program.js".into()),
                Target::Browser,
                true,
                true
            ))
        );
        assert_eq!(
            parse_args(vec![
                "program.f".into(),
                "--target".into(),
                "wasi".into(),
                "--split".into()
            ]),
            Err("--split requires the browser target".into())
        );
    }

    #[test]
    fn split_wasm_path_uses_loader_stem_and_rejects_collision() {
        assert_eq!(
            split_wasm_path("dist/app.js"),
            Ok(("dist/app.wasm".into(), "app.wasm".into()))
        );
        assert_eq!(
            split_wasm_path("app.WASM"),
            Err("--split cannot use a .wasm loader path".into())
        );
        assert_eq!(
            split_wasm_path(std::path::MAIN_SEPARATOR_STR),
            Err("--split output path must include a filename".into())
        );
    }

    #[test]
    fn default_output_extension_follows_the_target() {
        assert_eq!(
            default_output_path("program.f", Target::Wasi),
            "program.wasm"
        );
        assert_eq!(
            default_output_path("program.f", Target::Browser),
            "program.js"
        );
    }
}
