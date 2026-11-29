use fdbg::{Debugger, StopReason};
use forth_core::Frontend;
use forth_core::errors::RunError;
use std::io::{BufRead, Write};
use std::process::ExitCode;

const USAGE: &str = "usage: fdbg [--no-prelude] <program.f>

Commands:
  step [n]                 execute n Forth IR instructions (default 1)
  continue                 run to a breakpoint or program end
  back [n]                 rewind n instructions (default 1)
  break <word>:<pc>        set a breakpoint, e.g. break (main):3
  break                    list breakpoints
  clear                    remove all breakpoints
  state                    show stacks and the next source instruction
  mem <address> [count]    inspect RAM bytes (default count 16, max 64)
  help                     show commands
  quit                     leave the debugger";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }

    let (path, prelude) = match parse_args(&args) {
        Ok(parsed) => parsed,
        Err(error) => {
            eprintln!("{error}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    let source = match std::fs::read_to_string(&path) {
        Ok(source) => source,
        Err(error) => {
            eprintln!("fdbg: couldn't read {path}: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut frontend = Frontend::new(prelude);
    let program = match frontend.compile_source(&source, &path) {
        Ok(program) => program,
        Err(error) => {
            eprintln!("compile error: {error}");
            return ExitCode::FAILURE;
        }
    };

    let mut debugger = Debugger::new(program);
    println!("fdbg — Forth IR debugger. Type `help` for commands.");
    show_state(&debugger);
    repl(&mut debugger)
}

fn parse_args(args: &[String]) -> Result<(String, bool), String> {
    let mut path = None;
    let mut prelude = true;
    for arg in args {
        match arg.as_str() {
            "--no-prelude" => prelude = false,
            other if other.starts_with('-') => return Err(format!("unknown option: {other}")),
            other => {
                if path.replace(other.to_string()).is_some() {
                    return Err("only one source file may be specified".into());
                }
            }
        }
    }
    Ok((path.ok_or("no source file given")?, prelude))
}

fn repl(debugger: &mut Debugger) -> ExitCode {
    let stdin = std::io::stdin();
    loop {
        print!("fdbg> ");
        if std::io::stdout().flush().is_err() {
            eprintln!("fdbg: failed to flush prompt");
            return ExitCode::FAILURE;
        }

        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => return ExitCode::SUCCESS,
            Ok(_) => {}
            Err(error) => {
                eprintln!("fdbg: couldn't read command: {error}");
                return ExitCode::FAILURE;
            }
        }
        let mut words = line.split_whitespace();
        let Some(command) = words.next() else {
            continue;
        };
        let args: Vec<_> = words.collect();
        match command {
            "help" | "h" => println!("{USAGE}"),
            "quit" | "q" | "exit" => return ExitCode::SUCCESS,
            "state" | "s?" => show_state(debugger),
            "step" | "s" => {
                let count = match parse_count(args.first().copied(), 1, "step count") {
                    Ok(count) => count,
                    Err(error) => {
                        println!("{error}");
                        continue;
                    }
                };
                for _ in 0..count {
                    match debugger.step() {
                        Ok(true) => {}
                        Ok(false) => {
                            println!("program finished");
                            break;
                        }
                        Err(error) => {
                            report_runtime_error(&error);
                            break;
                        }
                    }
                }
                debugger.flush();
                show_state(debugger);
            }
            "back" => {
                let count = match parse_count(args.first().copied(), 1, "back count") {
                    Ok(count) => count,
                    Err(error) => {
                        println!("{error}");
                        continue;
                    }
                };
                for _ in 0..count {
                    if let Err(error) = debugger.back() {
                        println!("{error}");
                        break;
                    }
                }
                debugger.flush();
                show_state(debugger);
            }
            "continue" | "c" | "run" => {
                match debugger.run_until_stop() {
                    Ok(StopReason::Finished) => println!("program finished"),
                    Ok(StopReason::Breakpoint) => println!("breakpoint hit"),
                    Err(error) => report_runtime_error(&error),
                }
                debugger.flush();
                show_state(debugger);
            }
            "break" => {
                if args.is_empty() {
                    list_breakpoints(debugger);
                } else if args.len() == 1 {
                    match parse_breakpoint(args[0], debugger) {
                        Ok((wid, pc)) => match debugger.set_breakpoint(wid, pc) {
                            Ok(()) => {
                                println!("breakpoint set at {}:{pc}", word_name(debugger, wid))
                            }
                            Err(error) => println!("{error}"),
                        },
                        Err(error) => println!("{error}"),
                    }
                } else {
                    println!("usage: break <word>:<instruction-index>");
                }
            }
            "clear" => {
                debugger.clear_breakpoints();
                println!("breakpoints cleared");
            }
            "mem" => inspect_memory(debugger, &args),
            other => println!("unknown command `{other}`; type `help`"),
        }
    }
}

fn parse_count(value: Option<&str>, default: usize, label: &str) -> Result<usize, String> {
    match value {
        None => Ok(default),
        Some(value) => {
            let count = value
                .parse::<usize>()
                .map_err(|_| format!("{label} must be a positive integer"))?;
            if count == 0 || count > 1_000_000 {
                Err(format!("{label} must be between 1 and 1000000"))
            } else {
                Ok(count)
            }
        }
    }
}

fn parse_breakpoint(spec: &str, debugger: &Debugger) -> Result<(u32, usize), String> {
    let (word, pc) = spec
        .rsplit_once(':')
        .ok_or("breakpoint must be written as <word>:<instruction-index>")?;
    let wid = debugger
        .word_id(word)
        .ok_or_else(|| format!("unknown word `{word}`"))?;
    let pc = pc
        .parse::<usize>()
        .map_err(|_| "instruction index must be a non-negative integer")?;
    Ok((wid, pc))
}

fn list_breakpoints(debugger: &Debugger) {
    let items: Vec<_> = debugger.breakpoints().collect();
    if items.is_empty() {
        println!("no breakpoints");
    } else {
        for (wid, pc) in items {
            println!("{}:{pc}", word_name(debugger, wid));
        }
    }
}

fn show_state(debugger: &Debugger) {
    if debugger.is_finished() {
        println!("finished");
        return;
    }
    let (wid, pc) = debugger.position();
    let word = word_name(debugger, wid);
    let source = debugger
        .source_position()
        .map(|(line, col, token)| format!("{line}:{col} `{token}`"))
        .unwrap_or_else(|| "no source location".into());
    match debugger.instruction() {
        Some(inst) => println!("{word}[{pc}] {source} => {inst:?}"),
        None => println!("{word}[{pc}] {source} => <end>"),
    }
    println!("data stack:   {:?}", debugger.data_stack());
    println!("return stack: {:?}", debugger.return_stack());
}

fn word_name(debugger: &Debugger, wid: u32) -> &str {
    debugger
        .program()
        .names
        .get(wid as usize)
        .map(String::as_str)
        .unwrap_or("<invalid-word>")
}

fn inspect_memory(debugger: &Debugger, args: &[&str]) {
    if args.is_empty() || args.len() > 2 {
        println!("usage: mem <address> [count]");
        return;
    }
    let address = match args[0].parse::<i64>() {
        Ok(address) if address >= 0 => address as usize,
        _ => {
            println!("address must be a non-negative integer");
            return;
        }
    };
    let count = match parse_count(args.get(1).copied(), 16, "byte count") {
        Ok(count) if count <= 64 => count,
        Ok(_) => {
            println!("byte count must not exceed 64");
            return;
        }
        Err(error) => {
            println!("{error}");
            return;
        }
    };
    let end = match address.checked_add(count) {
        Some(end) if end <= debugger.ram_len() as usize => end,
        _ => {
            println!("memory range is outside RAM");
            return;
        }
    };
    let bytes = &debugger.ram()[address..end];
    println!(
        "{address:#x}: {}",
        bytes
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
}

fn report_runtime_error(error: &RunError) {
    if let RunError::Exit(code) = error {
        println!("program exited with status {code}");
    } else {
        println!("{error}");
    }
}
