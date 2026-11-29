//! `fvm` — shared library for the `fc` / `frun` bytecode pair.

use forth_core::bytecode;
use forth_core::compile::Frontend;
use forth_core::errors::{CompileError, RunError};
use forth_core::optimize::optimize_program;
use forth_core::Program;

/// Compile `.f` source (with prelude, with optimizer) to `.fbc` bytes.
pub fn compile_to_bytecode(source: &str, filename: &str, opt: bool) -> Result<Vec<u8>, CompileError> {
    let mut fe = Frontend::new(true);
    let mut program = fe.compile_source(source, filename)?;
    if opt {
        optimize_program(&mut program);
    }
    Ok(bytecode::serialize(&program))
}

/// Validate and load `.fbc` bytes into a program.
pub fn load_bytecode(bytes: &[u8]) -> Result<Program, bytecode::FormatError> {
    bytecode::deserialize(bytes)
}

/// Run a loaded program with real stdio. Returns the process exit code
/// implied by the outcome.
pub fn run(program: &Program) -> i32 {
    let mut engine = forth_core::engine::Engine::new(program);
    match engine.run() {
        Ok(()) => 0,
        Err(RunError::Exit(code)) => code,
        Err(err) => {
            engine.flush();
            eprintln!("runtime error: {}", err.message());
            1
        }
    }
}
