//! Error types with the exact message texts that guarantee differential
//! parity across all six backends.

use std::fmt;

/// A compile-time (front-end) failure. Reported as
/// `compile error: <text>` on stderr with exit code 1.
#[derive(Debug, Clone)]
pub struct CompileError {
    pub text: String,
    /// 1-based line and column in the source file the error came from.
    pub line: u32,
    pub col: u32,
    /// Source name ("(prelude)" for the built-in prelude, or the file path).
    pub source: String,
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}:{}: {}",
            self.source,
            self.line,
            self.col,
            self.text
        )
    }
}

/// A runtime failure. `Exit` carries an explicit process exit code (used by
/// `BYE`). Every other variant prints `runtime error: <text>` to stderr and
/// exits with status 1 — with exactly the same text on every backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunError {
    DataStackUnderflow,
    DataStackOverflow,
    ReturnStackUnderflow,
    ReturnStackOverflow,
    DivisionByZero,
    MemoryOutOfBounds(i64),
    OutOfMemory,
    FfiUnsupported,
    /// Corrupted return stack (Ret popped a non-return-address). Only the
    /// software engines can detect this cheaply; native/JIT treat it as UB.
    InvalidReturn,
    /// `BYE` — clean, immediate exit with the given status.
    Exit(i32),
}

impl RunError {
    pub fn message(&self) -> String {
        match self {
            RunError::DataStackUnderflow => "data stack underflow".into(),
            RunError::DataStackOverflow => "data stack overflow".into(),
            RunError::ReturnStackUnderflow => "return stack underflow".into(),
            RunError::ReturnStackOverflow => "return stack overflow".into(),
            RunError::DivisionByZero => "division by zero".into(),
            RunError::MemoryOutOfBounds(addr) => {
                format!("memory access out of bounds (address {})", addr)
            }
            RunError::OutOfMemory => "out of memory".into(),
            RunError::FfiUnsupported => "ffi is not supported on this backend".into(),
            RunError::InvalidReturn => "invalid return address".into(),
            RunError::Exit(_) => String::new(),
        }
    }

    /// The process exit status this error maps to.
    pub fn exit_code(&self) -> i32 {
        match self {
            RunError::Exit(code) => *code,
            _ => 1,
        }
    }

    /// Print the error exactly like every backend does (except `Exit`,
    /// which prints nothing), and terminate.
    pub fn report_and_exit(&self) -> ! {
        match self {
            RunError::Exit(code) => std::process::exit(*code),
            _ => {
                eprintln!("runtime error: {}", self.message());
                std::process::exit(1);
            }
        }
    }
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RunError::Exit(_) => Ok(()),
            other => write!(f, "runtime error: {}", other.message()),
        }
    }
}

pub type CResult<T> = Result<T, CompileError>;
pub type RResult<T> = Result<T, RunError>;
