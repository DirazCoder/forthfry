//! forth-core: the shared heart of the toolchain.
//!
//! Everything a backend needs lives here: the lexer, the dictionary, the
//! `IMMEDIATE`-capable compiler (front end), the flat stack IR, the opt-in
//! optimizer, the reference execution engine (used by `finterp`, `frun`
//! and `fdbg`), the C FFI, the standard `prelude.f`, and the `.fbc`
//! bytecode serialization.

pub mod bytecode;
pub mod compile;
pub mod debug;
pub mod engine;
pub mod errors;
pub mod ffi;
pub mod host;
pub mod ir;
pub mod lexer;
pub mod optimize;

pub use compile::{compile, compile_no_prelude, Frontend, FeedResult, PRELUDE};
pub use errors::{CompileError, RunError};
pub use ir::{Inst, Program, WordId};
