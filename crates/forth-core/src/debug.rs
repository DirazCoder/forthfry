//! Source-level debug info: token lists per word and a per-instruction map
//! back to the token (and its `line:col`) that produced it. `fdbg` runs on
//! the unoptimized program so these maps are exact.

use crate::lexer::Token;

#[derive(Debug, Clone, Default)]
pub struct WordDebug {
    /// The tokens consumed while compiling this word, in order.
    pub tokens: Vec<Token>,
    /// `src[inst_index]` = index into `tokens` of the token that emitted
    /// that instruction.
    pub src: Vec<u32>,
}
