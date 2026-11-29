//! The front end: dictionary, `IMMEDIATE` evaluator, and compiler.
//!
//! Execution model (shared by file mode and the REPL):
//!
//! * The whole top level of a file compiles into one implicit word
//!   `(main)`, so `DO ... LOOP` / `IF ... THEN` work at top level.
//! * `:` opens a nested compilation context (contexts stack, so the top
//!   level resumes where it left off when `;` closes a word).
//! * `IMMEDIATE` words are stored as **token lists** and re-interpreted
//!   every time they execute during a compilation. Inside that replay,
//!   normal words *execute* on the compile-time (meta) stack, and
//!   `POSTPONE <name>` appends `<name>`'s compilation semantics to the
//!   definition under construction. That is what lets the entire control
//!   layer (`IF ELSE THEN BEGIN UNTIL WHILE REPEAT DO LOOP`) live in
//!   `prelude.f` as plain Forth, and what lets users define new syntax.
//! * `[ ... ]` switches the current compilation into the same meta
//!   interpretation for a stretch of source; `LITERAL` consumes from it.
//!
//! Defining words at the top level (`CONSTANT`, `ALLOT`) consume the
//! literal `Push` that was just appended to `(main)` (rolling it back), or
//! a value left on the meta stack by `[ ... ]`.

use crate::debug::WordDebug;
use crate::errors::{CompileError, CResult};
use crate::ir::{Inst, Program, WordId};
use crate::lexer::{parse_number, Lexer, Token};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// dictionary
// ---------------------------------------------------------------------------

/// Payload-less core ops. One per `Inst` variant without a payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreOp {
    Dup, Drop, Swap, Over, Rot, ToR, FromR, FetchR,
    Add, Sub, Mul, Div, Mod, And, Or, Xor, Shl, Shr,
    Eq, Lt, Gt, ZeroEq, Load64, Store64, Load8, Store8,
    Emit, Key, Bye, OpenFile, ReadFile, WriteFile, CloseFile,
    Alloc, Free, DlOpen, DlSym,
}

impl CoreOp {
    pub fn to_inst(self) -> Inst {
        use CoreOp::*;
        match self {
            Dup => Inst::Dup, Drop => Inst::Drop, Swap => Inst::Swap,
            Over => Inst::Over, Rot => Inst::Rot, ToR => Inst::ToR,
            FromR => Inst::FromR, FetchR => Inst::FetchR,
            Add => Inst::Add, Sub => Inst::Sub, Mul => Inst::Mul,
            Div => Inst::Div, Mod => Inst::Mod, And => Inst::And,
            Or => Inst::Or, Xor => Inst::Xor, Shl => Inst::Shl, Shr => Inst::Shr,
            Eq => Inst::Eq, Lt => Inst::Lt, Gt => Inst::Gt, ZeroEq => Inst::ZeroEq,
            Load64 => Inst::Load64, Store64 => Inst::Store64,
            Load8 => Inst::Load8, Store8 => Inst::Store8,
            Emit => Inst::Emit, Key => Inst::Key, Bye => Inst::Bye,
            OpenFile => Inst::OpenFile, ReadFile => Inst::ReadFile,
            WriteFile => Inst::WriteFile, CloseFile => Inst::CloseFile,
            Alloc => Inst::Alloc, Free => Inst::Free,
            DlOpen => Inst::DlOpen, DlSym => Inst::DlSym,
        }
    }

    pub fn from_name(name: &str) -> Option<CoreOp> {
        use CoreOp::*;
        Some(match name {
            "DUP" => Dup, "DROP" => Drop, "SWAP" => Swap, "OVER" => Over,
            "ROT" => Rot, ">R" => ToR, "R>" => FromR, "R@" => FetchR,
            "+" => Add, "-" => Sub, "*" => Mul, "/" => Div, "MOD" => Mod,
            "AND" => And, "OR" => Or, "XOR" => Xor,
            "LSHIFT" => Shl, "RSHIFT" => Shr,
            "=" => Eq, "<" => Lt, ">" => Gt, "0=" => ZeroEq,
            "@" => Load64, "!" => Store64, "C@" => Load8, "C!" => Store8,
            "EMIT" => Emit, "KEY" => Key, "BYE" => Bye,
            "OPEN-FILE" => OpenFile, "READ-FILE" => ReadFile,
            "WRITE-FILE" => WriteFile, "CLOSE-FILE" => CloseFile,
            "ALLOC" => Alloc, "FREE" => Free,
            "DL-OPEN" => DlOpen, "DL-SYM" => DlSym,
            _ => return None,
        })
    }
}

/// Rust-native compile words (immediate by nature). Looked up through the
/// dictionary by name, so users can shadow them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Native {
    Colon, Semicolon, Immediate, Variable, Constant, Create, Allot,
    Comment, SStr, DStr, LBracket, RBracket, Postpone, Literal, Here,
    BranchC, ZeroBranchC, FwdResolve, BackResolve, Recurse, Exit, FfiCall,
}

#[derive(Debug, Clone)]
pub struct Word {
    pub name: String,
    pub kind: WordKind,
    pub immediate: bool,
}

#[derive(Debug, Clone)]
pub enum WordKind {
    Core(CoreOp),
    Native(Native),
    /// User-defined word. `toks` is the source token list (replayed when
    /// the word is immediate); `prog_id` indexes `program_words`.
    Colon { toks: Vec<BodyTok>, prog_id: WordId },
    /// `VARIABLE` / `CREATE`: pushes a data-section address.
    Data(u64),
    Constant(i64),
}

/// A token inside a word body. `SStr`/`DStr` capture the compile-time
/// effect of `S"` / `."` so replaying appends the same pushes (string
/// bytes reused, not duplicated in the data section).
#[derive(Debug, Clone)]
pub enum BodyTok {
    Tok(Token),
    SStr { tok: Token, addr: u64, len: u64 },
    DStr { tok: Token, addr: u64, len: u64 },
}

impl BodyTok {
    pub fn token(&self) -> &Token {
        match self {
            BodyTok::Tok(t) => t,
            BodyTok::SStr { tok, .. } | BodyTok::DStr { tok, .. } => tok,
        }
    }
}

// ---------------------------------------------------------------------------
// streams
// ---------------------------------------------------------------------------

/// Where tokens come from: the live lexer (file/REPL/prelude) or the
/// stored body of an immediate word being replayed.
enum Stream<'a> {
    Lexer(&'a mut Lexer),
    Body { toks: Vec<BodyTok>, pos: usize },
}

impl<'a> Stream<'a> {
    fn next(&mut self) -> Option<BodyTok> {
        match self {
            Stream::Lexer(lx) => lx.next_token().map(BodyTok::Tok),
            Stream::Body { toks, pos } => {
                let t = toks.get(*pos).cloned();
                if t.is_some() {
                    *pos += 1;
                }
                t
            }
        }
    }

    fn raw_to_delim(&mut self, delim: char) -> Option<(String, u32, u32)> {
        match self {
            Stream::Lexer(lx) => lx.next_raw(delim),
            Stream::Body { .. } => None,
        }
    }
}

// ---------------------------------------------------------------------------
// compilation context
// ---------------------------------------------------------------------------

struct CompCtx {
    name: String,
    prog_id: WordId,
    dict_id: Option<u32>,
    body: Vec<Inst>,
    toks: Vec<BodyTok>,
    src: Vec<u32>,
    bracket: bool,
    /// meta stack depth at `:` — must be restored at `;`.
    meta_base: usize,
}

/// How a line of REPL input ended.
#[derive(Debug, PartialEq, Eq)]
pub enum FeedResult {
    Empty,
    /// The line is balanced; `snapshot()` then run then `reset_scratch()`.
    Compiled,
    /// A `:` definition is still open; feed the next line.
    DefOpen,
}

pub struct Frontend {
    pub dict_words: Vec<Word>,
    map: HashMap<String, u32>,
    pub program_words: Vec<Vec<Inst>>,
    pub program_debug: Vec<WordDebug>,
    pub program_names: Vec<String>,
    pub data: Vec<u8>,
    comps: Vec<CompCtx>,
    /// Compile-time data stack (shared by `[ ]` and immediate replay).
    meta: Vec<i64>,
    /// Compile-time return stack for the mini-interpreter.
    meta_r: Vec<i64>,
    last_defined: Option<u32>,
    /// Index into the current context's `toks` of the most recent live
    /// token — instructions appended during replay attribute to it.
    cur_tok: u32,
    replay_depth: u32,
}

pub const PRELUDE: &str = include_str!("../prelude/prelude.f");

fn cerr<T>(text: impl Into<String>, tok: &Token, source: &str) -> CResult<T> {
    Err(CompileError {
        text: text.into(),
        line: tok.line,
        col: tok.col,
        source: source.to_string(),
    })
}

fn cerr_at<T>(text: impl Into<String>, source: &str) -> CResult<T> {
    Err(CompileError { text: text.into(), line: 1, col: 1, source: source.to_string() })
}

const META_RETURN_CAP: usize = 4096;
const REPLAY_DEPTH_CAP: u32 = 64;
pub const MAX_FFI_ARGS: u32 = 8;

impl Frontend {
    pub fn new(with_prelude: bool) -> Frontend {
        let mut fe = Frontend {
            dict_words: Vec::new(),
            map: HashMap::new(),
            program_words: Vec::new(),
            program_debug: Vec::new(),
            program_names: Vec::new(),
            data: Vec::new(),
            comps: Vec::new(),
            meta: Vec::new(),
            meta_r: Vec::new(),
            last_defined: None,
            cur_tok: 0,
            replay_depth: 0,
        };
        fe.install_builtins();
        fe.open_comp("(main)", None);
        if with_prelude {
            fe.compile_source(PRELUDE, "(prelude)")
                .expect("built-in prelude must compile");
        }
        fe
    }

    fn install_builtins(&mut self) {
        let cores = [
            "DUP", "DROP", "SWAP", "OVER", "ROT", ">R", "R>", "R@",
            "+", "-", "*", "/", "MOD", "AND", "OR", "XOR", "LSHIFT", "RSHIFT",
            "=", "<", ">", "0=", "@", "!", "C@", "C!",
            "EMIT", "KEY", "BYE",
            "OPEN-FILE", "READ-FILE", "WRITE-FILE", "CLOSE-FILE",
            "ALLOC", "FREE", "DL-OPEN", "DL-SYM",
        ];
        for name in cores {
            let op = CoreOp::from_name(name).unwrap();
            self.define(name, WordKind::Core(op));
        }
        let natives: &[(&str, Native)] = &[
            (":", Native::Colon), (";", Native::Semicolon),
            ("IMMEDIATE", Native::Immediate),
            ("VARIABLE", Native::Variable), ("CONSTANT", Native::Constant),
            ("CREATE", Native::Create), ("ALLOT", Native::Allot),
            ("(", Native::Comment),
            ("S\"", Native::SStr), (".\"", Native::DStr),
            ("[", Native::LBracket), ("]", Native::RBracket),
            ("POSTPONE", Native::Postpone), ("LITERAL", Native::Literal),
            ("HERE", Native::Here),
            ("BRANCH,", Native::BranchC), ("0BRANCH,", Native::ZeroBranchC),
            (">RESOLVE", Native::FwdResolve), ("<RESOLVE", Native::BackResolve),
            ("RECURSE", Native::Recurse), ("EXIT", Native::Exit),
            ("FFI-CALL", Native::FfiCall),
        ];
        for (name, nat) in natives {
            self.define(name, WordKind::Native(*nat));
        }
    }

    fn define(&mut self, name: &str, kind: WordKind) -> u32 {
        let id = self.dict_words.len() as u32;
        self.dict_words.push(Word { name: name.to_string(), kind, immediate: false });
        self.map.insert(name.to_lowercase(), id);
        id
    }

    fn lookup(&self, name: &str) -> Option<u32> {
        self.map.get(&name.to_lowercase()).copied()
    }

    fn cur(&mut self) -> &mut CompCtx {
        self.comps.last_mut().expect("always at least the main context")
    }

    fn open_comp(&mut self, name: &str, dict_id: Option<u32>) {
        let prog_id = self.program_words.len() as u32;
        self.program_words.push(Vec::new());
        self.program_debug.push(WordDebug::default());
        self.program_names.push(name.to_string());
        self.comps.push(CompCtx {
            name: name.to_string(),
            prog_id,
            dict_id,
            body: Vec::new(),
            toks: Vec::new(),
            src: Vec::new(),
            bracket: false,
            meta_base: self.meta.len(),
        });
    }

    fn append_inst(&mut self, inst: Inst) {
        let cur_tok = self.cur_tok;
        let c = self.cur();
        c.body.push(inst);
        c.src.push(cur_tok);
    }

    fn data_align(&mut self) {
        while self.data.len() % 8 != 0 {
            self.data.push(0);
        }
    }

    // -- program assembly ---------------------------------------------------

    /// Finish the current main body (append `Ret`) and snapshot the whole
    /// program for execution. The main body is left empty afterwards.
    pub fn snapshot(&mut self) -> Program {
        let entry = self.cur().prog_id;
        let mut body = std::mem::take(&mut self.cur().body);
        let mut src = std::mem::take(&mut self.cur().src);
        body.push(Inst::Ret);
        src.push(self.cur_tok);
        self.program_words[entry as usize] = body;
        self.program_debug[entry as usize] = WordDebug {
            tokens: self.cur().toks.iter().map(|b| b.token().clone()).collect(),
            src,
        };
        self.meta.clear();
        self.meta_r.clear();
        Program {
            words: self.program_words.clone(),
            names: self.program_names.clone(),
            data: self.data.clone(),
            debug: self.program_debug.clone(),
            entry,
        }
    }

    /// REPL: discard the scratch main body, keep definitions and data.
    pub fn reset_scratch(&mut self) {
        let c = self.cur();
        c.body.clear();
        c.src.clear();
        c.toks.clear();
        c.bracket = false;
    }

    /// REPL: after a compile error inside an open `:` definition, throw the
    /// incomplete definition away and return to the top level.
    pub fn abandon_definition(&mut self) {
        while self.comps.len() > 1 {
            self.comps.pop();
        }
        self.reset_scratch();
        self.meta.clear();
        self.meta_r.clear();
    }

    /// One-shot compile: source -> finished Program (prelude already loaded
    /// in `new`).
    pub fn compile_source(&mut self, source: &str, src_name: &str) -> CResult<Program> {
        let mut lx = Lexer::new(source);
        let mut stream = Stream::Lexer(&mut lx);
        self.run_stream(&mut stream, src_name)?;
        self.finish_top(src_name)?;
        Ok(self.snapshot())
    }

    fn finish_top(&mut self, src_name: &str) -> CResult<()> {
        if self.comps.len() != 1 {
            let name = self.cur().name.clone();
            return cerr_at(
                format!("unterminated definition of '{}' (missing ;) at end of input", name),
                src_name,
            );
        }
        if self.cur().bracket {
            return cerr_at("missing ] before end of input", src_name);
        }
        if !self.meta.is_empty() {
            return cerr_at("unbalanced compile-time stack at end of input", src_name);
        }
        Ok(())
    }

    /// REPL: feed one line.
    pub fn feed_line(&mut self, line: &str) -> CResult<FeedResult> {
        let mut lx = Lexer::new(line);
        let mut stream = Stream::Lexer(&mut lx);
        let saw_any = self.run_stream(&mut stream, "(repl)")?;
        if self.comps.len() > 1 {
            return Ok(FeedResult::DefOpen);
        }
        if self.cur().bracket {
            return cerr_at("missing ] at end of line", "(repl)");
        }
        if !self.meta.is_empty() {
            return cerr_at("unbalanced compile-time stack at end of line", "(repl)");
        }
        Ok(if saw_any { FeedResult::Compiled } else { FeedResult::Empty })
    }

    // -- live token loop -----------------------------------------------------

    /// Process live tokens until exhaustion. Returns whether any token was
    /// seen. Each token is recorded into the current compilation's token
    /// list (for debug info and immediate-word replay).
    fn run_stream(&mut self, stream: &mut Stream, src_name: &str) -> CResult<bool> {
        let mut saw_any = false;
        while let Some(btok) = stream.next() {
            saw_any = true;
            let tok = btok.token().clone();
            let text = tok.text.clone();
            let idx = {
                let c = self.cur();
                c.toks.push(btok);
                (c.toks.len() - 1) as u32
            };
            self.cur_tok = idx;
            self.process_token(&tok, &text, stream, src_name)?;
        }
        Ok(saw_any)
    }

    fn process_token(
        &mut self,
        tok: &Token,
        text: &str,
        stream: &mut Stream,
        src_name: &str,
    ) -> CResult<()> {
        if let Some(n) = parse_number(text) {
            if self.cur().bracket {
                self.meta.push(n);
            } else {
                self.append_inst(Inst::Push(n));
            }
            return Ok(());
        }
        let wid = match self.lookup(text) {
            Some(w) => w,
            None => return cerr(format!("undefined word '{}'", text), tok, src_name),
        };
        let (immediate, kind) = {
            let w = &self.dict_words[wid as usize];
            (w.immediate, w.kind.clone())
        };
        match kind {
            WordKind::Core(op) => {
                if self.cur().bracket {
                    self.meta_core_op(op, tok, src_name)?;
                } else {
                    self.append_inst(op.to_inst());
                }
            }
            WordKind::Native(nat) => {
                self.run_native(nat, tok, stream, src_name, true)?;
            }
            WordKind::Data(addr) => {
                if self.cur().bracket {
                    self.meta.push(addr as i64);
                } else {
                    self.append_inst(Inst::Push(addr as i64));
                }
            }
            WordKind::Constant(v) => {
                if self.cur().bracket {
                    self.meta.push(v);
                } else {
                    self.append_inst(Inst::Push(v));
                }
            }
            WordKind::Colon { prog_id, .. } => {
                if immediate {
                    if self.cur().bracket {
                        return cerr(
                            format!("compile-only word '{}' inside [ ]", text),
                            tok, src_name,
                        );
                    }
                    let toks = match &self.dict_words[wid as usize].kind {
                        WordKind::Colon { toks, .. } => toks.clone(),
                        _ => unreachable!(),
                    };
                    self.replay(toks, src_name)?;
                } else if self.cur().bracket {
                    self.exec_on_meta(prog_id, tok, src_name)?;
                } else {
                    self.append_inst(Inst::Call(prog_id));
                }
            }
        }
        Ok(())
    }

    /// Interpret an immediate word's token list against the compilation
    /// currently in progress. Normal words execute on the meta stack;
    /// compile words act on the current compilation; `POSTPONE` appends.
    fn replay(&mut self, toks: Vec<BodyTok>, src_name: &str) -> CResult<()> {
        if self.replay_depth >= REPLAY_DEPTH_CAP {
            return cerr_at("immediate word nesting too deep (recursive macro?)", src_name);
        }
        self.replay_depth += 1;
        let mut stream = Stream::Body { toks, pos: 0 };
        let result = (|| {
            while let Some(btok) = stream.next() {
                let tok = btok.token().clone();
                let text = tok.text.clone();
                match btok {
                    BodyTok::SStr { addr, len, .. } => {
                        self.append_inst(Inst::Push(addr as i64));
                        self.append_inst(Inst::Push(len as i64));
                    }
                    BodyTok::DStr { addr, len, .. } => {
                        let prog_id = self.type_prog_id(&tok, src_name)?;
                        self.append_inst(Inst::Push(addr as i64));
                        self.append_inst(Inst::Push(len as i64));
                        self.append_inst(Inst::Call(prog_id));
                    }
                    BodyTok::Tok(_) => {
                        self.process_replay_token(&tok, &text, &mut stream, src_name)?;
                    }
                }
            }
            Ok(())
        })();
        self.replay_depth -= 1;
        result
    }

    fn process_replay_token(
        &mut self,
        tok: &Token,
        text: &str,
        stream: &mut Stream,
        src_name: &str,
    ) -> CResult<()> {
        if let Some(n) = parse_number(text) {
            self.meta.push(n);
            return Ok(());
        }
        let wid = match self.lookup(text) {
            Some(w) => w,
            None => return cerr(format!("undefined word '{}'", text), tok, src_name),
        };
        let (immediate, kind) = {
            let w = &self.dict_words[wid as usize];
            (w.immediate, w.kind.clone())
        };
        match kind {
            WordKind::Core(op) => self.meta_core_op(op, tok, src_name),
            WordKind::Native(nat) => self.run_native(nat, tok, stream, src_name, false),
            WordKind::Data(addr) => {
                self.meta.push(addr as i64);
                Ok(())
            }
            WordKind::Constant(v) => {
                self.meta.push(v);
                Ok(())
            }
            WordKind::Colon { prog_id, .. } => {
                if immediate {
                    let toks = match &self.dict_words[wid as usize].kind {
                        WordKind::Colon { toks, .. } => toks.clone(),
                        _ => unreachable!(),
                    };
                    self.replay(toks, src_name)
                } else {
                    // Normal word referenced (without POSTPONE) inside an
                    // immediate word: execute it now on the meta stack.
                    self.exec_on_meta(prog_id, tok, src_name)
                }
            }
        }
    }

    // -- native compile words -------------------------------------------------

    fn require_top_level(&self, name: &str, tok: &Token, src: &str) -> CResult<()> {
        if self.comps.len() != 1 {
            cerr(format!("{} is only allowed at top level", name), tok, src)
        } else {
            Ok(())
        }
    }

    fn parse_name(&mut self, stream: &mut Stream, tok: &Token, src: &str, what: &str) -> CResult<String> {
        let btok = match stream.next() {
            Some(b) => b,
            None => return cerr(format!("missing name after {}", what), tok, src),
        };
        let text = btok.token().text.clone();
        if parse_number(&text).is_some() {
            return cerr(format!("word name must not be a number: '{}'", text), tok, src);
        }
        Ok(text)
    }

    /// Value for `CONSTANT` / `ALLOT`: prefer a `[ ... ]` meta value,
    /// otherwise roll back the literal `Push` just appended to `(main)`.
    fn consume_literal(&mut self, who: &str, tok: &Token, src: &str) -> CResult<i64> {
        if let Some(v) = self.meta.pop() {
            return Ok(v);
        }
        let c = self.cur();
        if let Some(&Inst::Push(v)) = c.body.last() {
            c.body.pop();
            c.src.pop();
            Ok(v)
        } else {
            cerr(format!("{} needs a literal (or a [ ... ] value) on the stack", who), tok, src)
        }
    }

    fn type_prog_id(&mut self, tok: &Token, src: &str) -> CResult<WordId> {
        match self.lookup("TYPE") {
            Some(w) => match &self.dict_words[w as usize].kind {
                WordKind::Colon { prog_id, .. } => Ok(*prog_id),
                _ => cerr(".\" requires TYPE to be a colon word", tok, src),
            },
            None => cerr(".\" requires TYPE (prelude not loaded?)", tok, src),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn run_native(
        &mut self,
        nat: Native,
        tok: &Token,
        stream: &mut Stream,
        src_name: &str,
        live: bool,
    ) -> CResult<()> {
        match nat {
            Native::Colon => {
                if !live {
                    return cerr("nested : inside an immediate word", tok, src_name);
                }
                if self.comps.len() > 1 {
                    return cerr("nested : (close the current definition first)", tok, src_name);
                }
                if self.cur().bracket {
                    return cerr(": inside [ ] is not supported", tok, src_name);
                }
                let name = self.parse_name(stream, tok, src_name, ":")?;
                let dict_id = self.define(
                    &name,
                    WordKind::Colon { toks: Vec::new(), prog_id: 0 },
                );
                // open_comp allocates the single program slot for this word.
                self.open_comp(&name, Some(dict_id));
                let prog_id = self.comps[self.comps.len() - 1].prog_id;
                if let WordKind::Colon { prog_id: p, .. } = &mut self.dict_words[dict_id as usize].kind {
                    *p = prog_id;
                }
            }
            Native::Semicolon => {
                if !live {
                    return cerr("; inside an immediate word", tok, src_name);
                }
                if self.comps.len() == 1 {
                    return cerr("; with no definition in progress", tok, src_name);
                }
                let mut ctx = self.comps.pop().unwrap();
                // The trailing `;` token was recorded into the definition's
                // token list; it must not be replayed later.
                if matches!(ctx.toks.last(), Some(BodyTok::Tok(t)) if t.text == ";") {
                    ctx.toks.pop();
                }
                if self.meta.len() != ctx.meta_base {
                    self.comps.push(ctx);
                    return cerr(
                        "unbalanced control structure at end of definition (missing THEN/LOOP/etc?)",
                        tok, src_name,
                    );
                }
                // Attribute the implicit Ret to the last surviving token.
                ctx.body.push(Inst::Ret);
                ctx.src.push(ctx.toks.len().saturating_sub(1) as u32);
                let dict_id = ctx.dict_id.unwrap();
                let prog_id = ctx.prog_id;
                self.program_words[prog_id as usize] = ctx.body;
                self.program_debug[prog_id as usize] = WordDebug {
                    tokens: ctx.toks.iter().map(|b| b.token().clone()).collect(),
                    src: ctx.src,
                };
                if let WordKind::Colon { toks, .. } = &mut self.dict_words[dict_id as usize].kind {
                    *toks = ctx.toks;
                }
                self.last_defined = Some(dict_id);
            }
            Native::Immediate => {
                let id = self
                    .last_defined
                    .ok_or_else(|| CompileError {
                        text: "IMMEDIATE must follow a ; definition".into(),
                        line: tok.line, col: tok.col, source: src_name.to_string(),
                    })?;
                let is_colon = matches!(self.dict_words[id as usize].kind, WordKind::Colon { .. });
                if !is_colon {
                    return cerr("IMMEDIATE must follow a colon definition", tok, src_name);
                }
                self.dict_words[id as usize].immediate = true;
            }
            Native::Variable => {
                self.require_top_level("VARIABLE", tok, src_name)?;
                let name = self.parse_name(stream, tok, src_name, "VARIABLE")?;
                self.data_align();
                let addr = self.data.len() as u64;
                self.data.extend_from_slice(&[0u8; 8]);
                self.define(&name, WordKind::Data(addr));
            }
            Native::Create => {
                self.require_top_level("CREATE", tok, src_name)?;
                let name = self.parse_name(stream, tok, src_name, "CREATE")?;
                self.data_align();
                let addr = self.data.len() as u64;
                self.define(&name, WordKind::Data(addr));
            }
            Native::Constant => {
                self.require_top_level("CONSTANT", tok, src_name)?;
                let name = self.parse_name(stream, tok, src_name, "CONSTANT")?;
                let value = self.consume_literal("CONSTANT", tok, src_name)?;
                self.define(&name, WordKind::Constant(value));
            }
            Native::Allot => {
                self.require_top_level("ALLOT", tok, src_name)?;
                let n = self.consume_literal("ALLOT", tok, src_name)?;
                if n < 0 {
                    return cerr("ALLOT size must be >= 0", tok, src_name);
                }
                let new_len = self.data.len() as u64 + n as u64;
                if new_len > crate::ir::limits::RAM_MAX {
                    return cerr("data section exceeds 1 GiB", tok, src_name);
                }
                self.data.resize(new_len as usize, 0);
            }
            Native::Comment => {
                if live {
                    match stream.raw_to_delim(')') {
                        Some(_) => Ok(()),
                        None => cerr("unterminated comment (missing ))", tok, src_name),
                    }?;
                }
                // In replay, comments were already stripped at record time;
                // a stray one here is a no-op.
            }
            Native::SStr => {
                let (s, _line, _col) = match stream.raw_to_delim('"') {
                    Some(x) => x,
                    None => return cerr("unterminated string (missing \")", tok, src_name),
                };
                self.data_align();
                let addr = self.data.len() as u64;
                self.data.extend_from_slice(s.as_bytes());
                let len = s.len() as u64;
                // Replace the plain `S"` token in the recorded list so
                // replay appends the same pushes.
                if live {
                    let c = self.cur();
                    if let Some(BodyTok::Tok(t)) = c.toks.last() {
                        if t.text == "S\"" {
                            c.toks.pop();
                            c.toks.push(BodyTok::SStr { tok: tok.clone(), addr, len });
                        }
                    }
                }
                if self.cur().bracket {
                    self.meta.push(addr as i64);
                    self.meta.push(len as i64);
                } else {
                    self.append_inst(Inst::Push(addr as i64));
                    self.append_inst(Inst::Push(len as i64));
                }
            }
            Native::DStr => {
                let (s, _line, _col) = match stream.raw_to_delim('"') {
                    Some(x) => x,
                    None => return cerr("unterminated string (missing \")", tok, src_name),
                };
                self.data_align();
                let addr = self.data.len() as u64;
                self.data.extend_from_slice(s.as_bytes());
                let len = s.len() as u64;
                if live {
                    let c = self.cur();
                    if let Some(BodyTok::Tok(t)) = c.toks.last() {
                        if t.text == ".\"" {
                            c.toks.pop();
                            c.toks.push(BodyTok::DStr { tok: tok.clone(), addr, len });
                        }
                    }
                }
                if self.cur().bracket {
                    // Interpret mode: print immediately (classic behavior).
                    use std::io::Write;
                    let mut out = std::io::stdout();
                    let _ = out.write_all(s.as_bytes());
                    let _ = out.flush();
                } else {
                    let prog_id = self.type_prog_id(tok, src_name)?;
                    self.append_inst(Inst::Push(addr as i64));
                    self.append_inst(Inst::Push(len as i64));
                    self.append_inst(Inst::Call(prog_id));
                }
            }
            Native::LBracket | Native::RBracket => {
                if live {
                    let c = self.cur();
                    c.bracket = nat == Native::LBracket;
                }
                // no-op during replay (already meta mode)
            }
            Native::Postpone => {
                let btok = match stream.next() {
                    Some(b) => b,
                    None => return cerr("POSTPONE needs a word name", tok, src_name),
                };
                let name_tok = btok.token().clone();
                let text = name_tok.text.clone();
                if matches!(btok, BodyTok::SStr { .. } | BodyTok::DStr { .. }) {
                    return cerr("cannot POSTPONE a string literal", tok, src_name);
                }
                // Numbers: POSTPONE 1 compiles a literal push.
                if let Some(n) = parse_number(&text) {
                    if live {
                        self.cur().toks.push(btok);
                    }
                    self.append_inst(Inst::Push(n));
                    return Ok(());
                }
                // Record the consumed name token so an immediate word's
                // body replay sees `POSTPONE <name>` as a unit.
                if live {
                    self.cur().toks.push(btok);
                }
                let wid = match self.lookup(&text) {
                    Some(w) => w,
                    None => return cerr(format!("undefined word '{}'", text), tok, src_name),
                };
                let (immediate, kind) = {
                    let w = &self.dict_words[wid as usize];
                    (w.immediate, w.kind.clone())
                };
                match kind {
                    WordKind::Core(op) => self.append_inst(op.to_inst()),
                    WordKind::Data(addr) => self.append_inst(Inst::Push(addr as i64)),
                    WordKind::Constant(v) => self.append_inst(Inst::Push(v)),
                    WordKind::Colon { prog_id, .. } if !immediate => {
                        self.append_inst(Inst::Call(prog_id))
                    }
                    WordKind::Colon { toks, .. } => {
                        // POSTPONE of an immediate word: when replaying,
                        // execute it now. In live compilation this whole
                        // construct is deferred to the word's token replay,
                        // so there is nothing to append.
                        if !live {
                            self.replay(toks.clone(), src_name)?;
                        }
                    }
                    WordKind::Native(n2) => {
                        // Same deferral rule: meaningful only during
                        // replay of an immediate word's body.
                        if !live {
                            self.run_native(n2, &name_tok, stream, src_name, false)?;
                        }
                    }
                }
            }
            Native::Literal => {
                let v = self.meta.pop();
                let v = match v {
                    Some(v) => v,
                    None => return cerr("LITERAL needs a compile-time value on the stack", tok, src_name),
                };
                self.append_inst(Inst::Push(v));
            }
            Native::Here => {
                let n = self.cur().body.len() as i64;
                self.meta.push(n);
            }
            Native::BranchC | Native::ZeroBranchC => {
                let inst = if nat == Native::BranchC { Inst::Branch(0) } else { Inst::ZeroBranch(0) };
                self.append_inst(inst);
                let slot = (self.cur().body.len() - 1) as i64;
                self.meta.push(slot);
            }
            Native::FwdResolve => {
                let slot = self.meta.pop();
                let slot = match slot {
                    Some(s) => s,
                    None => return cerr(">RESOLVE needs a slot on the stack", tok, src_name),
                };
                let target = self.cur().body.len() as i64;
                self.patch_branch(slot, target, tok, src_name)?;
            }
            Native::BackResolve => {
                let dest = self.meta.pop();
                let slot = self.meta.pop();
                let (dest, slot) = match (dest, slot) {
                    (Some(d), Some(s)) => (d, s),
                    _ => return cerr("<RESOLVE needs ( slot dest ) on the stack", tok, src_name),
                };
                self.patch_branch(slot, dest, tok, src_name)?;
            }
            Native::Recurse => {
                if self.comps.len() == 1 {
                    return cerr("RECURSE outside a definition", tok, src_name);
                }
                let prog_id = self.cur().prog_id;
                self.append_inst(Inst::Call(prog_id));
            }
            Native::Exit => self.append_inst(Inst::Ret),
            Native::FfiCall => {
                let btok = match stream.next() {
                    Some(b) => b,
                    None => return cerr("FFI-CALL needs an argument count", tok, src_name),
                };
                let text = btok.token().text.clone();
                let n = match parse_number(&text) {
                    Some(n) if (0..=MAX_FFI_ARGS as i64).contains(&n) => n as u32,
                    _ => {
                        return cerr(
                            format!("FFI-CALL needs an argument count 0..={}", MAX_FFI_ARGS),
                            tok, src_name,
                        )
                    }
                };
                if live {
                    self.cur().toks.push(btok);
                }
                self.append_inst(Inst::FfiCall(n as u16));
            }
        }
        Ok(())
    }

    fn patch_branch(&mut self, slot: i64, target: i64, tok: &Token, src: &str) -> CResult<()> {
        let c = self.cur();
        let idx = slot as usize;
        if idx >= c.body.len() {
            return cerr("resolve slot out of range", tok, src);
        }
        let off = (target - slot - 1) as i32;
        match c.body[idx] {
            Inst::Branch(_) => c.body[idx] = Inst::Branch(off),
            Inst::ZeroBranch(_) => c.body[idx] = Inst::ZeroBranch(off),
            _ => return cerr("slot does not hold a branch", tok, src),
        }
        Ok(())
    }

    // -- compile-time evaluation ----------------------------------------------

    /// Execute one core op on the meta stacks.
    fn meta_core_op(&mut self, op: CoreOp, tok: &Token, src: &str) -> CResult<()> {
        macro_rules! pop {
            () => {
                match self.meta.pop() {
                    Some(v) => v,
                    None => return cerr("data stack underflow during compilation", tok, src),
                }
            };
        }
        macro_rules! push {
            ($v:expr) => {{
                let v: i64 = $v;
                self.meta.push(v);
            }};
        }
        use CoreOp::*;
        match op {
            Dup => { let a = pop!(); push!(a); push!(a); }
            Drop => { pop!(); }
            Swap => { let b = pop!(); let a = pop!(); push!(b); push!(a); }
            Over => { let b = pop!(); let a = pop!(); push!(a); push!(b); push!(a); }
            Rot => { let c = pop!(); let b = pop!(); let a = pop!(); push!(b); push!(c); push!(a); }
            ToR => { let v = pop!(); if self.meta_r.len() >= META_RETURN_CAP { return cerr("compile-time return stack overflow", tok, src); } self.meta_r.push(v); }
            FromR => { let v = self.meta_r.pop().ok_or_else(|| CompileError { text: "return stack underflow during compilation".into(), line: tok.line, col: tok.col, source: src.to_string() })?; push!(v); }
            FetchR => { let v = *self.meta_r.last().ok_or_else(|| CompileError { text: "return stack underflow during compilation".into(), line: tok.line, col: tok.col, source: src.to_string() })?; push!(v); }
            Add => { let b = pop!(); let a = pop!(); push!(a.wrapping_add(b)); }
            Sub => { let b = pop!(); let a = pop!(); push!(a.wrapping_sub(b)); }
            Mul => { let b = pop!(); let a = pop!(); push!(a.wrapping_mul(b)); }
            Div => { let b = pop!(); let a = pop!(); if b == 0 { return cerr("division by zero", tok, src); } push!(a.wrapping_div(b)); }
            Mod => { let b = pop!(); let a = pop!(); if b == 0 { return cerr("division by zero", tok, src); } push!(a.wrapping_rem(b)); }
            And => { let b = pop!(); let a = pop!(); push!(a & b); }
            Or => { let b = pop!(); let a = pop!(); push!(a | b); }
            Xor => { let b = pop!(); let a = pop!(); push!(a ^ b); }
            Shl => { let b = pop!(); let a = pop!(); push!(a.wrapping_shl(b as u32)); }
            Shr => { let b = pop!(); let a = pop!(); push!(((a as u64).wrapping_shr(b as u32)) as i64); }
            Eq => { let b = pop!(); let a = pop!(); push!(if a == b { -1 } else { 0 }); }
            Lt => { let b = pop!(); let a = pop!(); push!(if a < b { -1 } else { 0 }); }
            Gt => { let b = pop!(); let a = pop!(); push!(if a > b { -1 } else { 0 }); }
            ZeroEq => { let a = pop!(); push!(if a == 0 { -1 } else { 0 }); }
            Load64 | Load8 | Store64 | Store8 => {
                // Compile-time memory ops touch the data section image.
                match op {
                    Load64 => {
                        let addr = pop!();
                        let v = self.meta_load(addr, 8, tok, src)?;
                        push!(v);
                    }
                    Load8 => {
                        let addr = pop!();
                        let v = self.meta_load(addr, 1, tok, src)?;
                        push!(v);
                    }
                    Store64 => {
                        let addr = pop!();
                        let v = pop!();
                        self.meta_store(addr, 8, v, tok, src)?;
                    }
                    Store8 => {
                        let addr = pop!();
                        let v = pop!();
                        self.meta_store(addr, 1, v, tok, src)?;
                    }
                    _ => unreachable!(),
                }
            }
            Emit | Key | Bye | OpenFile | ReadFile | WriteFile | CloseFile
            | Alloc | Free | DlOpen | DlSym => {
                return cerr("cannot perform I/O or FFI during compilation", tok, src);
            }
        }
        Ok(())
    }

    fn meta_load(&self, addr: i64, size: u64, tok: &Token, src: &str) -> CResult<i64> {
        if addr < 0 || (addr as u64) + size > self.data.len() as u64 {
            return cerr(
                format!("compile-time memory access out of bounds (address {})", addr),
                tok, src,
            );
        }
        let a = addr as usize;
        let bytes = &self.data[a..a + size as usize];
        let mut v: u64 = 0;
        for (i, b) in bytes.iter().enumerate() {
            v |= (*b as u64) << (8 * i);
        }
        Ok(v as i64)
    }

    fn meta_store(&mut self, addr: i64, size: u64, val: i64, tok: &Token, src: &str) -> CResult<()> {
        if addr < 0 || (addr as u64) + size > self.data.len() as u64 {
            return cerr(
                format!("compile-time memory access out of bounds (address {})", addr),
                tok, src,
            );
        }
        let a = addr as usize;
        let v = val as u64;
        for i in 0..size as usize {
            self.data[a + i] = ((v >> (8 * i)) & 0xFF) as u8;
        }
        Ok(())
    }

    /// Mini-interpreter: run a word's compiled IR on the meta stacks
    /// (used when a normal word is referenced inside an immediate word or
    /// inside `[ ... ]`).
    fn exec_on_meta(&mut self, prog_id: WordId, tok: &Token, src: &str) -> CResult<()> {
        let mut frames: Vec<(WordId, usize)> = vec![(prog_id, 0)];
        while let Some((wid, pc)) = frames.pop() {
            let inst = match self.program_words.get(wid as usize).and_then(|b| b.get(pc)) {
                Some(i) => *i,
                None => return cerr("invalid return address during compilation", tok, src),
            };
            match inst {
                Inst::Push(n) => { self.meta.push(n); frames.push((wid, pc + 1)); }
                Inst::Call(w) => { frames.push((wid, pc + 1)); frames.push((w, 0)); }
                Inst::Ret => { /* next frame */ }
                Inst::Branch(o) => {
                    let t = pc as i64 + 1 + o as i64;
                    if t < 0 {
                        return cerr("branch out of range during compilation", tok, src);
                    }
                    frames.push((wid, t as usize));
                }
                Inst::ZeroBranch(o) => {
                    let v = self.meta.pop();
                    let v = match v {
                        Some(v) => v,
                        None => return cerr("data stack underflow during compilation", tok, src),
                    };
                    if v == 0 {
                        let t = pc as i64 + 1 + o as i64;
                        if t < 0 {
                            return cerr("branch out of range during compilation", tok, src);
                        }
                        frames.push((wid, t as usize));
                    } else {
                        frames.push((wid, pc + 1));
                    }
                }
                other => {
                    let op = CoreOp::from_inst(other);
                    if let Some(op) = op {
                        self.meta_core_op(op, tok, src)?;
                        frames.push((wid, pc + 1));
                    } else {
                        return cerr("cannot perform this operation during compilation", tok, src);
                    }
                }
            }
        }
        Ok(())
    }
}

impl CoreOp {
    /// Inverse of `to_inst` (payload-less ops only).
    pub fn from_inst(inst: Inst) -> Option<CoreOp> {
        use CoreOp::*;
        Some(match inst {
            Inst::Dup => Dup, Inst::Drop => Drop, Inst::Swap => Swap,
            Inst::Over => Over, Inst::Rot => Rot, Inst::ToR => ToR,
            Inst::FromR => FromR, Inst::FetchR => FetchR,
            Inst::Add => Add, Inst::Sub => Sub, Inst::Mul => Mul,
            Inst::Div => Div, Inst::Mod => Mod, Inst::And => And,
            Inst::Or => Or, Inst::Xor => Xor, Inst::Shl => Shl, Inst::Shr => Shr,
            Inst::Eq => Eq, Inst::Lt => Lt, Inst::Gt => Gt, Inst::ZeroEq => ZeroEq,
            Inst::Load64 => Load64, Inst::Store64 => Store64,
            Inst::Load8 => Load8, Inst::Store8 => Store8,
            Inst::Emit => Emit, Inst::Key => Key, Inst::Bye => Bye,
            Inst::OpenFile => OpenFile, Inst::ReadFile => ReadFile,
            Inst::WriteFile => WriteFile, Inst::CloseFile => CloseFile,
            Inst::Alloc => Alloc, Inst::Free => Free,
            Inst::DlOpen => DlOpen, Inst::DlSym => DlSym,
            _ => return None,
        })
    }
}

/// One-shot convenience: prelude + source -> Program.
pub fn compile(source: &str, filename: &str) -> CResult<Program> {
    let mut fe = Frontend::new(true);
    fe.compile_source(source, filename)
}

/// One-shot without the prelude (used by tests and `fdbg`).
pub fn compile_no_prelude(source: &str, filename: &str) -> CResult<Program> {
    let mut fe = Frontend::new(false);
    fe.compile_source(source, filename)
}
