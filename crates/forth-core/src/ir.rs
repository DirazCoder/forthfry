//! Flat stack IR — the single target every backend lowers from.
//!
//! Determinism contract: every IR instruction has exactly one observable
//! behavior, and every backend (interpreter, VM, JIT, native, wasm, C)
//! implements it bit-identically: 64-bit two's-complement wrapping
//! arithmetic, `-1`/`0` booleans, the shared runtime-error text in
//! `errors.rs`, and the shared limits (65536-cell data stack, 65536-entry
//! return stack, 1 GiB RAM cap).

pub type WordId = u32;

/// Limits shared by every backend. The JIT/native backends bake these into
/// explicit compare-and-branch sequences; the interpreter enforces them in
/// software; wasm emits checks against globals holding the same numbers.
pub mod limits {
    /// Maximum data stack depth, in cells.
    pub const DATA_STACK_CELLS: usize = 65_536;
    /// Data stack size in bytes.
    pub const DATA_STACK_BYTES: usize = DATA_STACK_CELLS * 8;
    /// Maximum return stack depth, in entries.
    pub const RETURN_STACK_ENTRIES: usize = 65_536;
    /// Return stack size in bytes.
    pub const RETURN_STACK_BYTES: usize = RETURN_STACK_ENTRIES * 8;
    /// Initial RAM length in bytes (grows only via `ALLOC`).
    pub const RAM_INITIAL: u64 = 1 << 20;
    /// RAM hard cap in bytes.
    pub const RAM_MAX: u64 = 1 << 30;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Inst {
    // Stack
    Push(i64),
    Dup,
    Drop,
    Swap,
    Over,
    Rot,
    ToR,
    FromR,
    FetchR,
    // Arithmetic / logic (wrapping 64-bit)
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    // Comparisons (-1 / 0)
    Eq,
    Lt,
    Gt,
    ZeroEq,
    // Direct memory (byte addressed, little endian, unaligned OK)
    Load64,
    Store64,
    Load8,
    Store8,
    // Control flow
    Call(WordId),
    Ret,
    /// Jump to `pc + 1 + offset`.
    Branch(i32),
    /// Jump to `pc + 1 + offset` when the popped top of stack equals 0.
    ZeroBranch(i32),
    // OS / terminal
    Emit,
    Key,
    Bye,
    // Files
    OpenFile,
    ReadFile,
    WriteFile,
    CloseFile,
    // Dynamic memory
    Alloc,
    Free,
    // FFI
    DlOpen,
    DlSym,
    FfiCall(u16),
}

impl Inst {
    /// Bytecode tag. Stable, independent of enum ordering.
    pub fn tag(&self) -> u8 {
        use Inst::*;
        match self {
            Push(_) => 0,
            Dup => 1,
            Drop => 2,
            Swap => 3,
            Over => 4,
            Rot => 5,
            ToR => 6,
            FromR => 7,
            FetchR => 8,
            Add => 9,
            Sub => 10,
            Mul => 11,
            Div => 12,
            Mod => 13,
            And => 14,
            Or => 15,
            Xor => 16,
            Shl => 17,
            Shr => 18,
            Eq => 19,
            Lt => 20,
            Gt => 21,
            ZeroEq => 22,
            Load64 => 23,
            Store64 => 24,
            Load8 => 25,
            Store8 => 26,
            Call(_) => 27,
            Ret => 28,
            Branch(_) => 29,
            ZeroBranch(_) => 30,
            Emit => 31,
            Key => 32,
            Bye => 33,
            OpenFile => 34,
            ReadFile => 35,
            WriteFile => 36,
            CloseFile => 37,
            Alloc => 38,
            Free => 39,
            DlOpen => 40,
            DlSym => 41,
            FfiCall(_) => 42,
        }
    }

    /// Rebuild a payload-less instruction from its bytecode tag.
    pub fn from_tag(tag: u8) -> Inst {
        use Inst::*;
        match tag {
            1 => Dup,
            2 => Drop,
            3 => Swap,
            4 => Over,
            5 => Rot,
            6 => ToR,
            7 => FromR,
            8 => FetchR,
            9 => Add,
            10 => Sub,
            11 => Mul,
            12 => Div,
            13 => Mod,
            14 => And,
            15 => Or,
            16 => Xor,
            17 => Shl,
            18 => Shr,
            19 => Eq,
            20 => Lt,
            21 => Gt,
            22 => ZeroEq,
            23 => Load64,
            24 => Store64,
            25 => Load8,
            26 => Store8,
            28 => Ret,
            31 => Emit,
            32 => Key,
            33 => Bye,
            34 => OpenFile,
            35 => ReadFile,
            36 => WriteFile,
            37 => CloseFile,
            38 => Alloc,
            39 => Free,
            40 => DlOpen,
            41 => DlSym,
            other => panic!("from_tag called with payload tag {other}"),
        }
    }

    /// Rebuild a branch instruction from its tag + serialized offset.
    pub fn from_tag_with_payload(tag: u8, off: i64) -> Inst {
        match tag {
            29 => Inst::Branch(off as i32),
            30 => Inst::ZeroBranch(off as i32),
            other => panic!("from_tag_with_payload called with tag {other}"),
        }
    }

    /// Number of data stack cells popped / pushed (for the debugger and
    /// static sanity checks). `FfiCall(n)` pops n+1 and pushes 1.
    pub fn stack_io(&self) -> (i32, i32) {
        use Inst::*;
        match self {
            Push(_) => (0, 1),
            Dup => (1, 2),
            Drop => (1, 0),
            Swap => (2, 2),
            Over => (2, 3),
            Rot => (3, 3),
            ToR => (1, 0),
            FromR => (0, 1),
            FetchR => (0, 1),
            Add | Sub | Mul | Div | Mod | And | Or | Xor | Shl | Shr | Eq | Lt | Gt => (2, 1),
            ZeroEq => (1, 1),
            Load64 | Load8 => (1, 2),
            Store64 | Store8 => (2, 0),
            Call(_) => (0, 0), // depends on the callee
            Ret | Branch(_) => (0, 0),
            ZeroBranch(_) => (1, 0),
            Emit | Free | CloseFile => (1, 0),
            Key => (0, 1),
            Bye => (0, 0),
            OpenFile => (3, 1),
            ReadFile | WriteFile => (3, 1),
            Alloc => (1, 1),
            DlOpen | DlSym => (2, 1),
            FfiCall(n) => (*n as i32 + 1, 1),
        }
    }
}

/// A whole program: word bodies (index = WordId), the data section, and the
/// entry word (always present, named `(main)`).
#[derive(Debug, Clone, Default)]
pub struct Program {
    pub words: Vec<Vec<Inst>>,
    pub names: Vec<String>,
    pub data: Vec<u8>,
    pub entry: WordId,
    /// Per-word source debug info (empty entries when not tracked).
    pub debug: Vec<crate::debug::WordDebug>,
}

impl Program {
    pub fn main_body(&self) -> &[Inst] {
        &self.words[self.entry as usize]
    }
}
