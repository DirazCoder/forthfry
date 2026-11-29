//! Machine-code generation shared by `fjit` (in-process) and `fnative`
//! (standalone executables).
//!
//! One instruction selector per architecture (`x64`, `arm64`), three OS
//! conventions (SysV, Win64, AAPCS64). The register budget is fixed and
//! shared with `fnative`:
//!
//! - x86-64: `r12` = runtime-state pointer, `r13` = RAM base,
//!   `r14` = ram_len, `r15` = data stack pointer (next free byte). All are
//!   callee-saved in every ABI targeted, so they survive runtime helper
//!   calls. The hardware `rsp` is the Forth return stack.
//! - aarch64: `x25` = runtime state, `x27` = RAM base, `x26` = ram_len,
//!   `x28` = data stack pointer; `sp` = return stack. `x18` is never
//!   touched (Windows reserves it for the TEB).
//!
//! Runtime helpers are reached through the GOT in the runtime state:
//! `call [r12 + 8*idx]` (x64) / `ldr x16, [x25, #8*idx]; blr x16` (arm64).
//! `fjit` fills the slots with Rust `extern "C"` addresses; `fnative`'s
//! container binds them to libc / kernel32.

pub mod arm64;
pub mod x64;

use forth_core::ir::{Inst, Program, WordId};

/// Host/build target for codegen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target {
    pub os: Os,
    pub arch: Arch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Os {
    Linux,
    Macos,
    Windows,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    X86_64,
    Aarch64,
}

impl Target {
    pub fn host() -> Target {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        return Target { os: Os::Linux, arch: Arch::X86_64 };
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        return Target { os: Os::Linux, arch: Arch::Aarch64 };
        #[cfg(all(target_arch = "x86_64", target_os = "macos"))]
        return Target { os: Os::Macos, arch: Arch::X86_64 };
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        return Target { os: Os::Macos, arch: Arch::Aarch64 };
        #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
        return Target { os: Os::Windows, arch: Arch::X86_64 };
        #[cfg(all(target_arch = "aarch64", target_os = "windows"))]
        return Target { os: Os::Windows, arch: Arch::Aarch64 };
    }
}

/// Runtime helper GOT slot indices. Shared by fjit and fnative — order is
/// load-bearing for both.
pub mod helpers {
    pub const EMIT: u32 = 0;
    pub const KEY: u32 = 1;
    pub const OPEN_FILE: u32 = 2;
    pub const READ_FILE: u32 = 3;
    pub const WRITE_FILE: u32 = 4;
    pub const CLOSE_FILE: u32 = 5;
    pub const ALLOC: u32 = 6;
    pub const FREE: u32 = 7;
    pub const DL_OPEN: u32 = 8;
    pub const DL_SYM: u32 = 9;
    pub const BYE: u32 = 10;
    pub const DIE_DS_UNDER: u32 = 11;
    pub const DIE_DS_OVER: u32 = 12;
    pub const DIE_RS_UNDER: u32 = 13;
    pub const DIE_RS_OVER: u32 = 14;
    pub const DIE_DIV0: u32 = 15;
    pub const DIE_MEM: u32 = 16;
    pub const DIE_OOM: u32 = 17;
    pub const FFI_CALL: u32 = 18;
    pub const COUNT: usize = 19;
}

/// Offsets into the runtime state struct (see fjit::runtime::RtState).
/// Order is load-bearing: the machine code hard-codes these displacements.
pub mod rtoff {
    /// Function-pointer table, `helpers::COUNT` slots.
    pub const GOT: u32 = 0;
    pub const RAM_BASE: u32 = (super::helpers::COUNT * 8) as u32; // 152
    pub const DS_BASE: u32 = RAM_BASE + 8; // 160
    pub const DS_LIMIT: u32 = DS_BASE + 8; // 168
    pub const RS_BASE: u32 = DS_LIMIT + 8; // 176
    /// Logical RAM length; updated by the ALLOC helper (JIT reloads r14/x26).
    pub const RAM_LEN: u32 = RS_BASE + 8; // 184
    /// Bump-allocator `here` (matches the engine's private `here`).
    pub const HERE: u32 = RAM_LEN + 8; // 192
    /// 8 scratch cells for FfiCall argument staging.
    pub const SCRATCH: u32 = HERE + 8; // 200..264
    /// `*mut Box<dyn HostIo>` (thin pointer to a boxed host object).
    pub const HOST: u32 = SCRATCH + 64; // 264
    /// One past the return-stack region (entries are 16 bytes on arm64,
    /// 8 on x64; both regions hold exactly 65536 entries).
    pub const RS_LIMIT: u32 = HOST + 8; // 272
    /// Trampoline save slot for the caller's stack pointer. The JIT
    /// preserves the runtime-state register, so this survives a run.
    pub const SAVED_SP: u32 = RS_LIMIT + 8; // 280
    /// Debug probe: rsp right after the trampoline switches to the rs region.
    pub const PROBE_SP: u32 = SAVED_SP + 8; // 288
    /// Debug probe: rsp at the JIT's call_helper.
    pub const PROBE2_SP: u32 = PROBE_SP + 8; // 296
    pub const SIZE: u32 = PROBE2_SP + 8; // 304
}

// ---------------------------------------------------------------------------
// fixup machinery (emit placeholders now, resolve when the layout is
// known; same split as brainfry)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchTarget {
    /// Label `i` in `labels`.
    Label(u32),
}

#[derive(Debug, Clone, Copy)]
pub enum PatchKind {
    /// x86-64 rel32 (E9 / E8 / 0F 8x): disp = target - (pos + 4).
    X86Rel32,
    /// arm64 `B`/`BL` imm26.
    ArmB { bl: bool },
    /// arm64 `CBZ`/`CBNZ` imm19.
    ArmCbz { nz: bool },
    /// arm64 `B.cond` imm19.
    ArmBcond { cond: u8 },
}

#[derive(Debug, Clone, Copy)]
pub struct Fixup {
    pub pos: u32,
    pub kind: PatchKind,
    pub target: PatchTarget,
}

/// Byte accumulator + label/fixup tables. Shared by both architectures.
pub struct Emitter {
    pub code: Vec<u8>,
    pub labels: Vec<u32>,
    pub fixups: Vec<Fixup>,
}

impl Emitter {
    pub fn new() -> Self {
        Emitter { code: Vec::new(), labels: Vec::new(), fixups: Vec::new() }
    }

    pub fn cur(&self) -> u32 {
        self.code.len() as u32
    }

    pub fn label(&mut self) -> u32 {
        self.labels.push(u32::MAX);
        (self.labels.len() - 1) as u32
    }

    pub fn bind(&mut self, l: u32) {
        self.labels[l as usize] = self.cur();
    }

    pub fn u8(&mut self, b: u8) {
        self.code.push(b);
    }

    pub fn u32le(&mut self, v: u32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    pub fn bytes(&mut self, bs: &[u8]) {
        self.code.extend_from_slice(bs);
    }

    pub fn fix(&mut self, kind: PatchKind, target: PatchTarget) {
        let pos = self.cur();
        self.fixups.push(Fixup { pos, kind, target });
    }

    pub fn unbound_labels(&self) -> bool {
        self.labels.iter().any(|&l| l == u32::MAX)
    }
}

impl Default for Emitter {
    fn default() -> Self {
        Self::new()
    }
}

/// The finished code module.
pub struct Module {
    pub code: Vec<u8>,
    pub labels: Vec<u32>,
    pub fixups: Vec<Fixup>,
}

/// Resolve all fixups; every branch is validated to be in range — a silent
/// wrong jump is worse than a panic.
pub fn patch(module: &mut Module, base: u64) {
    let fixups: Vec<Fixup> = module.fixups.clone();
    for f in fixups {
        let addr = match f.target {
            PatchTarget::Label(i) => base + module.labels[i as usize] as u64,
        };
        let pos = f.pos as usize;
        match f.kind {
            PatchKind::X86Rel32 => {
                let field = base + pos as u64 + 4;
                let rel = addr as i64 - field as i64;
                let rel = i32::try_from(rel)
                    .unwrap_or_else(|_| panic!("x86 rel32 out of range ({rel} bytes)"));
                module.code[pos..pos + 4].copy_from_slice(&rel.to_le_bytes());
            }
            PatchKind::ArmB { bl } => {
                let pc = base + pos as u64;
                let off = addr as i64 - pc as i64;
                assert!(off.rem_euclid(4) == 0, "arm64 branch misaligned");
                assert!(
                    off.unsigned_abs() <= 0x7FF_FFFF * 4,
                    "arm64 b/bl out of range ({off})"
                );
                let imm26 = ((off >> 2) as u32) & 0x03FF_FFFF;
                let word = module.read32(f.pos) | imm26 | if bl { 1 << 31 } else { 0 };
                module.write32(f.pos, word);
            }
            PatchKind::ArmCbz { nz } => {
                let pc = base + pos as u64;
                let off = addr as i64 - pc as i64;
                assert!(off.rem_euclid(4) == 0, "arm64 branch misaligned");
                assert!(
                    off.unsigned_abs() <= 0x1_FFFF * 4,
                    "arm64 cbz out of range"
                );
                let imm19 = ((off >> 2) as u32) & 0x1_FFFF;
                let word =
                    module.read32(f.pos) | (imm19 << 5) | if nz { 1 << 24 } else { 0 };
                module.write32(f.pos, word);
            }
            PatchKind::ArmBcond { cond } => {
                let pc = base + pos as u64;
                let off = addr as i64 - pc as i64;
                assert!(off.rem_euclid(4) == 0, "arm64 branch misaligned");
                assert!(
                    off.unsigned_abs() <= 0x7FFF * 4,
                    "arm64 b.cond out of range"
                );
                let imm19 = ((off >> 2) as u32) & 0x7FFF;
                let word = module.read32(f.pos) | (imm19 << 5) | (cond as u32);
                module.write32(f.pos, word);
            }
        }
    }
}

impl Module {
    pub fn write32(&mut self, pos: u32, v: u32) {
        self.code[pos as usize..pos as usize + 4].copy_from_slice(&v.to_le_bytes());
    }

    pub fn read32(&self, pos: u32) -> u32 {
        u32::from_le_bytes(
            self.code[pos as usize..pos as usize + 4].try_into().expect("in range"),
        )
    }
}

// ---------------------------------------------------------------------------
// driver
// ---------------------------------------------------------------------------

/// Compile a program to machine code. Word `w` starts at label `w`. At
/// offset 0 an entry stub is emitted: it installs the return-stack sentinel
/// (the caller's return address) and jumps to the entry word, so callers
/// simply `call`/`blr` the code base.
pub fn compile_program(program: &Program, target: Target) -> Module {
    let live = live_words(program);
    let mut e = Emitter::new();
    for _ in 0..program.words.len() {
        e.label();
    }
    match target.arch {
        Arch::X86_64 => x64::entry_stub(&mut e, program),
        Arch::Aarch64 => arm64::entry_stub(&mut e, program),
    }
    match target.arch {
        Arch::X86_64 => x64::emit(&mut e, program, target, &live),
        Arch::Aarch64 => arm64::emit(&mut e, program, target, &live),
    }
    assert!(!e.unbound_labels(), "codegen left unbound labels");
    Module { code: e.code, labels: e.labels, fixups: e.fixups }
}

/// Transitive closure of `Call` from the entry word.
pub fn live_words(program: &Program) -> Vec<bool> {
    let mut live = vec![false; program.words.len()];
    let mut work = vec![program.entry];
    while let Some(w) = work.pop() {
        let w = w as usize;
        if w >= live.len() || live[w] {
            continue;
        }
        live[w] = true;
        for inst in &program.words[w] {
            if let Inst::Call(callee) = inst {
                work.push(*callee);
            }
        }
    }
    live
}

pub fn word_label(w: WordId) -> u32 {
    w
}
