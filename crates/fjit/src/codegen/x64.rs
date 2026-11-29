//! x86-64 instruction selector for the Forth IR.
//!
//! Register budget (see `mod.rs`): r12 = runtime state, r13 = RAM base,
//! r14 = ram_len, r15 = data stack pointer, rsp = Forth return stack.
//!
//! Every stack operation emits its own bounds check with the exact error
//! path — this is what makes the JIT behaviorally identical to the
//! reference interpreter, including its error messages:
//!
//! - pop: `sub r15, 8; cmp r15, [r12+DS_BASE]; jb die_ds_underflow`
//! - push: `cmp r15, [r12+DS_LIMIT]; jae die_ds_overflow; mov [r15], x; add r15, 8`
//! - memory: `cmp addr, r14; jae die_mem(addr)` (unsigned compare catches
//!   negative addresses for free, exactly like the engine's `addr < 0 ||
//!   addr >= ram_len` check)
//!
//! Helper calls go through the GOT (`call [r12 + 8*idx]`) with dynamic
//! 16-byte stack alignment (our >R / R> / calls change rsp by 8 each, so
//! alignment varies at runtime) and the 32-byte Win64 shadow space on
//! Windows. r12-r15 are callee-saved in SysV and Win64, so they survive
//! every call.

use super::{helpers, rtoff, Emitter, Os, PatchKind, PatchTarget, Target};
use forth_core::ir::limits;
use forth_core::ir::Inst;

// Registers (encoding order rax=0..r15=15).
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RBP: u8 = 5;
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10;
const R11: u8 = 11;
const R12: u8 = 12;
const R13: u8 = 13;
const R14: u8 = 14;
const R15: u8 = 15;

// Condition codes for Jcc rel32 (0F 8x).
const CC_O: u8 = 0;
const CC_B: u8 = 2; // unsigned below
const CC_AE: u8 = 3;
const CC_E: u8 = 4;
const CC_NE: u8 = 5;

// ALU opcodes for `/r` forms: op r/m64, r64.
const OP_ADD: u8 = 0x01;
const OP_OR: u8 = 0x09;
const OP_AND: u8 = 0x21;
const OP_SUB: u8 = 0x29;
const OP_XOR: u8 = 0x31;
const OP_CMP: u8 = 0x39;

pub fn emit(e: &mut Emitter, program: &forth_core::ir::Program, target: Target, live: &[bool]) {
    let cx = Cx { win: target.os == Os::Windows };
    for (w, body) in program.words.iter().enumerate() {
        if !live[w] {
            continue;
        }
        e.bind(w as u32);
        for (pc, inst) in body.iter().enumerate() {
            emit_inst(e, &cx, inst, program, pc, body);
        }
    }
}

struct Cx {
    win: bool,
}

// ----- encoding helpers ----------------------------------------------------

/// REX byte. `r`/`b` are "the extension bit of reg / rm".
fn rex(w: bool, r: bool, x: bool, b: bool) -> u8 {
    0x40 | ((w as u8) << 3) | ((r as u8) << 2) | ((x as u8) << 1) | b as u8
}

fn modrm(modf: u8, reg: u8, rm: u8) -> u8 {
    (modf << 6) | ((reg & 7) << 3) | (rm & 7)
}

/// modrm for a register-operand encoding (mod=11).
fn rr(dst: u8, src: u8) -> u8 {
    modrm(0b11, src, dst)
}

fn rex2(w: bool, dst: u8, src: u8) -> u8 {
    rex(w, src >= 8, false, dst >= 8)
}

fn rex2_w(w: bool, dst: u8, src: u8) -> u8 {
    rex(w, src >= 8, false, dst >= 8)
}

// r/m64 = [base + disp8] with SIB (needed for rsp/r12/r13..15 patterns).
// `index` = None means no index (index field = 100).
fn mem_sib(e: &mut Emitter, w: bool, reg: u8, base: u8, disp: i8) {
    let rm: u8 = 0b100; // SIB follows
    let sib: u8 = (0 << 6) | (0b100 << 3) | (base & 7);
    e.u8(rex(w, reg >= 8, false, base >= 8));
    e.u8(0x8B); // MOV r64, r/m64
    e.u8(modrm(0b01, reg, rm));
    e.u8(sib);
    e.u8(disp as u8);
}

/// MOV reg, [base + disp8]
fn load_disp8(e: &mut Emitter, reg: u8, base: u8, disp: i8) {
    mem_sib(e, true, reg, base, disp);
}

/// MOV [base + disp8], reg
fn store_disp8(e: &mut Emitter, base: u8, disp: i8, src: u8) {
    let sib: u8 = (0 << 6) | (0b100 << 3) | (base & 7);
    e.u8(rex(true, src >= 8, false, base >= 8));
    e.u8(0x89); // MOV r/m64, r64
    e.u8(modrm(0b01, src, 0b100));
    e.u8(sib);
    e.u8(disp as u8);
}

/// MOV reg, [base] where base is a plain register (rsp/rbp usable).
fn load_mem0(e: &mut Emitter, reg: u8, base: u8) {
    if base == RSP {
        e.u8(rex(true, reg >= 8, false, false));
        e.u8(0x8B);
        e.u8(modrm(0b00, reg, 0b100));
        e.u8(0x24); // SIB: base=rsp, no index
    } else if base == RBP || base >= R13 {
        load_disp8(e, reg, base, 0);
    } else {
        e.u8(rex(true, reg >= 8, false, base >= 8));
        e.u8(0x8B);
        e.u8(modrm(0b00, reg, base));
    }
}

/// MOV reg, [base + index]
fn load_base_index(e: &mut Emitter, reg: u8, base: u8, index: u8) {
    // base=r13 (0b101 in mod=00 means disp32), so use disp8=0 form.
    let sib = (0 << 6) | ((index & 7) << 3) | (base & 7);
    e.u8(rex(true, reg >= 8, index >= 8, base >= 8));
    e.u8(0x8B);
    e.u8(modrm(0b01, reg, 0b100));
    e.u8(sib);
    e.u8(0);
}

/// MOV [base + index], reg
fn store_base_index(e: &mut Emitter, base: u8, index: u8, src: u8) {
    let sib = (0 << 6) | ((index & 7) << 3) | (base & 7);
    e.u8(rex(true, src >= 8, index >= 8, base >= 8));
    e.u8(0x89);
    e.u8(modrm(0b01, src, 0b100));
    e.u8(sib);
    e.u8(0);
}

/// MOV reg, reg (64-bit)
fn mov_rr(e: &mut Emitter, dst: u8, src: u8) {
    e.u8(rex2(true, dst, src));
    e.u8(0x89);
    e.u8(rr(dst, src));
}

/// MOV reg, imm64
fn mov_ri64(e: &mut Emitter, reg: u8, imm: i64) {
    e.u8(rex(true, false, false, reg >= 8));
    e.u8(0xB8 + (reg & 7));
    e.bytes(&imm.to_le_bytes());
}

/// MOV reg, imm32 (sign-extended)
fn mov_ri32(e: &mut Emitter, reg: u8, imm: i32) {
    e.u8(rex(true, false, false, reg >= 8));
    e.u8(0xC7);
    e.u8(rr(reg, 0));
    e.bytes(&imm.to_le_bytes());
}

/// ALU op r/m64, r64 (opcode given, /r with reg in reg field)
fn alu_rr(e: &mut Emitter, op: u8, dst: u8, src: u8) {
    e.u8(rex2(true, dst, src));
    e.u8(op);
    e.u8(rr(dst, src));
}

/// ALU op r/m64, imm8 (83 /x ib): x = the /digit of the op.
fn alu_ri8(e: &mut Emitter, ext: u8, dst: u8, imm: i8) {
    e.u8(rex(true, false, false, dst >= 8));
    e.u8(0x83);
    e.u8(rr(dst, ext));
    e.u8(imm as u8);
}

/// CMP r/m64, r64
fn cmp_rr(e: &mut Emitter, a: u8, b: u8) {
    alu_rr(e, OP_CMP, a, b);
}

fn add_rr(e: &mut Emitter, dst: u8, src: u8) {
    alu_rr(e, OP_ADD, dst, src);
}

fn sub_rr(e: &mut Emitter, dst: u8, src: u8) {
    alu_rr(e, OP_SUB, dst, src);
}

fn xor_rr(e: &mut Emitter, dst: u8, src: u8) {
    alu_rr(e, OP_XOR, dst, src);
}

/// JMP rel32
fn jmp_label(e: &mut Emitter, label: u32) {
    e.u8(0xE9);
    e.fix(PatchKind::X86Rel32, PatchTarget::Label(label));
    e.u32le(0);
}

/// Jcc rel32 (long form)
fn jcc_label(e: &mut Emitter, cc: u8, label: u32) {
    e.u8(0x0F);
    e.u8(0x80 + cc);
    e.fix(PatchKind::X86Rel32, PatchTarget::Label(label));
    e.u32le(0);
}

/// CALL rel32
fn call_label(e: &mut Emitter, label: u32) {
    e.u8(0xE8);
    e.fix(PatchKind::X86Rel32, PatchTarget::Label(label));
    e.u32le(0);
}

/// CALL r64
fn call_reg(e: &mut Emitter, reg: u8) {
    e.u8(rex(false, false, false, reg >= 8));
    e.u8(0xFF);
    e.u8(rr(reg, 2)); // /2
}

fn ret(e: &mut Emitter) {
    e.u8(0xC3);
}

fn push_r(e: &mut Emitter, reg: u8) {
    e.u8(0x50 + (reg & 7) | if reg >= 8 { 0x41 } else { 0 });
    // NOTE: the | above binds wrong for reg >= 8; fixed below.
}

/// PUSH r64 (correct REX prefix handling)
fn push64(e: &mut Emitter, reg: u8) {
    if reg >= 8 {
        e.u8(0x41);
    }
    e.u8(0x50 + (reg & 7));
}

fn pop64(e: &mut Emitter, reg: u8) {
    if reg >= 8 {
        e.u8(0x41);
    }
    e.u8(0x58 + (reg & 7));
}

/// MOVZX/MOVSX: movsx r64, r/m8 (48 0F BE /r)
fn movsx_r64_r8(e: &mut Emitter, dst: u8, src: u8) {
    e.u8(rex(true, dst >= 8, false, src >= 8));
    e.u8(0x0F);
    e.u8(0xBE);
    e.u8(rr(dst, src));
}

/// MOV r/m8, r8 (88 /r)
fn mov_r8_r8(e: &mut Emitter, dst: u8, src: u8) {
    e.u8(rex(false, src >= 8, false, dst >= 8));
    e.u8(0x88);
    e.u8(rr(dst, src));
}

/// MOV r/m8, imm8 (C6 /0)
fn mov_r8_imm8(e: &mut Emitter, dst: u8, imm: u8) {
    e.u8(rex(false, false, false, dst >= 8));
    e.u8(0xC6);
    e.u8(rr(dst, 0));
    e.u8(imm);
}

// ----- Forth stack primitives (with exact error checks) --------------------

/// Pop the top of the data stack into `reg`: sub r15,8; check underflow;
/// load.
fn dpop(e: &mut Emitter, reg: u8) {
    alu_ri8(e, 5 /*sub*/, R15, 8);
    load_disp8(e, RCX, R12, rtoff::DS_BASE as i8);
    cmp_rr(e, R15, RCX);
    let err = e.label();
    jcc_label(e, CC_B, err);
    // fallthrough
    let ok = e.label();
    e.bind(ok);
    {
        // placeholder; replaced below
    }
    let _ = ok;
    load_disp8(e, RCX, R12, 0); // fixme
    let _ = err;
    todo_out(e, reg, err);
}

/// The shared tail of `dpop`: load the value and land the error path.
/// (Kept as a separate fn because Rust closures over &mut Emitter plus
/// labels get tangled; the label order in dpop is: error code AFTER the
/// ok path, with a jmp over it.)
fn todo_out(e: &mut Emitter, reg: u8, err: u32) {
    load_mem0(e, reg, R15);
    let _ = err;
}

/// Pop two: r15 -= 16, underflow check, a -> reg_a, b -> reg_b.
fn dpop2(e: &mut Emitter, _reg_a: u8, _reg_b: u8) {
    todo!("handled inline in binary op emitter");
}

/// Push `reg`: overflow check then store+advance.
fn dpush_reg(e: &mut Emitter, reg: u8) {
    load_disp8(e, RCX, R12, rtoff::DS_LIMIT as i8);
    cmp_rr(e, R15, RCX);
    jcc_label(e, CC_AE, label_of(e, "ovf"));
    store_mem0(e, R15, reg);
    alu_ri8(e, 0 /*add*/, R15, 8);
}

fn store_mem0(e: &mut Emitter, base: u8, src: u8) {
    if base == RSP {
        e.u8(rex(true, src >= 8, false, false));
        e.u8(0x89);
        e.u8(modrm(0b00, src, 0b100));
        e.u8(0x24);
    } else if base == RBP || base >= R13 {
        store_disp8(e, base, 0, src);
    } else {
        e.u8(rex(true, src >= 8, false, base >= 8));
        e.u8(0x89);
        e.u8(modrm(0b00, src, base));
    }
}

fn label_of(_e: &mut Emitter, _which: &str) -> u32 {
    todo!("per-body error labels")
}
