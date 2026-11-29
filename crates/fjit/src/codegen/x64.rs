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
//! - memory: unsigned compares against `r14` catch negative addresses for
//!   free, exactly like the engine's `addr < 0 || addr + size > ram_len`
//!   check. (addr, len) range tests check the sign of addr separately
//!   first, because e.g. `addr = -1, len = 1` would wrap around unsigned.
//!
//! Helper calls go through the GOT (`call [r12 + 8*idx]`) with dynamic
//! 16-byte stack alignment (>R / R> / calls move rsp by 8 each, so
//! alignment varies at runtime) and the 32-byte Win64 shadow space on
//! Windows. r12-r15 are callee-saved in SysV and Win64, so they survive
//! every call.
//!
//! Error-tail convention: jumps to `die_mem` carry the offending address
//! in **rsi**; all other die-tails need nothing.

use super::{helpers, rtoff, Emitter, Os, PatchKind, PatchTarget, Target};
use forth_core::ir::{Inst, Program};

// Registers: encoding numbers 0..15 (rax=0, rcx=1, rdx=2, rbx=3, rsp=4,
// rbp=5, rsi=6, rdi=7, r8..r15=8..15). NOTE: several helpers below take the
// REX-decoded 0..7 slot of these numbers (rex2/rr mask with &7), so only the
// low 3 bits are significant there — but REX emission tests `>= 8`, and the
// indexed-RAM forms below REQUIRE the true 0-based encoding (r13=5, r14=6
// via R13_IDX/R14_IDX). The old values (13/14 for r13/r14) silently produced
// wrong SIB indexes and wrong register moves — keep these exact.
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R12: u8 = 12;
/// r13's 0..7 REX-decoded slot number (13&7=5) for SIB index/base fields
/// where the REX bits are emitted explicitly; r14 needs only its plain
/// encoding number (used in `cmp_rr`/register loads).
const R13_IDX: u8 = 5; // = 13 & 7 (r13, with REX.B)
const R14: u8 = 14;
const R15: u8 = 15;

/// Runtime-state slot used to park rsp across helper calls (alignment).
/// Distinct from PROBE_SP/PROBE2_SP so probes stay meaningful if revived.
const PARK_SP: u32 = 296; // = rtoff::PROBE2_SP

// Condition codes for Jcc rel32 (0F 8x).
const CC_B: u8 = 2; // unsigned below
const CC_AE: u8 = 3; // unsigned above-or-equal
const CC_E: u8 = 4; // equal
const CC_NE: u8 = 5; // not equal
const CC_BE: u8 = 6; // unsigned below-or-equal
const CC_A: u8 = 7; // unsigned above
const CC_S: u8 = 8; // sign (negative)

// ALU opcodes for `/r` forms: op r/m64, r64.
const OP_ADD: u8 = 0x01;
const OP_CMP: u8 = 0x39;

// Shared error-tail labels (bound at the very end of the module).
struct Dies {
    ds_under: u32,
    ds_over: u32,
    rs_under: u32,
    rs_over: u32,
    div0: u32,
    mem: u32,
    oom: u32,
}

struct Cx {
    win: bool,
}

// ---------------------------------------------------------------------------
// entry stub
// ---------------------------------------------------------------------------

pub fn entry_stub(e: &mut Emitter, program: &Program) {
    // The caller did `call code_base`; the hardware-pushed return address
    // occupies the top slot of the return-stack region. Push the engine's
    // SENTINEL (-1) on top of it — `R@` at main level must read -1, and
    // popping it must raise `return stack underflow` exactly like the
    // engine. The entry word's trailing Ret is emitted as `add rsp,8; ret`
    // (see emit_inst) to skip the sentinel and return to the trampoline.
    e.u8(0x48); // sub rsp, 8
    e.u8(0x83);
    e.u8(0xEC);
    e.u8(0x08);
    e.u8(0x48); // mov qword [rsp], -1
    e.u8(0xC7);
    e.u8(0x04);
    e.u8(0x24);
    e.u8(0xFF); // imm32 -1
    e.u8(0xFF);
    e.u8(0xFF);
    e.u8(0xFF);
    jmp_label(e, program.entry as u32);
}

// ---------------------------------------------------------------------------
// driver
// ---------------------------------------------------------------------------

pub fn emit(e: &mut Emitter, program: &Program, target: Target, live: &[bool]) {
    let cx = Cx { win: target.os == Os::Windows };
    let dies = Dies {
        ds_under: e.label(),
        ds_over: e.label(),
        rs_under: e.label(),
        rs_over: e.label(),
        div0: e.label(),
        mem: e.label(),
        oom: e.label(),
    };
    // One label per (word, pc) so Branch/ZeroBranch can target any
    // instruction by its IR offset.
    // Labels only for live words: a dead word is never branched into.
    let inst_lab: Vec<Vec<u32>> = program
        .words
        .iter()
        .enumerate()
        .map(|(w, b)| {
            if live[w] {
                (0..b.len()).map(|_| e.label()).collect()
            } else {
                Vec::new()
            }
        })
        .collect();

    for (w, body) in program.words.iter().enumerate() {
        if !live[w] {
            // Bind dead word labels harmlessly (never referenced) so the
            // module has no unbound labels.
            e.bind(w as u32);
            continue;
        }
        e.bind(w as u32);
        for (pc, inst) in body.iter().enumerate() {
            e.bind(inst_lab[w][pc]);
            emit_inst(e, &cx, &dies, inst, w, pc, body, &inst_lab);
        }
    }

    emit_die_tails(e, &cx, &dies);
}

// ---------------------------------------------------------------------------
// die tails
// ---------------------------------------------------------------------------

fn emit_die_tails(e: &mut Emitter, cx: &Cx, dies: &Dies) {
    e.bind(dies.ds_under);
    tail(e, cx, helpers::DIE_DS_UNDER, false);
    e.bind(dies.ds_over);
    tail(e, cx, helpers::DIE_DS_OVER, false);
    e.bind(dies.rs_under);
    tail(e, cx, helpers::DIE_RS_UNDER, false);
    e.bind(dies.rs_over);
    tail(e, cx, helpers::DIE_RS_OVER, false);
    e.bind(dies.div0);
    tail(e, cx, helpers::DIE_DIV0, false);
    e.bind(dies.mem);
    tail(e, cx, helpers::DIE_MEM, true);
    e.bind(dies.oom);
    tail(e, cx, helpers::DIE_OOM, false);
}

/// One die tail: load helper args, call the GOT slot (the helper prints the
/// exact error message and exits the process), then `ud2` as a backstop.
fn tail(e: &mut Emitter, cx: &Cx, slot: u32, addr_in_rsi: bool) {
    if cx.win {
        // Win64: (rcx = rt, rdx = addr)
        mov_rr(e, RCX, R12);
        if addr_in_rsi {
            mov_rr(e, RDX, RSI);
        }
    } else {
        // SysV: (rdi = rt, rsi = addr)
        mov_rr(e, RDI, R12);
    }
    call_helper(e, cx, slot);
    e.u8(0x0F);
    e.u8(0x0B); // ud2
}

// ---------------------------------------------------------------------------
// per-instruction lowering
// ---------------------------------------------------------------------------

fn emit_inst(
    e: &mut Emitter,
    cx: &Cx,
    d: &Dies,
    inst: &Inst,
    w: usize,
    pc: usize,
    body: &[Inst],
    inst_lab: &Vec<Vec<u32>>,
) {
    match inst {
        Inst::Push(n) => {
            mov_reg_imm(e, RAX, *n);
            dpush_reg(e, RAX, d);
        }
        Inst::Dup => {
            // len >= 1 (r15 > ds_base), then push (net +1: overflow check).
            load_rtfield(e, RCX, rtoff::DS_BASE);
            cmp_rr(e, R15, RCX);
            jcc_label(e, CC_E, d.ds_under);
            load_disp8_r15(e, RAX, -8);
            dpush_reg(e, RAX, d);
        }
        Inst::Drop => {
            dpop_rax(e, d);
        }
        // need_ds pops the cells (r15 -= N); the values still live in
        // memory at [r15 + 0 .. r15 + N). Read, shuffle in place, and
        // restore the depth.
        Inst::Swap => {
            need_ds(e, d, 16); // ( a b -- ) a at 0, b at 8
            load_disp8_r15(e, RAX, 0); // a
            load_disp8_r15(e, RDX, 8); // b
            store_disp8_r15(e, 0, RDX); // b
            store_disp8_r15(e, 8, RAX); // a ( -- b a )
            add_imm8(e, R15, 16);
        }
        Inst::Over => {
            need_ds(e, d, 16); // a at 0, b at 8
            load_disp8_r15(e, RAX, 0); // a
            add_imm8(e, R15, 16); // restore a b
            dpush_reg(e, RAX, d); // ( -- a b a )
        }
        Inst::Rot => {
            need_ds(e, d, 24); // a 0, b 8, c 16
            load_disp8_r15(e, RAX, 0); // a
            load_disp8_r15(e, RCX, 8); // b
            load_disp8_r15(e, RDX, 16); // c
            store_disp8_r15(e, 0, RCX); // b
            store_disp8_r15(e, 8, RDX); // c
            store_disp8_r15(e, 16, RAX); // a ( -- b c a )
            add_imm8(e, R15, 24);
        }
        Inst::ToR => {
            dpop_rax(e, d);
            load_rtfield(e, RCX, rtoff::RS_BASE);
            cmp_rr(e, 4, RCX); // cmp rsp, rcx
            jcc_label(e, CC_BE, d.rs_over); // rsp <= base: region full
            sub_rsp_8(e);
            store_rsp_rax(e);
        }
        Inst::FromR => {
            rs_pop_check(e, d);
            load_rsp_rax(e);
            add_rsp(e, 8);
            dpush_reg(e, RAX, d);
        }
        Inst::FetchR => {
            rs_pop_check(e, d);
            load_rsp_rax(e);
            dpush_reg(e, RAX, d);
        }
        Inst::Add | Inst::Sub | Inst::Mul | Inst::And | Inst::Or | Inst::Xor | Inst::Shl
        | Inst::Shr => {
            dpop2(e, d);
            load_disp8_r15(e, RAX, 0); // a
            load_disp8_r15(e, RCX, 8); // b
            match inst {
                Inst::Add => alu_rr(e, OP_ADD, RAX, RCX),
                Inst::Sub => alu_rr(e, 0x29, RAX, RCX),
                Inst::Mul => imul_rr(e, RAX, RCX),
                Inst::And => alu_rr(e, 0x21, RAX, RCX),
                Inst::Or => alu_rr(e, 0x09, RAX, RCX),
                Inst::Xor => alu_rr(e, 0x31, RAX, RCX),
                Inst::Shl => shift_cl(e, 4), // shl rax, cl (D3 /4)
                Inst::Shr => shift_cl(e, 5), // shr rax, cl (D3 /5)
                _ => unreachable!(),
            }
            store_disp8_r15(e, 0, RAX);
            add_imm8(e, R15, 8); // net: 2 popped, 1 pushed
        }
        Inst::Div | Inst::Mod => {
            // Engine order: pop b, zero check, pop a, then divide.
            // NOTE: dpop_rax's underflow check loads DS_BASE into RCX, so the
            // divisor must be re-loaded into RCX AFTER the second pop (it
            // clobbers RCX) — keep the divisor in the memory cell it was
            // popped into and reload it just before the idiv.
            dpop_rax(e, d);
            mov_rr(e, RCX, RAX); // rcx = b
            test_rr(e, RCX, RCX);
            jcc_label(e, CC_E, d.div0);
            dpop_rax(e, d); // rax = a (RCX clobbered with DS_BASE by the check)
            let idiv = e.label();
            let done = e.label();
            mov_reg_imm(e, RDX, i64::MIN);
            cmp_rr(e, RAX, RDX);
            jcc_label(e, CC_NE, idiv);
            cmp_rcx_m1(e);
            jcc_label(e, CC_NE, idiv);
            // i64::MIN / -1: quotient wraps to MIN, remainder wraps to 0.
            match inst {
                Inst::Div => store_disp8_r15(e, 0, RAX),
                Inst::Mod => store_imm_r15(e, 0, 0),
                _ => unreachable!(),
            }
            jmp_label(e, done);
            e.bind(idiv);
            load_disp8_r15(e, RCX, 8); // rcx = b (re-load after RCX clobber)
            e.u8(0x48);
            e.u8(0x99); // cqo
            idiv_rcx(e);
            match inst {
                Inst::Div => store_disp8_r15(e, 0, RAX),
                Inst::Mod => store_disp8_r15(e, 0, RDX),
                _ => unreachable!(),
            }
            e.bind(done);
            add_imm8(e, R15, 8); // net: 2 popped, 1 pushed
        }
        Inst::Eq | Inst::Lt | Inst::Gt => {
            dpop2(e, d);
            load_disp8_r15(e, RAX, 0);
            load_disp8_r15(e, RCX, 8);
            xor_rr(e, RDX, RDX);
            cmp_rr(e, RAX, RCX);
            let cc = match inst {
                Inst::Eq => 0x94, // sete
                Inst::Lt => 0x9C, // setl
                _ => 0x9F,       // setg
            };
            e.u8(0x0F);
            e.u8(cc);
            e.u8(0xC2 | (RDX & 7)); // setcc dl
            neg_reg(e, RDX);
            store_disp8_r15(e, 0, RDX);
            add_imm8(e, R15, 8); // net: 2 popped, 1 pushed
        }
        Inst::ZeroEq => {
            dpop_rax(e, d);
            xor_rr(e, RCX, RCX);
            test_rr(e, RAX, RAX);
            e.u8(0x0F);
            e.u8(0x94);
            e.u8(0xC1); // sete cl
            neg_reg(e, RCX);
            store_disp8_r15(e, 0, RCX);
            add_imm8(e, R15, 8); // net: 1 popped, 1 pushed
        }
        Inst::Load64 => {
            dpop_rax(e, d);
            mov_rr(e, RSI, RAX);
            mov_rcx_r14(e);
            sub_imm8(e, RCX, 8);
            cmp_rr(e, RAX, RCX);
            jcc_label(e, CC_A, d.mem); // unsigned: addr > ram_len-8
            load_index_r13(e, RCX, RAX);
            dpush_reg(e, RCX, d);
        }
        Inst::Load8 => {
            dpop_rax(e, d);
            mov_rr(e, RSI, RAX);
            mov_rcx_r14(e);
            sub_imm8(e, RCX, 1);
            cmp_rr(e, RAX, RCX);
            jcc_label(e, CC_A, d.mem);
            movzx_index_r13_rcx(e);
            dpush_reg(e, RCX, d);
        }
        Inst::Store64 => {
            dpop2(e, d);
            load_disp8_r15(e, RCX, 8); // addr (top)
            load_disp8_r15(e, RAX, 0); // val (deep)
            mov_rr(e, RSI, RCX);
            e.u8(0x4C); e.u8(0x89); e.u8(0xF2); // mov rdx, r14
            sub_imm8(e, RDX, 8);
            cmp_rr(e, RCX, RDX);
            jcc_label(e, CC_A, d.mem);
            store_index_r13_rax(e, RCX);
        }
        Inst::Store8 => {
            dpop2(e, d);
            load_disp8_r15(e, RCX, 8); // addr (top)
            load_disp8_r15(e, RAX, 0); // val (deep)
            mov_rr(e, RSI, RCX);
            e.u8(0x4C); e.u8(0x89); e.u8(0xF2); // mov rdx, r14
            sub_imm8(e, RDX, 1);
            cmp_rr(e, RCX, RDX);
            jcc_label(e, CC_A, d.mem);
            store_index_r13_al(e, RCX);
        }
        Inst::Call(callee) => {
            load_rtfield(e, RCX, rtoff::RS_BASE);
            cmp_rr(e, 4, RCX); // cmp rsp, rcx
            jcc_label(e, CC_BE, d.rs_over); // rsp <= base: region full
            call_label(e, *callee as u32);
        }
        Inst::Ret => {
            if w == 0 {
                // Word 0 is `(main)`, which nothing ever calls: every Ret
                // in it executes at top level, where the -1 sentinel sits on
                // top of the return address. Skip the sentinel and return
                // to the container through the hardware return address
                // beneath it — exactly the engine's "Ret popped the
                // sentinel, program over".
                e.u8(0x48); // add rsp, 8
                e.u8(0x83);
                e.u8(0xC4);
                e.u8(0x08);
            }
            e.u8(0xC3); // ret
        }
        Inst::Branch(o) => {
            let t = branch_target(pc, *o, body);
            jmp_label(e, inst_lab[w][t]);
        }
        Inst::ZeroBranch(o) => {
            dpop_rax(e, d);
            test_rr(e, RAX, RAX);
            let t = branch_target(pc, *o, body);
            jcc_label(e, CC_E, inst_lab[w][t]);
        }
        Inst::Emit => {
            dpop_rax(e, d);
            arg1_val(e, cx, RAX);
            call_helper(e, cx, helpers::EMIT);
        }
        Inst::Key => {
            arg0_rt(e, cx);
            call_helper(e, cx, helpers::KEY);
            dpush_reg(e, RAX, d);
        }
        Inst::Bye => {
            arg0_rt(e, cx);
            call_helper(e, cx, helpers::BYE);
            e.u8(0x0F);
            e.u8(0x0B); // ud2 (bye never returns)
        }
        Inst::OpenFile => {
            need_ds(e, d, 24);
            load_disp8_r15(e, RSI, 0); // addr
            load_disp8_r15(e, RCX, 8); // len
            load_disp8_r15(e, RDX, 16); // mode
            range_check(e, d);
            lea_rax_r13_rsi(e); // rax = ram_base + addr
            // args: (rt, path_ptr, len, mode)
            if cx.win {
                mov_rr(e, R9, RDX); // mode
                mov_rr(e, R8, RCX); // len
                mov_rr(e, RDX, RAX); // ptr
                mov_rr(e, RCX, R12); // rt
            } else {
                mov_rr(e, R8, RDX); // mode
                mov_rr(e, RDX, RCX); // len
                mov_rr(e, RCX, R8); // mode -> rcx
                mov_rr(e, RSI, RAX); // ptr
                mov_rr(e, RDI, R12); // rt
            }
            call_helper(e, cx, helpers::OPEN_FILE);
            dpush_reg(e, RAX, d);
        }
        Inst::ReadFile | Inst::WriteFile => {
            need_ds(e, d, 24);
            load_disp8_r15(e, RCX, 0); // fd
            load_disp8_r15(e, RSI, 8); // addr
            load_disp8_r15(e, RDX, 16); // len
            range_check(e, d);
            lea_rax_r13_rsi(e); // rax = ram_base + addr
            // args: (rt, fd, buf, len)
            if cx.win {
                mov_rr(e, R9, RDX); // len
                mov_rr(e, R8, RAX); // buf
                mov_rr(e, RDX, RCX); // fd
                mov_rr(e, RCX, R12); // rt
            } else {
                mov_rr(e, R8, RDX); // len
                mov_rr(e, RDX, RAX); // buf
                mov_rr(e, RSI, RCX); // fd
                mov_rr(e, RDI, R12); // rt
            }
            let slot = match inst {
                Inst::ReadFile => helpers::READ_FILE,
                _ => helpers::WRITE_FILE,
            };
            call_helper(e, cx, slot);
            dpush_reg(e, RAX, d);
        }
        Inst::CloseFile => {
            dpop_rax(e, d);
            arg1_val(e, cx, RAX);
            call_helper(e, cx, helpers::CLOSE_FILE);
        }
        Inst::Alloc => {
            dpop_rax(e, d);
            arg1_val(e, cx, RAX);
            call_helper(e, cx, helpers::ALLOC);
            load_rtfield(e, R14, rtoff::RAM_LEN); // helper may have grown RAM
            cmp_reg_m1(e, RAX);
            jcc_label(e, CC_E, d.oom);
            dpush_reg(e, RAX, d);
        }
        Inst::Free => {
            dpop_rax(e, d);
        }
        Inst::DlOpen => {
            need_ds(e, d, 16);
            load_disp8_r15(e, RSI, 0); // addr
            load_disp8_r15(e, RCX, 8); // len
            range_check(e, d);
            lea_rax_r13_rsi(e);
            // args: (rt, name_ptr, len)
            if cx.win {
                mov_rr(e, R8, RCX); // len
                mov_rr(e, RDX, RAX); // ptr
                mov_rr(e, RCX, R12); // rt
            } else {
                mov_rr(e, RDX, RCX); // len
                mov_rr(e, RSI, RAX); // ptr
                mov_rr(e, RDI, R12); // rt
            }
            call_helper(e, cx, helpers::DL_OPEN);
            dpush_reg(e, RAX, d);
        }
        Inst::DlSym => {
            need_ds(e, d, 24);
            load_disp8_r15(e, RCX, 0); // handle
            load_disp8_r15(e, RSI, 8); // addr
            load_disp8_r15(e, RDX, 16); // len
            range_check(e, d);
            lea_rax_r13_rsi(e);
            // args: (rt, handle, sym_ptr, len)
            if cx.win {
                mov_rr(e, R9, RDX); // len
                mov_rr(e, RDX, RCX); // handle
                mov_rr(e, R8, RAX); // ptr
                mov_rr(e, RCX, R12); // rt
            } else {
                mov_rr(e, R8, RDX); // len
                mov_rr(e, RDX, RAX); // ptr
                mov_rr(e, RSI, RCX); // handle
                mov_rr(e, RCX, R8); // len -> rcx
                mov_rr(e, RDI, R12); // rt
            }
            call_helper(e, cx, helpers::DL_SYM);
            dpush_reg(e, RAX, d);
        }
        Inst::FfiCall(n) => {
            let n = *n as usize;
            assert!(n <= 8, "FfiCall arity above MAX_FFI_ARGS");
            for i in (0..n).rev() {
                dpop_rax(e, d);
                store_rtfield_scratch(e, i, RAX);
            }
            dpop_rax(e, d); // f
            // args: (rt, f, n)
            if cx.win {
                mov_reg_imm(e, R8, n as i64);
                mov_rr(e, RDX, RAX); // f
                mov_rr(e, RCX, R12); // rt
            } else {
                mov_reg_imm(e, RDX, n as i64);
                mov_rr(e, RSI, RAX); // f
                mov_rr(e, RDI, R12); // rt
            }
            call_helper(e, cx, helpers::FFI_CALL);
            dpush_reg(e, RAX, d);
        }
    }
}

fn branch_target(pc: usize, off: i32, body: &[Inst]) -> usize {
    let t = pc as i64 + 1 + off as i64;
    assert!(t >= 0 && (t as usize) < body.len(), "branch out of word body");
    t as usize
}

// ---------------------------------------------------------------------------
// stack checks (exact engine parity)
// ---------------------------------------------------------------------------

/// Require `bytes` bytes of data stack (underflow otherwise).
/// `bytes` must be a positive multiple of 8.
fn need_ds(e: &mut Emitter, d: &Dies, bytes: i8) {
    sub_imm8(e, R15, bytes);
    load_rtfield(e, RCX, rtoff::DS_BASE);
    cmp_rr(e, R15, RCX);
    jcc_label(e, CC_B, d.ds_under);
}

/// Pop one cell into rax (underflow-checked).
fn dpop_rax(e: &mut Emitter, d: &Dies) {
    need_ds(e, d, 8);
    load_disp8_r15(e, RAX, 0);
}

/// Pop two cells (underflow-checked); caller loads them afterwards.
fn dpop2(e: &mut Emitter, d: &Dies) {
    need_ds(e, d, 16);
}

/// Push a register (overflow-checked).
fn dpush_reg(e: &mut Emitter, reg: u8, d: &Dies) {
    load_rtfield(e, RDX, rtoff::DS_LIMIT);
    cmp_rr(e, R15, RDX);
    jcc_label(e, CC_AE, d.ds_over);
    store_disp8_r15(e, 0, reg);
    add_imm8(e, R15, 8);
}

/// Return-stack pop precondition (underflow otherwise): rsp must stay at
/// least one entry below the container's return address. That address sits
/// in the top slot of the region, at `RS_LIMIT - 8`; the -1 sentinel lives
/// just under it. Sizing the region so the sentinel is the 65536th entry
/// makes the overflow point match the engine exactly (65535 Forth
/// entries fit, the 65536th push dies).
fn rs_pop_check(e: &mut Emitter, d: &Dies) {
    load_rtfield(e, RCX, rtoff::RS_LIMIT);
    add_imm32(e, RCX, -8);
    cmp_rr(e, 4, RCX); // cmp rsp, rcx
    jcc_label(e, CC_AE, d.rs_under);
}

/// `addr` is in rsi, `len` is in rcx. Mirror of the engine's
/// `check_range(addr, len)`: negative addr dies with the addr; then
/// `addr + len > ram_len` dies with the addr (unsigned add).
fn range_check(e: &mut Emitter, d: &Dies) {
    test_rr(e, RSI, RSI);
    jcc_label(e, CC_S, d.mem); // js: negative sign flag -> out of bounds
    mov_rr(e, RAX, RCX);
    alu_rr(e, OP_ADD, RAX, RSI); // rax = len + addr (no wrap: both < 2^63)
    cmp_rr(e, RAX, R14);
    jcc_label(e, CC_A, d.mem); // unsigned > ram_len
}

// ---------------------------------------------------------------------------
// ABI arg setup
// ---------------------------------------------------------------------------

/// First arg = rt pointer.
fn arg0_rt(e: &mut Emitter, cx: &Cx) {
    if cx.win {
        mov_rr(e, RCX, R12);
    } else {
        mov_rr(e, RDI, R12);
    }
}

/// (rt, value-in-reg).
fn arg1_val(e: &mut Emitter, cx: &Cx, reg: u8) {
    arg0_rt(e, cx);
    if cx.win {
        mov_rr(e, RDX, reg);
    } else {
        mov_rr(e, RSI, reg);
    }
}

// ---------------------------------------------------------------------------
// helper call with dynamic alignment
// ---------------------------------------------------------------------------

/// `call [r12 + 8*slot]`, keeping rsp 16-aligned at the callee and
/// reserving the Win64 shadow space. r12-r15 survive (callee-saved);
/// rax/rcx/rdx/rsi/rdi/r8-r11 do not (caller-saved).
fn call_helper(e: &mut Emitter, cx: &Cx, slot: u32) {
    // rsp is parked in the runtime state (r12-relative): r12 is not
    // clobbered by the call sequence below (r12 is callee-saved, and the
    // `and rsp,-16` + `call` + `mov rsp,[r12+..]` sequence never changes it).
    e.u8(0x49); // REX.W+B: mov [r12 + PARK], rsp
    e.u8(0x89);
    e.u8(0xA4); // modrm(10, rsp, SIB)
    e.u8(0x24);
    e.bytes(&PARK_SP.to_le_bytes());
    and_rsp_neg16(e);
    if cx.win {
        sub_imm8(e, 4, 32); // shadow space
    }
    // call [r12 + disp32]
    e.u8(0x41);
    e.u8(0xFF);
    e.u8(0x94);
    e.u8(0x24);
    e.bytes(&((slot as u32) * 8).to_le_bytes());
    e.u8(0x49); // REX.W+B: mov rsp, [r12 + PARK]
    e.u8(0x8B);
    e.u8(0xA4); // modrm(10, rsp, SIB)
    e.u8(0x24);
    e.bytes(&PARK_SP.to_le_bytes());
}

// ---------------------------------------------------------------------------
// encoding helpers
// ---------------------------------------------------------------------------

fn rex(w: bool, r: bool, x: bool, b: bool) -> u8 {
    0x40 | ((w as u8) << 3) | ((r as u8) << 2) | ((x as u8) << 1) | b as u8
}

fn modrm(modf: u8, reg: u8, rm: u8) -> u8 {
    (modf << 6) | ((reg & 7) << 3) | (rm & 7)
}

/// modrm for register-operand encoding (mod=11).
fn rr(dst: u8, src: u8) -> u8 {
    modrm(0b11, src, dst)
}

/// REX for a two-register op: reg field = src, r/m field = dst.
fn rex2(w: bool, dst: u8, src: u8) -> u8 {
    rex(w, src >= 8, false, dst >= 8)
}

/// mov dst, src (64-bit).
fn mov_rr(e: &mut Emitter, dst: u8, src: u8) {
    e.u8(rex2(true, dst, src));
    e.u8(0x89);
    e.u8(rr(dst, src));
}

/// mov reg, imm (smallest encoding that fits).
fn mov_reg_imm(e: &mut Emitter, reg: u8, imm: i64) {
    if imm >= i32::MIN as i64 && imm <= i32::MAX as i64 {
        e.u8(rex(true, false, false, reg >= 8));
        e.u8(0xC7);
        e.u8(rr(reg, 0));
        e.bytes(&(imm as i32).to_le_bytes());
    } else {
        e.u8(rex(true, false, false, reg >= 8));
        e.u8(0xB8 + (reg & 7));
        e.bytes(&imm.to_le_bytes());
    }
}

/// mov reg, [r15 + disp8]   (REX.B for r15)
fn load_disp8_r15(e: &mut Emitter, reg: u8, disp: i8) {
    e.u8(rex(true, reg >= 8, false, true));
    e.u8(0x8B);
    e.u8(modrm(0b01, reg, 7));
    e.u8(disp as u8);
}

/// mov [r15 + disp8], reg
fn store_disp8_r15(e: &mut Emitter, disp: i8, src: u8) {
    e.u8(rex(true, src >= 8, false, true));
    e.u8(0x89);
    e.u8(modrm(0b01, src, 7));
    e.u8(disp as u8);
}

/// mov qword [r15 + disp8], imm32 (C7 /0 with disp8)
fn store_imm_r15(e: &mut Emitter, disp: i8, imm: i32) {
    e.u8(rex(true, false, false, true));
    e.u8(0xC7);
    e.u8(modrm(0b01, 0, 7));
    e.u8(disp as u8);
    e.bytes(&imm.to_le_bytes());
}

/// mov reg, [r12 + disp32]  (REX.B for r12, SIB required)
fn load_rtfield(e: &mut Emitter, reg: u8, off: u32) {
    e.u8(rex(true, reg >= 8, false, true));
    e.u8(0x8B);
    e.u8(modrm(0b10, reg, 0b100));
    e.u8(0x24);
    e.bytes(&off.to_le_bytes());
}

/// mov [r12 + SCRATCH + 8*i], reg
fn store_rtfield_scratch(e: &mut Emitter, i: usize, reg: u8) {
    let off = rtoff::SCRATCH + (i as u32) * 8;
    e.u8(rex(true, reg >= 8, false, true));
    e.u8(0x89);
    e.u8(modrm(0b10, reg, 0b100));
    e.u8(0x24);
    e.bytes(&off.to_le_bytes());
}

/// mov reg, [r13 + index]  (base=r13 via REX.B, index any gp reg).
/// mod=01 + disp8 0: with mod=00 a SIB base of 101 means "no base,
/// disp32" — r13 as a base requires the disp8 form.
fn load_index_r13(e: &mut Emitter, reg: u8, index: u8) {
    e.u8(rex(true, reg >= 8, index >= 8, true));
    e.u8(0x8B);
    e.u8(modrm(0b01, reg, 0b100));
    e.u8((index & 7) << 3 | R13_IDX); // SIB: scale=0, index, base=r13
    e.u8(0); // disp8 0 (forced by the r13-base encoding)
}

/// movzx ecx, byte [r13 + rax]  (mod=01 + disp8 0, see load_index_r13)
fn movzx_index_r13_rcx(e: &mut Emitter) {
    e.u8(rex(false, false, false, true));
    e.u8(0x0F);
    e.u8(0xB6);
    e.u8(modrm(0b01, RCX, 0b100));
    e.u8(RAX << 3 | R13_IDX); // SIB: index=rax, base=r13
    e.u8(0);
}

/// mov [r13 + index], rax  (mod=01 + disp8 0, see load_index_r13)
fn store_index_r13_rax(e: &mut Emitter, index: u8) {
    e.u8(rex(true, false, index >= 8, true));
    e.u8(0x89);
    e.u8(modrm(0b01, RAX, 0b100));
    e.u8((index & 7) << 3 | R13_IDX); // SIB: scale=0, index, base=r13
    e.u8(0);
}

/// mov [r13 + index], al  (mod=01 + disp8 0, see load_index_r13)
fn store_index_r13_al(e: &mut Emitter, index: u8) {
    e.u8(rex(false, false, index >= 8, true));
    e.u8(0x88);
    e.u8(modrm(0b01, RAX, 0b100));
    e.u8((index & 7) << 3 | R13_IDX); // SIB: scale=0, index, base=r13
    e.u8(0);
}

/// lea rax, [r13 + rsi]
fn lea_rax_r13_rsi(e: &mut Emitter) {
    e.u8(rex(true, false, false, true));
    e.u8(0x8D);
    e.u8(modrm(0b00, RAX, 0b100));
    e.u8((RSI & 7) << 3 | 5);
}

/// mov rax, [rsp]
fn load_rsp_rax(e: &mut Emitter) {
    e.u8(0x48);
    e.u8(0x8B);
    e.u8(0x04);
    e.u8(0x24);
}

/// mov [rsp], rax
fn store_rsp_rax(e: &mut Emitter) {
    e.u8(0x48);
    e.u8(0x89);
    e.u8(0x04);
    e.u8(0x24);
}

/// alu r/m64, r64 (opcodes 01/09/21/29/31/39)
fn alu_rr(e: &mut Emitter, op: u8, dst: u8, src: u8) {
    e.u8(rex2(true, dst, src));
    e.u8(op);
    e.u8(rr(dst, src));
}

/// imul dst, src (0F AF /r: DEST in reg field, src in r/m)
fn imul_rr(e: &mut Emitter, dst: u8, src: u8) {
    e.u8(rex2(true, dst, src));
    e.u8(0x0F);
    e.u8(0xAF);
    e.u8(modrm(0b11, dst, src));
}

fn xor_rr(e: &mut Emitter, dst: u8, src: u8) {
    alu_rr(e, 0x31, dst, src);
}

fn cmp_rr(e: &mut Emitter, dst: u8, src: u8) {
    alu_rr(e, OP_CMP, dst, src);
}

fn test_rr(e: &mut Emitter, a: u8, b: u8) {
    e.u8(rex2(true, a, b));
    e.u8(0x85);
    e.u8(rr(a, b));
}

fn sub_imm8(e: &mut Emitter, dst: u8, imm: i8) {
    e.u8(rex(true, false, false, dst >= 8));
    e.u8(0x83);
    e.u8(rr(dst, 5)); // /5 = sub
    e.u8(imm as u8);
}

fn add_imm8(e: &mut Emitter, dst: u8, imm: i8) {
    e.u8(rex(true, false, false, dst >= 8));
    e.u8(0x83);
    e.u8(rr(dst, 0)); // /0 = add
    e.u8(imm as u8);
}

fn add_imm32(e: &mut Emitter, dst: u8, imm: i32) {
    e.u8(rex(true, false, false, dst >= 8));
    e.u8(0x81);
    e.u8(rr(dst, 0));
    e.bytes(&imm.to_le_bytes());
}

fn and_rsp_neg16(e: &mut Emitter) {
    e.u8(0x48);
    e.u8(0x83);
    e.u8(0xE4);
    e.u8(0xF0);
}

fn sub_rsp_8(e: &mut Emitter) {
    e.u8(0x48);
    e.u8(0x83);
    e.u8(0xEC);
    e.u8(0x08);
}

fn add_rsp(e: &mut Emitter, imm: i8) {
    e.u8(0x48);
    e.u8(0x83);
    e.u8(0xC4);
    e.u8(imm as u8);
}

fn neg_reg(e: &mut Emitter, reg: u8) {
    e.u8(rex(true, false, false, reg >= 8));
    e.u8(0xF7);
    e.u8(rr(reg, 3)); // /3 = neg
}

fn cmp_reg_m1(e: &mut Emitter, reg: u8) {
    e.u8(rex(true, false, false, reg >= 8));
    e.u8(0x83);
    e.u8(rr(reg, 7)); // /7 = cmp, imm8
    e.u8(0xFF);
}

fn cmp_rcx_m1(e: &mut Emitter) {
    cmp_reg_m1(e, RCX);
}

/// mov rcx, r14 (ram_len into rcx). REX=4C (W + R), opcode 89 (mov r/m <- reg),
/// modrm = mod(11) reg(r14&7=6=110b) rm(rcx=1=001b) = 0b11_110_001 = 0xF1.
fn mov_rcx_r14(e: &mut Emitter) {
    e.u8(0x4C);
    e.u8(0x89);
    e.u8(0xF1);
}

fn shift_cl(e: &mut Emitter, ext: u8) {
    // shl/shr rax, cl — REX.W + D3 /ext
    e.u8(0x48);
    e.u8(0xD3);
    e.u8(rr(RAX, ext));
}

fn idiv_rcx(e: &mut Emitter) {
    e.u8(0x48);
    e.u8(0xF7);
    e.u8(rr(RCX, 7)); // /7 = idiv
}

fn jmp_label(e: &mut Emitter, label: u32) {
    e.u8(0xE9);
    e.fix(PatchKind::X86Rel32, PatchTarget::Label(label));
    e.u32le(0);
}

fn jcc_label(e: &mut Emitter, cc: u8, label: u32) {
    e.u8(0x0F);
    e.u8(0x80 + cc);
    e.fix(PatchKind::X86Rel32, PatchTarget::Label(label));
    e.u32le(0);
}

fn call_label(e: &mut Emitter, label: u32) {
    e.u8(0xE8);
    e.fix(PatchKind::X86Rel32, PatchTarget::Label(label));
    e.u32le(0);
}
