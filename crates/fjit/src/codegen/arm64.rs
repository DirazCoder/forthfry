//! aarch64 (arm64) instruction selector for the Forth IR.
//!
//! Register budget (see `mod.rs`): x25 = runtime state, x26 = ram_len,
//! x27 = RAM base, x28 = data stack pointer, sp = Forth return stack.
//! x18 is never touched (Windows reserves it for the TEB).
//!
//! Return-stack frames are 16 bytes each (`sub sp, sp, #16`): sp stays
//! 16-byte aligned at every helper call, matching the AAPCS64 contract
//! without any dynamic realignment. The region holds exactly 65536
//! Forth/sentinel entries plus one container frame (see `fjit::run`'s
//! region sizing — the extra frame is what makes the overflow point
//! engine-exact at 65535 Forth entries). The frame's payload (return
//! address or `>R` value) lives at `[sp, #8]`.
//!
//! Helper calls are `mov x0, x25; ldr x16, [x25, #8*idx]; blr x16` —
//! x0-x7 hold up to 8 arguments, and x25-x28 (callee-saved) survive.
//!
//! Error-tail convention: jumps to `die_mem` carry the offending address
//! in **x0**.

use super::{helpers, rtoff, Emitter, PatchKind, PatchTarget, Target};
use forth_core::ir::{Inst, Program};

// Registers.
const X0: u8 = 0;
const X1: u8 = 1;
const X2: u8 = 2;
const X3: u8 = 3;
const X4: u8 = 4;
const X16: u8 = 16;
const X25: u8 = 25;
const X26: u8 = 26;
const X27: u8 = 27;
const X28: u8 = 28;
const SP: u8 = 31;

// Condition codes.
const EQ: u8 = 0;
const NE: u8 = 1;
const MI: u8 = 4; // negative (sign flag)
const HI: u8 = 8; // unsigned >
const LS: u8 = 9; // unsigned <=
const LO: u8 = 3; // unsigned <
const HS: u8 = 2; // unsigned >=
const LT: u8 = 11; // signed <
const GT: u8 = 12; // signed >

// Return-stack frame size (16 bytes: keeps sp 16-byte aligned always).
const RS_FRAME: u32 = 16;

struct Dies {
    ds_under: u32,
    ds_over: u32,
    rs_under: u32,
    rs_over: u32,
    div0: u32,
    mem: u32,
    oom: u32,
}

// ---------------------------------------------------------------------------
// entry stub
// ---------------------------------------------------------------------------

pub fn entry_stub(e: &mut Emitter, program: &Program) {
    // The caller did `blr code_base`; lr is the container's return address.
    // Frame it first, then push the engine's -1 SENTINEL frame on top —
    // top-level `R@` must read -1 and popping it must raise `return stack
    // underflow`, exactly like the engine. The entry word's trailing Ret
    // (special-cased for word 0 below) skips the sentinel frame and
    // returns through the container frame.
    sub_sp_imm(e, RS_FRAME);
    str_x30_sp8(e);
    movn(e, X16, 0); // x16 = -1
    sub_sp_imm(e, RS_FRAME);
    str_sp_off(e, 8, X16);
    b_label(e, program.entry as u32);
}

// ---------------------------------------------------------------------------
// driver
// ---------------------------------------------------------------------------

pub fn emit(e: &mut Emitter, program: &Program, _target: Target, live: &[bool]) {
    let dies = Dies {
        ds_under: e.label(),
        ds_over: e.label(),
        rs_under: e.label(),
        rs_over: e.label(),
        div0: e.label(),
        mem: e.label(),
        oom: e.label(),
    };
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
            emit_inst(e, &dies, inst, w, pc, body, &inst_lab);
        }
    }

    emit_die_tails(e, &dies);
}

fn emit_die_tails(e: &mut Emitter, dies: &Dies) {
    e.bind(dies.ds_under);
    tail(e, helpers::DIE_DS_UNDER, false);
    e.bind(dies.ds_over);
    tail(e, helpers::DIE_DS_OVER, false);
    e.bind(dies.rs_under);
    tail(e, helpers::DIE_RS_UNDER, false);
    e.bind(dies.rs_over);
    tail(e, helpers::DIE_RS_OVER, false);
    e.bind(dies.div0);
    tail(e, helpers::DIE_DIV0, false);
    e.bind(dies.mem);
    tail(e, helpers::DIE_MEM, true); // address in x0 -> x1
    e.bind(dies.oom);
    tail(e, helpers::DIE_OOM, false);
}

fn tail(e: &mut Emitter, slot: u32, addr_in_x0: bool) {
    if addr_in_x0 {
        mov_rr(e, X1, X0); // x1 = addr
    }
    mov_rr(e, X0, X25); // x0 = rt
    call_helper(e, slot);
    brk(e);
}

// ---------------------------------------------------------------------------
// per-instruction lowering
// ---------------------------------------------------------------------------

fn emit_inst(
    e: &mut Emitter,
    d: &Dies,
    inst: &Inst,
    w: usize,
    pc: usize,
    body: &[Inst],
    inst_lab: &Vec<Vec<u32>>,
) {
    match inst {
        Inst::Push(n) => {
            mov_imm(e, X0, *n);
            dpush_reg(e, X0, d);
        }
        Inst::Dup => {
            ds_min_check(e, d, 8);
            ldr_r15_pre(e, X0, 8); // x0 = [x28 + 8]
            dpush_reg(e, X0, d);
        }
        Inst::Drop => {
            dpop_reg(e, X0, d);
        }
        // need_ds pops the cells (x28 -= N); the values still live at
        // [x28 .. x28 + N). Read, shuffle in place, restore the depth.
        Inst::Swap => {
            need_ds(e, d, 16); // a at 0, b at 8
            ldr_x28_off(e, X0, 8); // b
            ldr_x28_off(e, X1, 0); // a
            str_x28_off(e, 8, X1);
            str_x28_off(e, 0, X0); // ( -- b a )
            add_imm(e, X28, X28, 16);
        }
        Inst::Over => {
            need_ds(e, d, 16); // a at 0, b at 8
            ldr_x28_off(e, X0, 0); // a (deepest)
            add_imm(e, X28, X28, 16); // restore a b
            dpush_reg(e, X0, d); // ( -- a b a )
        }
        Inst::Rot => {
            need_ds(e, d, 24);
            // [0]=a [8]=b [16]=c -> b c a
            ldr_x28_off(e, X0, 0); // a
            ldr_x28_off(e, X1, 8); // b
            ldr_x28_off(e, X2, 16); // c
            str_x28_off(e, 0, X1);
            str_x28_off(e, 8, X2);
            str_x28_off(e, 16, X0); // ( -- b c a )
            add_imm(e, X28, X28, 24);
        }
        Inst::ToR => {
            dpop_reg(e, X0, d);
            rs_push_check(e, d);
            sub_sp_imm(e, RS_FRAME);
            str_sp_off(e, 8, X0);
        }
        Inst::FromR => {
            rs_pop_check(e, d);
            ldr_sp_off(e, X0, 8);
            add_sp_imm(e, RS_FRAME);
            dpush_reg(e, X0, d);
        }
        Inst::FetchR => {
            rs_pop_check(e, d);
            ldr_sp_off(e, X0, 8);
            dpush_reg(e, X0, d);
        }
        Inst::Add | Inst::Sub | Inst::Mul | Inst::And | Inst::Or | Inst::Xor | Inst::Shl
        | Inst::Shr => {
            need_ds(e, d, 16);
            ldr_x28_off(e, X0, 0); // a
            ldr_x28_off(e, X1, 8); // b
            match inst {
                Inst::Add => add_rr(e, X0, X0, X1),
                Inst::Sub => sub_rr(e, X0, X0, X1),
                Inst::Mul => madd_xzr(e, X0, X0, X1),
                Inst::And => and_rr(e, X0, X0, X1),
                Inst::Or => orr_rr(e, X0, X0, X1),
                Inst::Xor => eor_rr(e, X0, X0, X1),
                Inst::Shl => lslv(e, X0, X0, X1),
                Inst::Shr => lsrv(e, X0, X0, X1),
                _ => unreachable!(),
            }
            str_x28_off(e, 0, X0);
            add_imm(e, X28, X28, 8); // net: 2 popped, 1 pushed
        }
        Inst::Div | Inst::Mod => {
            // Engine order: pop b, zero check, pop a, then divide.
            dpop_reg(e, X1, d); // b
            cbz_label(e, X1, d.div0);
            dpop_reg(e, X0, d); // a
            let idiv = e.label();
            let done = e.label();
            mov_imm(e, X16, i64::MIN);
            cmp_rr(e, X0, X16);
            bcond_label(e, NE, idiv);
            cmn_imm1(e, X1);
            bcond_label(e, NE, idiv);
            match inst {
                Inst::Div => mov_rr(e, X2, X0), // quotient wraps to MIN
                Inst::Mod => movz(e, X2, 0),   // remainder wraps to 0
                _ => unreachable!(),
            }
            b_label(e, done);
            e.bind(idiv);
            sdiv(e, X3, X0, X1);
            match inst {
                Inst::Div => mov_rr(e, X2, X3),
                Inst::Mod => msub(e, X2, X1, X3, X0), // a - b*q
                _ => unreachable!(),
            }
            e.bind(done);
            str_x28_off(e, 0, X2);
            add_imm(e, X28, X28, 8); // net: 2 (or 1) popped, 1 pushed
        }
        Inst::Eq | Inst::Lt | Inst::Gt => {
            need_ds(e, d, 16);
            ldr_x28_off(e, X0, 0); // a
            ldr_x28_off(e, X1, 8); // b
            cmp_rr(e, X0, X1);
            let done = e.label();
            let cond = match inst {
                Inst::Eq => EQ,
                Inst::Lt => LT,
                _ => GT,
            };
            movn(e, X2, 0); // x2 = -1
            bcond_label(e, cond, done);
            movz(e, X2, 0);
            e.bind(done);
            str_x28_off(e, 0, X2);
            add_imm(e, X28, X28, 8); // net: 2 (or 1) popped, 1 pushed
        }
        Inst::ZeroEq => {
            dpop_reg(e, X0, d);
            let done = e.label();
            movn(e, X2, 0); // -1
            cbz_label(e, X0, done);
            movz(e, X2, 0);
            e.bind(done);
            str_x28_off(e, 0, X2);
            add_imm(e, X28, X28, 8); // net: 2 (or 1) popped, 1 pushed
        }
        Inst::Load64 => {
            dpop_reg(e, X0, d); // addr (kept in x0 for the die path)
            sub_imm(e, X16, X26, 8);
            cmp_rr(e, X0, X16);
            bcond_label(e, HI, d.mem);
            ldr_index(e, X1, X27, X0);
            dpush_reg(e, X1, d);
        }
        Inst::Load8 => {
            dpop_reg(e, X0, d);
            sub_imm(e, X16, X26, 1);
            cmp_rr(e, X0, X16);
            bcond_label(e, HI, d.mem);
            ldrb_index(e, X1, X27, X0);
            dpush_reg(e, X1, d);
        }
        // Forth ( x addr -- ): addr is the TOP cell ([x28+8] after the
        // pop), x the deeper one ([x28+0]).
        Inst::Store64 => {
            need_ds(e, d, 16);
            ldr_x28_off(e, X0, 8); // addr (top)
            ldr_x28_off(e, X1, 0); // val (deep)
            sub_imm(e, X16, X26, 8);
            cmp_rr(e, X0, X16);
            bcond_label(e, HI, d.mem);
            str_index(e, X1, X27, X0);
        }
        Inst::Store8 => {
            need_ds(e, d, 16);
            ldr_x28_off(e, X0, 8); // addr (top)
            ldr_x28_off(e, X1, 0); // val (deep)
            sub_imm(e, X16, X26, 1);
            cmp_rr(e, X0, X16);
            bcond_label(e, HI, d.mem);
            strb_index(e, X1, X27, X0);
        }
        Inst::Call(callee) => {
            rs_push_check(e, d);
            // Build the frame: return address = instruction after the `b`.
            adr_x16_plus(e, 16);
            sub_sp_imm(e, RS_FRAME);
            str_sp_off(e, 8, X16);
            b_label(e, *callee as u32);
        }
        Inst::Ret => {
            if w == 0 {
                // Word 0 is `(main)`, which nothing ever calls: every Ret
                // in it executes at top level with the sentinel frame on
                // top of the container's return frame. Skip the sentinel,
                // pop the container frame and branch through it — the
                // engine's "Ret popped the sentinel, program over".
                ldr_sp_off(e, X16, 24); // payload of the container frame
                add_sp_imm(e, 2 * RS_FRAME);
                br_x16(e);
            } else {
                rs_pop_check(e, d);
                ldr_sp_off(e, X16, 8);
                add_sp_imm(e, RS_FRAME);
                br_x16(e);
            }
        }
        Inst::Branch(o) => {
            let t = branch_target(pc, *o, body);
            b_label(e, inst_lab[w][t]);
        }
        Inst::ZeroBranch(o) => {
            dpop_reg(e, X0, d);
            let t = branch_target(pc, *o, body);
            cbz_label(e, X0, inst_lab[w][t]);
        }
        Inst::Emit => {
            dpop_reg(e, X0, d);
            mov_rr(e, X1, X0); // c
            mov_rr(e, X0, X25); // rt
            call_helper(e, helpers::EMIT);
        }
        Inst::Key => {
            mov_rr(e, X0, X25);
            call_helper(e, helpers::KEY);
            dpush_reg(e, X0, d);
        }
        Inst::Bye => {
            mov_rr(e, X0, X25);
            call_helper(e, helpers::BYE);
            brk(e);
        }
        Inst::OpenFile => {
            need_ds(e, d, 24);
            ldr_x28_off(e, X0, 0); // addr
            ldr_x28_off(e, X2, 8); // len
            ldr_x28_off(e, X4, 16); // mode
            range_check(e, d); // (x0 = addr, x2 = len)
            add_rr(e, X1, X27, X0); // ptr
            mov_rr(e, X3, X4); // mode -> x3
            mov_rr(e, X0, X25); // rt
            // args: (rt, ptr, len, mode) = (x0, x1, x2, x3)
            call_helper(e, helpers::OPEN_FILE);
            dpush_reg(e, X0, d);
        }
        Inst::ReadFile | Inst::WriteFile => {
            need_ds(e, d, 24);
            ldr_x28_off(e, X1, 0); // fd
            ldr_x28_off(e, X0, 8); // addr
            ldr_x28_off(e, X3, 16); // len
            range_check_x3(e, d); // (x0 = addr, x3 = len)
            add_rr(e, X2, X27, X0); // buf
            mov_rr(e, X0, X25); // rt
            // args: (rt, fd, buf, len) = (x0, x1, x2, x3)
            let slot = match inst {
                Inst::ReadFile => helpers::READ_FILE,
                _ => helpers::WRITE_FILE,
            };
            call_helper(e, slot);
            dpush_reg(e, X0, d);
        }
        Inst::CloseFile => {
            dpop_reg(e, X0, d);
            mov_rr(e, X1, X0); // fd
            mov_rr(e, X0, X25);
            call_helper(e, helpers::CLOSE_FILE);
        }
        Inst::Alloc => {
            dpop_reg(e, X0, d);
            mov_rr(e, X1, X0); // n
            mov_rr(e, X0, X25);
            call_helper(e, helpers::ALLOC);
            ldr_rtfield(e, X26, rtoff::RAM_LEN); // reload ram_len
            cmn_imm1(e, X0);
            bcond_label(e, EQ, d.oom);
            dpush_reg(e, X0, d);
        }
        Inst::Free => {
            dpop_reg(e, X0, d);
        }
        Inst::DlOpen => {
            need_ds(e, d, 16);
            ldr_x28_off(e, X0, 0); // addr
            ldr_x28_off(e, X2, 8); // len
            range_check(e, d);
            add_rr(e, X1, X27, X0); // ptr
            mov_rr(e, X0, X25);
            // args: (rt, ptr, len) = (x0, x1, x2)
            call_helper(e, helpers::DL_OPEN);
            dpush_reg(e, X0, d);
        }
        Inst::DlSym => {
            need_ds(e, d, 24);
            ldr_x28_off(e, X1, 0); // handle
            ldr_x28_off(e, X0, 8); // addr
            ldr_x28_off(e, X3, 16); // len
            range_check_x3(e, d);
            add_rr(e, X2, X27, X0); // ptr
            mov_rr(e, X0, X25);
            // args: (rt, handle, ptr, len) = (x0, x1, x2, x3)
            call_helper(e, helpers::DL_SYM);
            dpush_reg(e, X0, d);
        }
        Inst::FfiCall(n) => {
            let n = *n as usize;
            assert!(n <= 8, "FfiCall arity above MAX_FFI_ARGS");
            for i in (0..n).rev() {
                dpop_reg(e, X0, d);
                str_rtfield(e, rtoff::SCRATCH + (i as u32) * 8, X0);
            }
            dpop_reg(e, X0, d); // f
            mov_rr(e, X1, X0);
            mov_imm(e, X2, n as i64);
            mov_rr(e, X0, X25);
            call_helper(e, helpers::FFI_CALL);
            dpush_reg(e, X0, d);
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

/// Require `bytes` of data stack (multiple of 8), consuming them.
fn need_ds(e: &mut Emitter, d: &Dies, bytes: u32) {
    sub_imm(e, X28, X28, bytes);
    ldr_rtfield(e, X16, rtoff::DS_BASE);
    cmp_rr(e, X28, X16);
    bcond_label(e, LO, d.ds_under);
}

/// Require at least `bytes` of data stack WITHOUT consuming (for Dup).
fn ds_min_check(e: &mut Emitter, d: &Dies, bytes: u32) {
    ldr_rtfield(e, X16, rtoff::DS_BASE);
    add_imm(e, X16, X16, bytes);
    cmp_rr(e, X28, X16);
    bcond_label(e, LO, d.ds_under); // x28 < base+bytes: not enough cells
}

fn dpop_reg(e: &mut Emitter, reg: u8, d: &Dies) {
    need_ds(e, d, 8);
    ldr_x28_off(e, reg, 0);
}

fn dpush_reg(e: &mut Emitter, reg: u8, d: &Dies) {
    ldr_rtfield(e, X16, rtoff::DS_LIMIT);
    cmp_rr(e, X28, X16);
    bcond_label(e, HS, d.ds_over);
    str_x28_off(e, 0, reg);
    add_imm(e, X28, X28, 8);
}

fn rs_push_check(e: &mut Emitter, d: &Dies) {
    ldr_rtfield(e, X16, rtoff::RS_BASE);
    cmp_sp(e, X16);
    bcond_label(e, LS, d.rs_over); // sp <= base: region full
}

fn rs_pop_check(e: &mut Emitter, d: &Dies) {
    ldr_rtfield(e, X16, rtoff::RS_LIMIT);
    sub_imm(e, X16, X16, RS_FRAME);
    cmp_sp(e, X16);
    bcond_label(e, HS, d.rs_under); // sp >= limit-16: only the container
    // frame remains — popping it means the sentinel is long gone.
}

/// addr in x0, len in x2. Negative addr dies; addr+len > ram_len dies.
fn range_check(e: &mut Emitter, d: &Dies) {
    range_check_len_in(e, d, X2);
}

/// addr in x0, len in x3 (the ReadFile/WriteFile/DlSym shape).
fn range_check_x3(e: &mut Emitter, d: &Dies) {
    range_check_len_in(e, d, X3);
}

fn range_check_len_in(e: &mut Emitter, d: &Dies, len: u8) {
    tst_x0(e);
    bcond_label(e, MI, d.mem); // negative -> out of bounds
    add_rr(e, X16, X0, len);
    cmp_rr(e, X16, X26);
    bcond_label(e, HI, d.mem); // unsigned > ram_len
}

// ---------------------------------------------------------------------------
// encoding helpers
// ---------------------------------------------------------------------------

fn w32(e: &mut Emitter, word: u32) {
    e.u32le(word);
}

/// mov xd, xn (alias of ORR xd, xzr, xn)
fn mov_rr(e: &mut Emitter, rd: u8, rn: u8) {
    w32(e, 0xAA0003E0 | ((rn as u32) << 5) | rd as u32);
}

/// movz xd, #imm16 [lsl #16*hw]
fn movz(e: &mut Emitter, rd: u8, imm: u16) {
    w32(e, 0xD2800000 | ((imm as u32) << 5) | rd as u32);
}

/// movn xd, #imm16 (== mov xd, #~imm)
fn movn(e: &mut Emitter, rd: u8, imm: u16) {
    w32(e, 0x92800000 | ((imm as u32) << 5) | rd as u32);
}

/// Full 64-bit immediate: movz at the highest non-zero chunk, movk below.
fn mov_imm(e: &mut Emitter, rd: u8, val: i64) {
    let v = val as u64;
    if v == 0 {
        movz(e, rd, 0);
        return;
    }
    if v == u64::MAX {
        movn(e, rd, 0);
        return;
    }
    let chunks = [(v & 0xFFFF) as u16, ((v >> 16) & 0xFFFF) as u16, ((v >> 32) & 0xFFFF) as u16, ((v >> 48) & 0xFFFF) as u16];
    let mut hi = 3;
    while hi > 0 && chunks[hi] == 0 {
        hi -= 1;
    }
    // movz with hw = hi
    w32(e, 0xD2800000 | ((hi as u32) << 21) | ((chunks[hi] as u32) << 5) | rd as u32);
    for i in (0..hi).rev() {
        if chunks[i] != 0 {
            // movk with hw = i
            w32(e, 0xF2800000 | ((i as u32) << 21) | ((chunks[i] as u32) << 5) | rd as u32);
        }
    }
}

/// ldr xt, [x28 + off] (off multiple of 8, 0..=32760)
fn ldr_x28_off(e: &mut Emitter, rt: u8, off: u32) {
    w32(e, 0xF9400000 | ((off / 8) << 10) | (X28 as u32) << 5 | rt as u32);
}

/// str xt, [x28 + off]
fn str_x28_off(e: &mut Emitter, off: u32, rt: u8) {
    w32(e, 0xF9000000 | ((off / 8) << 10) | (X28 as u32) << 5 | rt as u32);
}

/// ldr x0, [x28 + 8] literal pattern used by Dup.
fn ldr_r15_pre(e: &mut Emitter, rt: u8, off: u32) {
    ldr_x28_off(e, rt, off);
}

/// ldr xt, [x25 + off] (runtime-state field)
fn ldr_rtfield(e: &mut Emitter, rt: u8, off: u32) {
    w32(e, 0xF9400000 | ((off / 8) << 10) | (X25 as u32) << 5 | rt as u32);
}

/// str xt, [x25 + off]
fn str_rtfield(e: &mut Emitter, off: u32, rt: u8) {
    w32(e, 0xF9000000 | ((off / 8) << 10) | (X25 as u32) << 5 | rt as u32);
}

/// ldr xt, [sp + off]
fn ldr_sp_off(e: &mut Emitter, rt: u8, off: u32) {
    w32(e, 0xF9400000 | ((off / 8) << 10) | (SP as u32) << 5 | rt as u32);
}

/// str xt, [sp + off]
fn str_sp_off(e: &mut Emitter, off: u32, rt: u8) {
    w32(e, 0xF9000000 | ((off / 8) << 10) | (SP as u32) << 5 | rt as u32);
}

/// ldr xt, [xn + xm] (register offset, 64-bit)
fn ldr_index(e: &mut Emitter, rt: u8, rn: u8, rm: u8) {
    w32(e, 0xF8607800 | ((rm as u32) << 16) | ((rn as u32) << 5) | rt as u32);
}

/// ldrb wt, [xn + xm] (zero-extends to 64)
fn ldrb_index(e: &mut Emitter, rt: u8, rn: u8, rm: u8) {
    w32(e, 0x38607800 | ((rm as u32) << 16) | ((rn as u32) << 5) | rt as u32);
}

/// str xt, [xn + xm]
fn str_index(e: &mut Emitter, rt: u8, rn: u8, rm: u8) {
    w32(e, 0xF8207800 | ((rm as u32) << 16) | ((rn as u32) << 5) | rt as u32);
}

/// strb wt, [xn + xm]
fn strb_index(e: &mut Emitter, rt: u8, rn: u8, rm: u8) {
    w32(e, 0x38207800 | ((rm as u32) << 16) | ((rn as u32) << 5) | rt as u32);
}

/// str x30, [sp, #8]
fn str_x30_sp8(e: &mut Emitter) {
    w32(e, 0xF9000000 | ((8 / 8) << 10) | (SP as u32) << 5 | 30);
}

fn add_rr(e: &mut Emitter, rd: u8, rn: u8, rm: u8) {
    w32(e, 0x8B000000 | ((rm as u32) << 16) | ((rn as u32) << 5) | rd as u32);
}

fn sub_rr(e: &mut Emitter, rd: u8, rn: u8, rm: u8) {
    w32(e, 0xCB000000 | ((rm as u32) << 16) | ((rn as u32) << 5) | rd as u32);
}

fn add_imm(e: &mut Emitter, rd: u8, rn: u8, imm: u32) {
    assert!(imm < 4096);
    w32(e, 0x91000000 | (imm << 10) | ((rn as u32) << 5) | rd as u32);
}

fn sub_imm(e: &mut Emitter, rd: u8, rn: u8, imm: u32) {
    assert!(imm < 4096);
    w32(e, 0xD1000000 | (imm << 10) | ((rn as u32) << 5) | rd as u32);
}

/// madd xd, xn, xm, xzr (multiply)
fn madd_xzr(e: &mut Emitter, rd: u8, rn: u8, rm: u8) {
    w32(e, 0x9B0007E0 | ((rm as u32) << 16) | ((rn as u32) << 5) | rd as u32);
}

/// msub xd, xn, xm, xa: xd = xa - xn*xm
fn msub(e: &mut Emitter, rd: u8, rn: u8, rm: u8, ra: u8) {
    w32(e, 0x9B208000 | ((rm as u32) << 16) | ((ra as u32) << 10) | ((rn as u32) << 5) | rd as u32);
}

fn and_rr(e: &mut Emitter, rd: u8, rn: u8, rm: u8) {
    w32(e, 0x8A000000 | ((rm as u32) << 16) | ((rn as u32) << 5) | rd as u32);
}

fn orr_rr(e: &mut Emitter, rd: u8, rn: u8, rm: u8) {
    w32(e, 0xAA000000 | ((rm as u32) << 16) | ((rn as u32) << 5) | rd as u32);
}

fn eor_rr(e: &mut Emitter, rd: u8, rn: u8, rm: u8) {
    w32(e, 0xCA000000 | ((rm as u32) << 16) | ((rn as u32) << 5) | rd as u32);
}

fn lslv(e: &mut Emitter, rd: u8, rn: u8, rm: u8) {
    w32(e, 0x9AC02000 | ((rm as u32) << 16) | ((rn as u32) << 5) | rd as u32);
}

fn lsrv(e: &mut Emitter, rd: u8, rn: u8, rm: u8) {
    w32(e, 0x9AC02400 | ((rm as u32) << 16) | ((rn as u32) << 5) | rd as u32);
}

fn sdiv(e: &mut Emitter, rd: u8, rn: u8, rm: u8) {
    w32(e, 0x9AC00C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | rd as u32);
}

/// cmp xn, xm = subs xzr, xn, xm
fn cmp_rr(e: &mut Emitter, rn: u8, rm: u8) {
    w32(e, 0xEB00001F | ((rm as u32) << 16) | ((rn as u32) << 5));
}

/// cmp sp, x16
fn cmp_sp(e: &mut Emitter, rm: u8) {
    w32(e, 0xEB00001F | ((rm as u32) << 16) | ((SP as u32) << 5));
}

/// tst x0, x0 = ands xzr, x0, x0
fn tst_x0(e: &mut Emitter) {
    w32(e, 0x6A00001F);
}

/// cmn xt, #1 == "is xt == -1?"
fn cmn_imm1(e: &mut Emitter, rn: u8) {
    w32(e, 0xB100001F | (1 << 10) | ((rn as u32) << 5));
}

fn sub_sp_imm(e: &mut Emitter, imm: u32) {
    w32(e, 0xD1000000 | (imm << 10) | ((SP as u32) << 5) | SP as u32);
}

fn add_sp_imm(e: &mut Emitter, imm: u32) {
    w32(e, 0x91000000 | (imm << 10) | ((SP as u32) << 5) | SP as u32);
}

/// adr x16, .+imm (imm must be a small positive multiple of 4)
fn adr_x16_plus(e: &mut Emitter, imm: u32) {
    let immlo = imm & 3;
    let immhi = imm >> 2;
    w32(e, 0x10000000 | (immlo << 29) | (immhi << 5) | X16 as u32);
}

fn b_label(e: &mut Emitter, label: u32) {
    w32(e, 0x14000000);
    e.fix(PatchKind::ArmB { bl: false }, PatchTarget::Label(label));
}

fn bcond_label(e: &mut Emitter, cond: u8, label: u32) {
    w32(e, 0x54000000 | cond as u32);
    e.fix(PatchKind::ArmBcond { cond }, PatchTarget::Label(label));
}

fn cbz_label(e: &mut Emitter, rt: u8, label: u32) {
    w32(e, 0xB4000000 | rt as u32);
    e.fix(PatchKind::ArmCbz { nz: false }, PatchTarget::Label(label));
}

fn br_x16(e: &mut Emitter) {
    w32(e, 0xD61F0000 | ((X16 as u32) << 5));
}

fn call_helper(e: &mut Emitter, slot: u32) {
    // ldr x16, [x25 + 8*slot]; blr x16
    w32(e, 0xF9400000 | ((slot * 8 / 8) << 10) | ((X25 as u32) << 5) | X16 as u32);
    w32(e, 0xD63F0000 | ((X16 as u32) << 5));
}

fn brk(e: &mut Emitter) {
    w32(e, 0xD4200020); // brk #1 — unreachable backstop
}
