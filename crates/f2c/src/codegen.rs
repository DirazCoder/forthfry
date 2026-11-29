//! Translates forth-core IR into a single standalone, dependency-free C99
//! source file — the backend that hands the last mile to a real C
//! compiler, exactly the trade `bf2c` makes in the brainfry workspace
//! this toolchain is modeled on: gcc/clang at -O2 spend decades of
//! register allocation, inlining and loop optimization on the program,
//! and C runs everywhere such a compiler exists. The output is plain
//! C99 (no GNU extensions), so MSVC, tcc and cross toolchains accept
//! it too.
//!
//! ## Shape of the output
//!
//! One `static void wN(void)` per Forth word (word 0 is always
//! `(main)`), called by name from `main()` and from every `Call`
//! instruction. Forth word calls become real C recursion, so the C
//! stack *is* the return-address stack.
//!
//! Words the program can never reach are never emitted at all: `Call`
//! is the IR's only cross-word instruction, so the transitive closure
//! of `Call` targets from the entry word is the exact live set, and the
//! ~30 prelude words a hello-world doesn't call vanish instead of
//! compiling into `static` functions GCC flags under `-Wall` (a
//! dropped-live bug would be loud — a missing C symbol — never silent
//! misbehavior). The same discipline gates every runtime helper, down
//! to the `st`/`sp` and `rs`/`rp` globals, so the emitted file is
//! warning-clean under `-Wall -Wextra`.
//!
//! The user `>R`/`R>`/`R@` values live in a separate `rs` array, NOT on
//! the C stack. That split is sound because the front end guarantees
//! `>R`/`R>` pairs balance within a single word body — the prelude's
//! `DO ... LOOP` juggling is all inlined with `POSTPONE`, never called
//! across a word boundary. (It also means a program that combines
//! extreme call depth with extreme `>R` depth gets 65536+65536 of
//! budget instead of the reference's shared 65536; such mixes are
//! outside the contract, as `DESIGN.md` marks `>R` abuse UB anyway.)
//!
//! Within a word, IR branches (`Branch`/`ZeroBranch`, targets computed
//! as `pc + 1 + offset`) lower to `goto` on per-instruction labels
//! `L<word>_<index>`. Only instructions that are actual branch targets
//! get labels; everything else falls through naturally. A branch whose
//! target falls outside the body — impossible for front-end IR, but
//! the optimizer's DCE is the authority here, not optimism — lowers to
//! `die("invalid return address")`, the exact behavior of the software
//! engines when `pc` walks past a body.
//!
//! ## Byte-exactness discipline
//!
//! Every observable is pinned to the reference interpreter:
//!
//! * Wrapping arithmetic is emitted through `uint64_t` casts, so
//!   two's-complement wrap is guaranteed by the C standard, not by
//!   "-fwrapv happens to be on". `INT64_MIN / -1` and `INT64_MIN % -1`
//!   are guarded explicitly (Rust's `wrapping_div`/`wrapping_rem` trap
//!   on x86 otherwise).
//! * Every pop checks underflow and every push checks overflow, in the
//!   same order `Engine::run` does (an op that pops two pops `b` first;
//!   `Dup` pops once and pushes twice so its overflow fires on the
//!   second push, exactly like the `Vec` engine).
//! * `>`/`<`/`=`/`0=` push -1/0; `RSHIFT` is a logical shift on the
//!   bit pattern; shift counts are masked with `& 63`.
//! * Runtime errors print `runtime error: <text>` with the exact texts
//!   in `errors.rs`, stdout is flushed BEFORE the error line is
//!   written... except the reference actually writes the error first
//!   and flushes its buffers in the host's `Drop` right after; since
//!   stdout and stderr are separate streams, both orders produce the
//!   same bytes per stream, so `die` flushes in reference order.
//! * All program output funnels through 64 KiB buffers that mirror the
//!   reference `StdioHost` byte for byte: `EMIT` and fd-1 `WRITE-FILE`
//!   share one stdout buffer (so their relative order is program
//!   order), fd-2 writes share a stderr buffer, both spill at 64 KiB,
//!   before any stdin read, and at exit.
//! * The file-descriptor table replicates `StdioHost`: slots 0..2 are
//!   reserved for the standard streams (never handed out), the first
//!   real `OPEN-FILE` lands in slot 3, freed slots are reused, and
//!   `CLOSE-FILE` only frees slots >= 3.
//! * Paths handed to `open`/`dlopen` go through the same lossy UTF-8
//!   replacement `String::from_utf8_lossy` performs (the WHATWG
//!   one-FFFD-per-maximal-subpart algorithm), because that is what the
//!   engine feeds the OS.
//!
//! ## Frame discipline
//!
//! Word functions carry at most a handful of `int64_t t0..tN`
//! temporaries (counted per body: `FfiCall(8)` needs nine, `Rot` three,
//! most ops one or two), declared once per function. That keeps -O0
//! frames tiny enough that a 65536-deep recursion still fits in the
//! default 8 MiB stack: the depth budget is enforced by a `depth`
//! counter prologue (`++depth > 65536`), which matches `finterp`'s
//! capacity exactly — the reference's return stack starts with one
//! sentinel entry, so it admits 65535 nested calls below `main`; `w0`
//! entering at depth 1 and dying at depth 65537 admits the same 65535
//! nested calls below it. The `depth--` emitted at every `Ret` also
//! sits after every call site, which deliberately blocks tail-call
//! optimization: a tail call would skip the decrement and double-count
//! the budget.
//!
//! ## Not replicated (and why)
//!
//! * `ALLOC` grows RAM with `realloc` (contents preserved, extension
//!   zeroed — same as `Vec::resize(…, 0)`). A realloc failure dies with
//!   `out of memory` where the reference would abort on OOM; both are
//!   unreachable before the 1 GiB cap in practice.
//! * The fd table is a fixed 1024 slots where the reference's `Vec`
//!   grows; the OS open-file limit (typically 1024) fails first.
//! * The generated code assumes `intptr_t` round-trips pointers (true
//!   on every hosted target this is meant for).

use forth_core::ir::{limits, Inst, Program};
use std::fmt::Write as _;

/// Emit the complete C99 translation unit for `program`.
pub fn generate(program: &Program, source_name: &str) -> String {
    // Dead-word elimination first: a word can only ever run through a
    // `Call`, and `Call`s only live inside word bodies, so the live set is
    // the transitive closure of Call targets from the entry word. The
    // standard prelude defines ~30 words a hello-world never calls; they
    // would otherwise become static functions GCC flags under -Wall and
    // drag their runtime helpers into the usage scan below. A bug here
    // fails loudly — a dropped live word is a missing C symbol at link
    // time, never silent misbehavior.
    let live = live_words(program);

    // Emit all live word bodies first: walking them tells us which runtime
    // helpers the program actually references, so a plain hello-world
    // doesn't drag in dlopen decls (or -Wall-unused static functions).
    let mut used = Used::default();
    let mut bodies = String::with_capacity(4096);
    for (wi, body) in program.words.iter().enumerate() {
        if !live[wi] {
            continue;
        }
        let name = program.names.get(wi).map(String::as_str).unwrap_or("");
        emit_word(&mut bodies, wi as u32, name, body, &mut used);
    }

    let mut out = String::with_capacity(bodies.len() + 8192);
    let live_count = live.iter().filter(|l| **l).count();
    out.push_str(&header_comment(program, source_name, live_count));
    out.push_str(&includes(&used));
    out.push_str(&globals(&used));
    out.push_str(FLUSH_FN);
    out.push_str(FLUSH_STREAMS);
    out.push_str(DIE_FN);
    if used.die_oob {
        out.push_str(DIE_OOB);
    }
    out.push_str(MACROS);
    if used.fileio {
        out.push_str(FF_IO_MACROS);
    }
    if used.ob {
        out.push_str(OB_PUT);
    }
    if used.write_op {
        // write_file_op references all three: the two stream funnels and
        // the raw-file writer.
        out.push_str(OB_WRITE);
        out.push_str(EB_WRITE);
        out.push_str(WRITE_ALL);
    }
    if used.cpath {
        out.push_str(UTF8_LOSSY);
        out.push_str(CPATH);
    }
    if used.open_op {
        out.push_str(OPEN_OP);
    }
    if used.read_op {
        out.push_str(READ_OP);
    }
    if used.write_op {
        out.push_str(WRITE_OP);
    }
    if used.close_op {
        out.push_str(CLOSE_OP);
    }
    if used.alloc_op {
        out.push_str(ALLOC_OP);
    }
    if used.dl_open_op {
        out.push_str(DLOPEN_OP);
    }
    if used.dl_sym_op {
        out.push_str(DLSYM_OP);
    }

    out.push('\n');
    for wi in 0..program.words.len() {
        if live[wi] {
            let _ = writeln!(out, "static void w{wi}(void);");
        }
    }
    out.push_str("\n");
    out.push_str(&bodies);
    out.push_str(&data_section(program));
    out.push_str(&main_fn(program));
    out
}

/// The words that can ever execute: `Call` is the only cross-word
/// instruction in the IR (branches never leave a body), so this is the
/// transitive closure of Call targets from the entry word. Anything
/// outside it is dead code the optimizer's per-body DCE can't see — a
/// whole-word analog of the same reachability argument.
fn live_words(program: &Program) -> Vec<bool> {
    let mut live = vec![false; program.words.len()];
    let mut stack = vec![program.entry];
    live[program.entry as usize] = true;
    while let Some(w) = stack.pop() {
        if let Some(body) = program.words.get(w as usize) {
            for inst in body {
                if let Inst::Call(c) = inst {
                    if !live[*c as usize] {
                        live[*c as usize] = true;
                        stack.push(*c);
                    }
                }
            }
        }
    }
    live
}

// ---------------------------------------------------------------------------
// usage tracking
// ---------------------------------------------------------------------------

/// Which runtime helpers the emitted (live) bodies reference. Emitted
/// lazily so trivial programs compile without unused-static-function
/// noise — GCC really does warn about those under -Wall.
#[derive(Default)]
struct Used {
    /// POP/PUSH appear in live code (emits the `st`/`sp` globals).
    cells: bool,
    /// >R/R>/R@ appear (emits the `rs`/`rp` globals).
    rstack: bool,
    /// `die_oob` — any inline memory op or the helpers that bounds-check.
    die_oob: bool,
    /// `ob_put` — the stdout funnel (EMIT; WRITE-FILE needs it too).
    ob: bool,
    /// `write_file_op` — WRITE-FILE in live code (plus its callees
    /// ob_write/eb_write/write_all_raw).
    write_op: bool,
    /// `utf8_lossy` + `cpath` — OPEN/DL-OPEN/DL-SYM path strings.
    cpath: bool,
    /// `open_file_op`.
    open_op: bool,
    /// `read_file_op` (also pulls in `flush_streams`).
    read_op: bool,
    /// `close_file_op`.
    close_op: bool,
    /// `alloc_op`.
    alloc_op: bool,
    /// `dl_open_op`.
    dl_open_op: bool,
    /// `dl_sym_op`.
    dl_sym_op: bool,
    /// Any OPEN/READ/WRITE/CLOSE-FILE — pulls in fcntl/unistd + the fd
    /// table.
    fileio: bool,
    /// DL-OPEN/DL-SYM — pulls in dlfcn.h / windows.h.
    ffi: bool,
}

// ---------------------------------------------------------------------------
// word emission
// ---------------------------------------------------------------------------

/// Emit one `static void wN(void)` with its depth-budget prologue,
/// per-instruction labels and epilogue.
fn emit_word(out: &mut String, wi: u32, name: &str, body: &[Inst], used: &mut Used) {
    // Branch targets, in body coordinates: Branch/ZeroBranch jump to
    // `pc + 1 + offset`. Only in-range targets get labels; out-of-range
    // targets lower to the engine's InvalidReturn error instead.
    let mut targets = vec![false; body.len()];
    for (i, inst) in body.iter().enumerate() {
        if let Inst::Branch(o) | Inst::ZeroBranch(o) = inst {
            let t = i as i64 + 1 + *o as i64;
            if t >= 0 && (t as usize) < body.len() {
                targets[t as usize] = true;
            }
        }
    }
    // The temporaries the body's widest instruction needs. Shared
    // function-scope slots keep -O0 frames small (see module docs).
    let temps = body.iter().map(inst_temps).max().unwrap_or(0);

    let _ = writeln!(out, "/* w{wi}: {} */", c_name(name));
    let _ = writeln!(out, "static void w{wi}(void)");
    out.push_str("{\n");
    out.push_str("    if (++depth > 65536) { die(\"return stack overflow\"); }\n");
    if temps > 0 {
        let names: Vec<String> = (0..temps).map(|k| format!("t{k}")).collect();
        let _ = writeln!(out, "    int64_t {};", names.join(", "));
    }
    for (i, inst) in body.iter().enumerate() {
        let label = if targets[i] {
            format!("L{wi}_{i}: ")
        } else {
            String::new()
        };
        emit_inst(out, inst, wi, i, body.len(), &label, used);
    }
    // Unreachable in well-formed bodies (every `;` appends a Ret and
    // the optimizer only removes unreachable code), but it guarantees
    // the function never falls off the end even for degenerate bodies.
    out.push_str("    depth--; return;\n}\n\n");
}

/// Lowerings of a single instruction, as physical C lines (indent is
/// added here; the branch label prefixes line zero).
fn emit_inst(
    out: &mut String,
    inst: &Inst,
    wi: u32,
    i: usize,
    len: usize,
    label: &str,
    used: &mut Used,
) {
    let mut lines: Vec<String> = Vec::new();
    match inst {
        Inst::Push(n) => {
            // INT64_C keeps the literal well-typed on every ILP64/LP64
            // host — except i64::MIN, which has no positive literal form:
            // 9223372036854775808 is one past INT64_MAX, so the preprocessor
            // would type it unsigned (and warn) before the unary minus.
            // (-MAX - 1) is the portable spelling; it survives the
            // optimizer's constant folding exactly.
            let lit = if *n == i64::MIN {
                "(-INT64_C(9223372036854775807) - 1)".to_string()
            } else {
                format!("INT64_C({n})")
            };
            lines.push(format!("PUSH({lit});"));
        }
        Inst::Dup => {
            // Pop-check, then two push-checks — the same order the Vec
            // engine performs them in.
            lines.push("t0 = POP();".into());
            lines.push("PUSH(t0);".into());
            lines.push("PUSH(t0);".into());
        }
        Inst::Drop | Inst::Free => {
            lines.push("(void)POP();".into());
        }
        Inst::Swap => {
            lines.push("t1 = POP();".into());
            lines.push("t0 = POP();".into());
            lines.push("PUSH(t1);".into());
            lines.push("PUSH(t0);".into());
        }
        Inst::Over => {
            // ( a b -- a b a )
            lines.push("t1 = POP();".into());
            lines.push("t0 = POP();".into());
            lines.push("PUSH(t0);".into());
            lines.push("PUSH(t1);".into());
            lines.push("PUSH(t0);".into());
        }
        Inst::Rot => {
            // ( a b c -- b c a )
            lines.push("t2 = POP();".into());
            lines.push("t1 = POP();".into());
            lines.push("t0 = POP();".into());
            lines.push("PUSH(t1);".into());
            lines.push("PUSH(t2);".into());
            lines.push("PUSH(t0);".into());
        }
        Inst::ToR => {
            // The engine pops the data stack first, then checks the
            // return stack budget — mirror that order.
            used.rstack = true;
            lines.push("t0 = POP();".into());
            lines.push("if (rp >= RSTK_CELLS) { die(\"return stack overflow\"); }".into());
            lines.push("rs[rp++] = t0;".into());
        }
        Inst::FromR => {
            used.rstack = true;
            lines.push("if (rp < 1) { die(\"return stack underflow\"); }".into());
            lines.push("t0 = rs[--rp];".into());
            lines.push("PUSH(t0);".into());
        }
        Inst::FetchR => {
            used.rstack = true;
            lines.push("if (rp < 1) { die(\"return stack underflow\"); }".into());
            lines.push("PUSH(rs[rp - 1]);".into());
        }
        Inst::Add | Inst::Sub | Inst::Mul => {
            // Through uint64_t: two's-complement wrap is guaranteed by
            // the C standard, matching Rust's wrapping_* ops bit for bit.
            let op = match inst {
                Inst::Add => "+",
                Inst::Sub => "-",
                _ => "*",
            };
            lines.push("t1 = POP();".into());
            lines.push("t0 = POP();".into());
            lines.push(format!("PUSH((int64_t)((uint64_t)t0 {op} (uint64_t)t1));"));
        }
        Inst::Div | Inst::Mod => {
            // The engine checks the divisor for zero before popping the
            // dividend. INT64_MIN / -1 and % -1 trap on x86; Rust's
            // wrapping_div/wrapping_rem define them as MIN and 0.
            let (name, guarded) = if matches!(inst, Inst::Div) {
                ("div", "INT64_MIN")
            } else {
                ("mod", "INT64_C(0)")
            };
            lines.push("t1 = POP();".into());
            lines.push(format!("if (t1 == 0) {{ die(\"division by zero\"); }} /* {name} */"));
            lines.push("t0 = POP();".into());
            lines.push(format!(
                "PUSH((t0 == INT64_MIN && t1 == -1) ? {guarded} : (t0 {op} t1));",
                op = if name == "div" { "/" } else { "%" },
            ));
        }
        Inst::And | Inst::Or | Inst::Xor => {
            let op = match inst {
                Inst::And => "&",
                Inst::Or => "|",
                _ => "^",
            };
            lines.push("t1 = POP();".into());
            lines.push("t0 = POP();".into());
            lines.push(format!("PUSH(t0 {op} t1);"));
        }
        Inst::Shl | Inst::Shr => {
            // wrapping_shl/wrapping_shr mask the count with 63; Shr is
            // a LOGICAL shift on the unsigned bit pattern.
            if matches!(inst, Inst::Shl) {
                lines.push("t1 = POP();".into());
                lines.push("t0 = POP();".into());
                lines.push("PUSH((int64_t)((uint64_t)t0 << ((uint64_t)t1 & 63u)));".into());
            } else {
                lines.push("t1 = POP();".into());
                lines.push("t0 = POP();".into());
                lines.push("PUSH((int64_t)((uint64_t)t0 >> ((uint64_t)t1 & 63u)));".into());
            }
        }
        Inst::Eq | Inst::Lt | Inst::Gt => {
            // Booleans are -1/0, Forth-style.
            let op = match inst {
                Inst::Eq => "==",
                Inst::Lt => "<",
                _ => ">",
            };
            lines.push("t1 = POP();".into());
            lines.push("t0 = POP();".into());
            lines.push(format!("PUSH(t0 {op} t1 ? INT64_C(-1) : INT64_C(0));"));
        }
        Inst::ZeroEq => {
            lines.push("t0 = POP();".into());
            lines.push("PUSH(t0 == 0 ? INT64_C(-1) : INT64_C(0));".into());
        }
        Inst::Load64 => {
            // Little-endian byte assembly, exactly like the engine's
            // load() — endian-independent in C, and -O2 compilers fold
            // it back into a single unaligned load.
            used.die_oob = true;
            lines.push("t0 = POP();".into());
            lines.push("if (t0 < 0 || (uint64_t)t0 + 8u > (uint64_t)ram_len) { die_oob(t0); }".into());
            lines.push("t1 = (int64_t)((uint64_t)ram[t0]".into());
            lines.push("    | ((uint64_t)ram[t0 + 1] << 8)".into());
            lines.push("    | ((uint64_t)ram[t0 + 2] << 16)".into());
            lines.push("    | ((uint64_t)ram[t0 + 3] << 24)".into());
            lines.push("    | ((uint64_t)ram[t0 + 4] << 32)".into());
            lines.push("    | ((uint64_t)ram[t0 + 5] << 40)".into());
            lines.push("    | ((uint64_t)ram[t0 + 6] << 48)".into());
            lines.push("    | ((uint64_t)ram[t0 + 7] << 56));".into());
            lines.push("PUSH(t1);".into());
        }
        Inst::Load8 => {
            used.die_oob = true;
            lines.push("t0 = POP();".into());
            lines.push("if (t0 < 0 || (uint64_t)t0 + 1u > (uint64_t)ram_len) { die_oob(t0); }".into());
            lines.push("PUSH((int64_t)ram[t0]);".into());
        }
        Inst::Store64 => {
            // The engine pops the address first, then the value.
            used.die_oob = true;
            lines.push("t0 = POP();".into());
            lines.push("t1 = POP();".into());
            lines.push("if (t0 < 0 || (uint64_t)t0 + 8u > (uint64_t)ram_len) { die_oob(t0); }".into());
            lines.push("ram[t0] = (uint8_t)((uint64_t)t1 & 0xFFu);".into());
            lines.push("ram[t0 + 1] = (uint8_t)(((uint64_t)t1 >> 8) & 0xFFu);".into());
            lines.push("ram[t0 + 2] = (uint8_t)(((uint64_t)t1 >> 16) & 0xFFu);".into());
            lines.push("ram[t0 + 3] = (uint8_t)(((uint64_t)t1 >> 24) & 0xFFu);".into());
            lines.push("ram[t0 + 4] = (uint8_t)(((uint64_t)t1 >> 32) & 0xFFu);".into());
            lines.push("ram[t0 + 5] = (uint8_t)(((uint64_t)t1 >> 40) & 0xFFu);".into());
            lines.push("ram[t0 + 6] = (uint8_t)(((uint64_t)t1 >> 48) & 0xFFu);".into());
            lines.push("ram[t0 + 7] = (uint8_t)(((uint64_t)t1 >> 56) & 0xFFu);".into());
        }
        Inst::Store8 => {
            used.die_oob = true;
            lines.push("t0 = POP();".into());
            lines.push("t1 = POP();".into());
            lines.push("if (t0 < 0 || (uint64_t)t0 + 1u > (uint64_t)ram_len) { die_oob(t0); }".into());
            lines.push("ram[t0] = (uint8_t)(t1 & 0xFF);".into());
        }
        Inst::Call(w) => {
            lines.push(format!("w{w}();"));
        }
        Inst::Ret => {
            lines.push("depth--; return;".into());
        }
        Inst::Branch(o) => {
            let t = i as i64 + 1 + *o as i64;
            if t >= 0 && (t as usize) < len {
                lines.push(format!("goto L{wi}_{t};"));
            } else {
                lines.push("die(\"invalid return address\");".into());
            }
        }
        Inst::ZeroBranch(o) => {
            let t = i as i64 + 1 + *o as i64;
            if t >= 0 && (t as usize) < len {
                lines.push(format!("if (POP() == 0) {{ goto L{wi}_{t}; }}"));
            } else {
                lines.push("if (POP() == 0) { die(\"invalid return address\"); }".into());
            }
        }
        Inst::Emit => {
            used.ob = true;
            lines.push("t0 = POP();".into());
            lines.push("ob_put((uint8_t)(t0 & 0xFF));".into());
        }
        Inst::Key => {
            lines.push("flush_streams();".into());
            lines.push("t0 = (int64_t)getchar();".into());
            lines.push("PUSH(t0);".into());
        }
        Inst::Bye => {
            lines.push("flush_streams();".into());
            lines.push("exit(0);".into());
        }
        Inst::OpenFile => {
            used.fileio = true;
            used.open_op = true;
            used.cpath = true;
            used.die_oob = true;
            lines.push("t0 = POP(); /* mode */".into());
            lines.push("t1 = POP(); /* len */".into());
            lines.push("t2 = POP(); /* addr */".into());
            lines.push("PUSH(open_file_op(t0, t1, t2));".into());
        }
        Inst::ReadFile => {
            used.fileio = true;
            used.read_op = true;
            used.die_oob = true;
            lines.push("t0 = POP(); /* len */".into());
            lines.push("t1 = POP(); /* addr */".into());
            lines.push("t2 = POP(); /* fd */".into());
            lines.push("PUSH(read_file_op(t2, t1, t0));".into());
        }
        Inst::WriteFile => {
            used.fileio = true;
            used.write_op = true;
            used.ob = true;
            used.die_oob = true;
            lines.push("t0 = POP(); /* len */".into());
            lines.push("t1 = POP(); /* addr */".into());
            lines.push("t2 = POP(); /* fd */".into());
            lines.push("PUSH(write_file_op(t2, t1, t0));".into());
        }
        Inst::CloseFile => {
            used.fileio = true;
            used.close_op = true;
            lines.push("t0 = POP();".into());
            lines.push("close_file_op(t0);".into());
        }
        Inst::Alloc => {
            used.alloc_op = true;
            lines.push("t0 = POP();".into());
            lines.push("PUSH(alloc_op(t0));".into());
        }
        Inst::DlOpen => {
            used.ffi = true;
            used.dl_open_op = true;
            used.cpath = true;
            used.die_oob = true;
            lines.push("t0 = POP(); /* len */".into());
            lines.push("t1 = POP(); /* addr */".into());
            lines.push("PUSH(dl_open_op(t1, t0));".into());
        }
        Inst::DlSym => {
            used.ffi = true;
            used.dl_sym_op = true;
            used.cpath = true;
            used.die_oob = true;
            lines.push("t0 = POP(); /* len */".into());
            lines.push("t1 = POP(); /* addr */".into());
            lines.push("t2 = POP(); /* handle */".into());
            lines.push("PUSH(dl_sym_op(t2, t1, t0));".into());
        }
        Inst::FfiCall(n) => {
            let n = *n as usize;
            // The engine pops a_n first (it's on top), then a_1, then
            // the fnptr sitting underneath. The front end caps n at 8.
            for k in (1..=n).rev() {
                lines.push(format!("t{k} = POP();"));
            }
            lines.push("t0 = POP(); /* fnptr */".into());
            let args = (1..=n).map(|k| format!("t{k}")).collect::<Vec<_>>().join(", ");
            let sig = if n == 0 {
                "void".to_string()
            } else {
                vec!["int64_t"; n].join(", ")
            };
            // A null fnptr pushes 0 without calling, matching
            // forth_core::ffi::ffi_call.
            lines.push(format!(
                "PUSH(t0 == 0 ? INT64_C(0) : ((int64_t (*)({sig}))(intptr_t)t0)({args}));"
            ));
        }
    }
    for (k, line) in lines.iter().enumerate() {
        if k == 0 {
            let _ = writeln!(out, "    {label}{line}");
        } else {
            let _ = writeln!(out, "    {line}");
        }
    }
    // The POP/PUSH macros expand to `st`/`sp` references; emit those
    // globals only when a live instruction actually produced one.
    if lines.iter().any(|l| l.contains("PUSH(") || l.contains("POP()")) {
        used.cells = true;
    }
}

/// Temporaries an instruction needs (the shared t0..tN slots).
fn inst_temps(inst: &Inst) -> usize {
    match inst {
        Inst::Push(_) | Inst::Drop | Inst::FetchR | Inst::Call(_) | Inst::Ret
        | Inst::Branch(_) | Inst::ZeroBranch(_) | Inst::Bye | Inst::Free => 0,
        Inst::Dup | Inst::ToR | Inst::FromR | Inst::ZeroEq | Inst::Load8 | Inst::Emit
        | Inst::Key | Inst::CloseFile | Inst::Alloc => 1,
        Inst::Swap | Inst::Over | Inst::Add | Inst::Sub | Inst::Mul | Inst::Div | Inst::Mod
        | Inst::And | Inst::Or | Inst::Xor | Inst::Shl | Inst::Shr | Inst::Eq | Inst::Lt
        | Inst::Gt | Inst::Load64 | Inst::Store64 | Inst::Store8 | Inst::DlOpen => 2,
        Inst::Rot | Inst::OpenFile | Inst::ReadFile | Inst::WriteFile | Inst::DlSym => 3,
        Inst::FfiCall(n) => *n as usize + 1,
    }
}

/// Word names can contain characters a C comment can't (a Forth word
/// named `*/` is perfectly legal); map everything unsafe to `_`.
fn c_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// fixed fragments
// ---------------------------------------------------------------------------

fn header_comment(program: &Program, source_name: &str, live: usize) -> String {
    format!(
        "/* Generated by f2c — forthfry's C99 transpiler.\n\
         \x20* Source: {source_name} ({live} of {} words live, {} bytes of data).\n\
         \x20* Build:  cc -O2 -o program program.c -ldl\n\
         \x20*         (any C99 compiler works; -ldl is only needed when the\n\
         \x20*         program uses DL-OPEN/DL-SYM).\n\
         \x20*/\n\n",
        program.words.len(),
        program.data.len(),
    )
}

fn includes(used: &Used) -> String {
    let mut s = String::from(
        "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n",
    );
    // main() flips the std streams to binary on Windows, so the io
    // headers are needed there unconditionally; POSIX file/ffi users
    // add fcntl/unistd/dlfcn behind the inverted guard.
    s.push_str("#ifdef _WIN32\n#include <fcntl.h>\n#include <io.h>\n");
    if used.ffi {
        s.push_str("#include <windows.h>\n");
    }
    if used.fileio || used.ffi {
        s.push_str("#endif\n#ifndef _WIN32\n");
        if used.fileio {
            s.push_str("#include <fcntl.h>\n#include <unistd.h>\n");
        }
        if used.ffi {
            s.push_str("#include <dlfcn.h>\n");
        }
        s.push_str("#endif\n");
    } else {
        s.push_str("#endif\n");
    }
    s.push('\n');
    s
}

/// The mutable program state. `st`/`sp`, `rs`/`rp`, and the fd table are
/// emitted only when live code references them (GCC's -Wall flags unused
/// statics); the output funnels are unconditional because `die` — which
/// every word's depth-check prologue references — flushes them.
fn globals(used: &Used) -> String {
    let mut g = String::with_capacity(1024);
    g.push_str(
        "/* Limits, identical on every backend (forth-core's ir::limits). */\n\
         #define DSTK_CELLS 65536     /* data stack, in cells */\n\
         #define RSTK_CELLS 65536     /* return stack, in entries */\n\
         #define OUT_CAP 65536         /* output funnel spill threshold */\n\
         #define RAM_MAX 1073741824ull /* 1 GiB cap; RAM grows only via ALLOC */\n\
         #define FDTBL 1024            /* fd table slots (see open_file_op) */\n\n",
    );
    if used.cells {
        g.push_str(
            "static int64_t st[DSTK_CELLS]; /* data stack; sp = next free cell */\n\
             static int32_t sp;\n",
        );
    }
    if used.rstack {
        g.push_str(
            "static int64_t rs[RSTK_CELLS]; /* user >R/R> values; call frames live on the C stack */\n\
             static int32_t rp;\n",
        );
    }
    g.push_str(
        "static uint8_t *ram;      /* byte-addressed RAM, little-endian cells */\n\
         static int64_t ram_len;  /* logical valid length; grows only via ALLOC */\n\
         static int64_t heap_here; /* bump pointer for ALLOC */\n\
         static int32_t depth;    /* C call depth = the call-frame budget */\n",
    );
    if used.fileio {
        g.push_str(
            "static int32_t fds[FDTBL]; /* fd table mirroring the reference StdioHost */\n\
             static int32_t nfiles = 3; /* 0..2 reserved for the std streams */\n",
        );
    }
    g.push_str(
        "static uint8_t obuf[OUT_CAP]; /* stdout funnel: EMIT and fd-1 WRITE-FILE */\n\
         static size_t olen;\n\
         static uint8_t ebuf[OUT_CAP]; /* stderr funnel: fd-2 WRITE-FILE */\n\
         static size_t elen;\n\n",
    );
    g
}

const FLUSH_FN: &str = r#"/* All program output funnels through these 64 KiB buffers, mirroring the
 * reference host exactly: EMIT and fd-1 WRITE-FILE append to obuf (so
 * their relative order is program order), fd-2 WRITE-FILE appends to
 * ebuf, and both spill to the real streams at 64 KiB, before any stdin
 * read, and at exit. Nothing ever writes stdout directly, so the byte
 * streams match the reference interpreter exactly. */
static void flush_out(void)
{
    if (olen > 0) {
        fwrite(obuf, 1, olen, stdout);
        fflush(stdout);
        olen = 0;
    }
}

static void flush_err(void)
{
    if (elen > 0) {
        fwrite(ebuf, 1, elen, stderr);
        fflush(stderr);
        elen = 0;
    }
}

"#;

const FLUSH_STREAMS: &str = r#"/* Emitted unconditionally: main() flushes both funnels at exit (the
 * reference host's Drop does the same), and KEY/BYE/fd-0 READ-FILE flush
 * before touching the terminal. */
static void flush_streams(void)
{
    flush_out();
    flush_err();
}

"#;

const DIE_FN: &str = r#"static void die(const char *msg)
{
    fprintf(stderr, "runtime error: %s\n", msg);
    fflush(stderr);
    /* The reference prints the error line first, then its host Drop
     * flushes whatever the program had buffered; same bytes per stream. */
    flush_out();
    flush_err();
    exit(1);
}

"#;

const DIE_OOB: &str = r#"/* The address prints as a signed decimal, matching errors.rs exactly. */
static void die_oob(int64_t addr)
{
    fprintf(stderr, "runtime error: memory access out of bounds (address %lld)\n", (long long)addr);
    fflush(stderr);
    flush_out();
    flush_err();
    exit(1);
}

"#;

const MACROS: &str = r#"/* Data-stack discipline: every pop is underflow-checked and every push
 * overflow-checked, in the same order the reference engine checks them
 * (an op that pops two pops b first; Dup pops once and pushes twice, so
 * its overflow fires on the second push). POP()'s comma-expression
 * evaluates die() (noreturn) before the neutral 0. */
#define POP() (sp < 1 ? (die("data stack underflow"), (int64_t)0) : st[--sp])
#define PUSH(v) do { if (sp >= DSTK_CELLS) { die("data stack overflow"); } st[sp++] = (int64_t)(v); } while (0)

"#;

const FF_IO_MACROS: &str = r#"/* Host file I/O: POSIX names, Windows _-prefixed equivalents. The mode
 * argument is always passed (open() ignores it without O_CREAT; 0644 is
 * the create mode the task contract pins, per open mode 0/1/2). */
#ifdef _WIN32
#define ff_open(p, m) _open((p), (m), 0644)
#define ff_read(fd, b, n) _read((fd), (b), (unsigned)(n))
#define ff_write(fd, b, n) _write((fd), (b), (unsigned)(n))
#define ff_close(fd) _close(fd)
#define FF_RDONLY _O_RDONLY
#define FF_WRONLY (_O_WRONLY | _O_CREAT | _O_TRUNC)
#define FF_RDWR (_O_RDWR | _O_CREAT)
#else
#define ff_open(p, m) open((p), (m), 0644)
#define ff_read read
#define ff_write write
#define ff_close close
#define FF_RDONLY O_RDONLY
#define FF_WRONLY (O_WRONLY | O_CREAT | O_TRUNC)
#define FF_RDWR (O_RDWR | O_CREAT)
#endif

"#;

const OB_PUT: &str = r#"static void ob_put(uint8_t b)
{
    obuf[olen++] = b;
    if (olen >= OUT_CAP) {
        flush_out();
    }
}

"#;

const OB_WRITE: &str = r#"static void ob_write(const uint8_t *p, int64_t n)
{
    while (n-- > 0) {
        ob_put(*p++);
    }
}

"#;

const EB_WRITE: &str = r#"static void eb_write(const uint8_t *p, int64_t n)
{
    while (n-- > 0) {
        ebuf[elen++] = *p++;
        if (elen >= OUT_CAP) {
            flush_err();
        }
    }
}

"#;

const WRITE_ALL: &str = r#"/* Mirrors Rust's write_all: partial writes keep going, a zero write is
 * an error (WriteZero), and any error reports -1 to the program. */
static int write_all_raw(int fd, const uint8_t *p, int64_t n)
{
    while (n > 0) {
        int64_t w = (int64_t)ff_write(fd, p, (size_t)n);
        if (w <= 0) {
            return 0;
        }
        p += (size_t)w;
        n -= w;
    }
    return 1;
}

"#;

const UTF8_LOSSY: &str = r#"/* WHATWG-style UTF-8 decoder: each maximal invalid subpart becomes one
 * U+FFD — the same replacement strategy from_utf8_lossy uses, which is
 * what the engine feeds open()/dlopen() for non-UTF-8 paths. Valid
 * sequences copy through byte-for-byte. dst needs 3*len+1 bytes. */
static size_t utf8_lossy(char *dst, const uint8_t *src, size_t len)
{
    size_t i = 0, o = 0;
    while (i < len) {
        uint8_t b = src[i];
        size_t start, need;
        uint8_t lo, hi;
        int ok;
        if (b < 0x80) {
            dst[o++] = (char)src[i++];
            continue;
        }
        start = i;
        i++;
        if (b >= 0xC2 && b <= 0xF4) {
            if (b < 0xE0) {
                need = 1;
                lo = 0x80;
                hi = 0xBF;
            } else if (b < 0xF0) {
                need = 2;
                lo = (b == 0xE0) ? 0xA0 : 0x80; /* E0: no overlongs */
                hi = (b == 0xED) ? 0x9F : 0xBF; /* ED: no surrogates */
            } else {
                need = 3;
                lo = (b == 0xF0) ? 0x90 : 0x80; /* F0: no overlongs */
                hi = (b == 0xF4) ? 0x8F : 0xBF; /* F4: no > U+10FFFF */
            }
            while (need > 0 && i < len && src[i] >= lo && src[i] <= hi) {
                i++;
                need--;
                lo = 0x80;
                hi = 0xBF;
            }
            ok = (need == 0);
        } else {
            ok = 0; /* stray continuation, overlong lead C0/C1, F5..FF */
        }
        if (ok) {
            while (start < i) {
                dst[o++] = (char)src[start++];
            }
        } else {
            dst[o++] = (char)0xEF; /* U+FFD replacement */
            dst[o++] = (char)0xBF;
            dst[o++] = (char)0xBD;
        }
    }
    return o;
}

"#;

const CPATH: &str = r#"/* Reads len bytes at addr and returns them as a NUL-terminated,
 * heap-allocated string — bounds-checked exactly like the engine's
 * read_bytes (the same check @/!/C@/C! use), with the same lossy UTF-8
 * replacement the reference applies before handing a path to the OS. */
static char *cpath(int64_t addr, int64_t len)
{
    char *dst;
    size_t o;
    if (addr < 0 || len < 0 || (uint64_t)addr + (uint64_t)len > (uint64_t)ram_len) {
        die_oob(addr);
    }
    dst = (char *)malloc(3 * (size_t)len + 1);
    if (dst == NULL) {
        die("out of memory");
    }
    o = utf8_lossy(dst, ram + addr, (size_t)len);
    dst[o] = '\0';
    return dst;
}

"#;

const OPEN_OP: &str = r#"/* The fd table replicates the reference StdioHost, quirks included: the
 * first three OPEN-FILEs land in slots 0..2 (sharing ids with the std
 * streams), freed slots at index >= 3 are reused, and the table only
 * ever grows at the end. Callers see the slot number; the real OS fd
 * lives in fds[slot]. */
static int64_t open_file_op(int64_t mode, int64_t len, int64_t addr)
{
    char *path;
    int fd, slot, i;
    path = cpath(addr, len);
    if (mode == 0) {
        fd = ff_open(path, FF_RDONLY);
    } else if (mode == 1) {
        fd = ff_open(path, FF_WRONLY);
    } else if (mode == 2) {
        fd = ff_open(path, FF_RDWR);
    } else {
        free(path);
        return -1;
    }
    free(path);
    if (fd < 0) {
        return -1;
    }
    if (nfiles >= FDTBL) {
        ff_close(fd); /* unreachable below the OS open-file limit anyway */
        return -1;
    }
    /* First free slot at index >= 3; 0..2 are the std streams. */
    slot = -1;
    for (i = 3; i < nfiles; i++) {
        if (fds[i] < 0) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        slot = nfiles;
        nfiles++;
    }
    fds[slot] = fd;
    return (int64_t)slot;
}

"#;

const READ_OP: &str = r#"/* READ-FILE ( fd addr len -- n ). A negative or >4 GiB length is the
 * engine's MemoryOutOfBounds(addr), reads on fd 0 always hit stdin
 * (even when slot 0 holds a file, like the reference), and an empty
 * buffer short-circuits to 0 without touching the fd. */
static int64_t read_file_op(int64_t fd, int64_t addr, int64_t len)
{
    int64_t n;
    int32_t slot;
    size_t got;
    if (len < 0 || (uint64_t)len > 0xFFFFFFFFull) {
        die_oob(addr);
    }
    if (addr < 0 || (uint64_t)addr + (uint64_t)len > (uint64_t)ram_len) {
        die_oob(addr);
    }
    if (len == 0) {
        return 0;
    }
    if (fd == 0) {
        flush_streams();
        got = fread(ram + addr, 1, (size_t)len, stdin);
        return (got == 0 && ferror(stdin)) ? -1 : (int64_t)got;
    }
    slot = (fd < 0) ? 0 : (int32_t)fd;
    if (slot < nfiles && fds[slot] >= 0) {
        n = (int64_t)ff_read(fds[slot], ram + addr, (size_t)len);
        return (n < 0) ? -1 : n;
    }
    return -1;
}

"#;

const WRITE_OP: &str = r#"/* WRITE-FILE ( fd addr len -- n ). Writes on fd 1/2 always hit the
 * stdout/stderr funnels (even when those slots hold files, like the
 * reference), real files go through write_all_raw, and an empty buffer
 * short-circuits to 0. */
static int64_t write_file_op(int64_t fd, int64_t addr, int64_t len)
{
    int32_t slot;
    if (len < 0 || (uint64_t)len > 0xFFFFFFFFull) {
        die_oob(addr);
    }
    if (addr < 0 || (uint64_t)addr + (uint64_t)len > (uint64_t)ram_len) {
        die_oob(addr);
    }
    if (len == 0) {
        return 0;
    }
    if (fd == 1) {
        ob_write(ram + addr, len);
        return len;
    }
    if (fd == 2) {
        eb_write(ram + addr, len);
        return len;
    }
    slot = (fd < 0) ? 0 : (int32_t)fd;
    if (slot < nfiles && fds[slot] >= 0) {
        return write_all_raw(fds[slot], ram + addr, len) ? len : -1;
    }
    return -1;
}

"#;

const CLOSE_OP: &str = r#"/* CLOSE-FILE only frees slots >= 3; ids 0..2 never close anything
 * (matching the reference, where those Files stay in the table until
 * process exit). */
static void close_file_op(int64_t fd)
{
    int32_t slot;
    if (fd < 3 || fd >= (int64_t)nfiles) {
        return;
    }
    slot = (int32_t)fd;
    if (fds[slot] >= 0) {
        ff_close(fds[slot]);
    }
    fds[slot] = -1;
}

"#;

const ALLOC_OP: &str = r#"/* ALLOC ( n -- addr ): 8-byte-aligned bump allocation with the engine's
 * exact cap checks (n < 0, n > 1 GiB, bump past 1 GiB) and zero-filled
 * RAM growth (realloc preserves contents; the extension is memset). */
static int64_t alloc_op(int64_t n)
{
    int64_t aligned, new_here;
    uint8_t *nr;
    aligned = (int64_t)(((uint64_t)heap_here + 7u) & ~(uint64_t)7u);
    if (n < 0 || (uint64_t)n > RAM_MAX) {
        die("out of memory");
    }
    new_here = (int64_t)((uint64_t)aligned + (uint64_t)n);
    if ((uint64_t)new_here > RAM_MAX) {
        die("out of memory");
    }
    if (new_here > ram_len) {
        nr = (uint8_t *)realloc(ram, (size_t)new_here);
        if (nr == NULL) {
            die("out of memory");
        }
        memset(nr + ram_len, 0, (size_t)(new_here - ram_len));
        ram = nr;
        ram_len = new_here;
    }
    heap_here = new_here;
    return aligned;
}

"#;

const DLOPEN_OP: &str = r#"/* DL-OPEN ( addr len -- handle ). An empty name opens the program
 * itself (dlopen(NULL)), exactly like the reference; 2 is RTLD_NOW on
 * glibc and macOS. */
static int64_t dl_open_op(int64_t addr, int64_t len)
{
    char *path;
    void *h;
    path = cpath(addr, len);
#ifdef _WIN32
    {
        HMODULE hmod = LoadLibraryA(path);
        free(path);
        return (int64_t)(intptr_t)hmod;
    }
#else
    if (path[0] == '\0') {
        h = dlopen(NULL, 2);
    } else {
        h = dlopen(path, 2);
    }
    free(path);
    return (int64_t)(intptr_t)h;
#endif
}

"#;

const DLSYM_OP: &str = r#"/* DL-SYM ( handle addr len -- fnptr ). A null handle resolves nothing
 * (the reference returns 0 without calling dlsym). */
static int64_t dl_sym_op(int64_t handle, int64_t addr, int64_t len)
{
    char *sym;
    void *p;
    sym = cpath(addr, len);
    p = NULL;
    if (handle != 0) {
#ifdef _WIN32
        p = (void *)(intptr_t)GetProcAddress((HMODULE)(intptr_t)handle, sym);
#else
        p = dlsym((void *)(intptr_t)handle, sym);
#endif
    }
    free(sym);
    return (int64_t)(intptr_t)p;
}

"#;

// ---------------------------------------------------------------------------
// data section + main
// ---------------------------------------------------------------------------

fn data_section(program: &Program) -> String {
    let data = &program.data;
    let mut s = String::new();
    if data.is_empty() {
        // A zero-length array isn't valid C99; a one-byte dummy with a
        // zero-length memcpy keeps main's copy line unconditional.
        s.push_str("/* No data section. */\nstatic const uint8_t dsec[1] = { 0 };\n\n");
    } else {
        let _ = writeln!(s, "static const uint8_t dsec[{}] = {{", data.len());
        for chunk in data.chunks(16) {
            let line = chunk
                .iter()
                .map(|b| format!("0x{b:02X}"))
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(s, "    {line},");
        }
        s.push_str("};\n\n");
    }
    s
}

fn main_fn(program: &Program) -> String {
    // RAM starts at max(1 MiB, data_len) — the same initial length
    // every backend computes — and grows only through ALLOC.
    let ram0 = limits::RAM_INITIAL.max(program.data.len() as u64);
    let entry = program.entry;
    let dlen = program.data.len();
    let mut s = String::new();
    let _ = writeln!(s, "#define RAM0 {ram0}u");
    let _ = writeln!(s, "#define DSEC_LEN {dlen}");
    s.push_str(
        "\nint main(void)\n{\n    /* Windows opens stdio in text mode: '\\n' written through EMIT would\n     * reach the pipe as CR LF, and reads would fold CR LF back to LF.\n     * Forth moves raw bytes, so flip all three streams to binary mode and\n     * stay byte-exact with every other backend. Non-Windows platforms have\n     * no text mode at all, so the preprocessor deletes this. */\n#ifdef _WIN32\n    _setmode(_fileno(stdin), _O_BINARY);\n    _setmode(_fileno(stdout), _O_BINARY);\n    _setmode(_fileno(stderr), _O_BINARY);\n#endif\n    ram = (uint8_t *)calloc(RAM0, 1);\n    if (ram == NULL) {\n        fprintf(stderr, \"runtime error: out of memory\\n\");\n        return 1;\n    }\n    memcpy(ram, dsec, DSEC_LEN);\n    ram_len = RAM0;\n    heap_here = RAM0;\n",
    );
    let _ = writeln!(s, "    w{entry}();");
    s.push_str("    flush_streams();\n    return 0;\n}\n");
    s
}
