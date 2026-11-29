//! Lowers the shared Forth IR straight to a binary WebAssembly module — no
//! external assembler, no `wat2wasm`, no `wasm-bindgen`, no Emscripten; every
//! byte goes through `encode.rs`, the same hand-encoding rule `bfwasm` holds
//! itself to. The ground truth for every instruction's semantics is
//! `forth_core::engine::run` (the reference interpreter); this file's job is
//! to reproduce its observable behavior — stdout, stderr, exit code — under
//! WASI preview 1, with error texts byte-for-byte identical.
//!
//! ## Machine model
//!
//! One wasm function per Forth word, all `() -> ()`, all state in globals
//! and linear memory — a wasm function's operand stack is invisible to
//! other functions, so the Forth data stack can't live there. Every word
//! manipulates:
//!
//! - `sp` (i32): next free *byte* offset in the data-stack region. Depth n
//!   means cells live at `[DSTACK_BASE, DSTACK_BASE + 8n)`, so a push
//!   stores at `sp` then bumps by 8, and a pop bumps down then loads —
//!   checked against `DSTACK_BASE`/`DSTACK_END`, giving the engine's exact
//!   under/overflow errors in the engine's exact check order.
//! - `rp` (i32): same for the return-stack region. Wasm keeps return
//!   *addresses* on its own call stack; this region only holds `>R`
//!   values, which is all that is observable.
//! - `depth` (i32): Forth call-depth counter, incremented in every word
//!   function's prologue and decremented before every return — the C
//!   backend's approach. Without it, runaway recursion would die with the
//!   engine's own "call stack exhausted" trap instead of the contract's
//!   `return stack overflow`.
//! - `ram_len` / `here` (i64): the engine's logical RAM bounds. The
//!   physical memory is fully reserved (fixed 16408 pages — no
//!   `memory.grow` anywhere), but *valid* RAM stays `[0, ram_len)` and
//!   grows only via `ALLOC`, so every user address check compares against
//!   the global, never the memory size.
//!
//! Linear memory layout (min = max = 16408 pages = 2^30 RAM + 8 pages
//! return stack + 8 pages data stack + 8 pages of scratch headroom above
//! the stacks, so the scratch regions can never collide with user RAM,
//! which is capped at 2^30 by ALLOC):
//!
//! ```text
//!   [0, 2^30)                  RAM (data section at 0, valid to ram_len)
//!   [2^30, 2^30 + 512 KiB)     return stack region (65536 x 8)
//!   [2^30+512KiB, 2^30+1MiB)   data stack region (65536 x 8)
//!   [2^30+1MiB, +64)           decimal digit scratch ($die_oob's address)
//!   [.., +32)                  WASI iovec trio + out-params + EMIT byte
//!   [.., ..)                   static runtime-error message blob
//! ```
//!
//! ## Control flow: the block tower
//!
//! IR `Branch`/`ZeroBranch` targets are absolute positions in a flat body
//! (`pc + 1 + offset`); wasm only branches to labels at a nesting *depth*.
//! The lowering builds a "tower" of labels per word body:
//!
//! - A position branched to from later (backward target) gets a `loop`
//!   opened at that position, closed one past its *last* branch site — the
//!   loop has to be open at every site that branches to it, but no longer:
//!   a forward block whose target lies past the loop's last back-edge (an
//!   `IF` wrapping a `BEGIN ... UNTIL`, `DO ... LOOP`'s own exit branch)
//!   must be able to close *after* the loop has closed, which a
//!   loops-open-to-body-end tower can never express.
//! - A position branched to from earlier (forward target) gets a `block`
//!   that closes exactly at the target, so a `br` to it lands there. It
//!   opens at the innermost loop still open *at the target position* (or
//!   at the top of the body if none): a block must open inside every loop
//!   still open where the block closes, or the `end` at the target would
//!   close the loop instead of the block — and never later than the first
//!   branch site that needs it. Those two constraints are exactly what
//!   proper nesting satisfies; a jump from before a loop head into that
//!   loop's live span (irreducible flow, which no balanced Forth source
//!   produces) breaks the first-branch-site half and is rejected loudly
//!   instead of miscompiled.
//! - Blocks opening at the same position open in descending target order
//!   (largest outermost), so nested forward targets (IF/ELSE/THEN's two
//!   exits) close innermost-first — and since closes always happen in
//!   ascending target order, the stack ordering matches the close order
//!   label-for-label.
//! - Branch depth is computed from a live label stack maintained during
//!   the walk (push on open, pop on close, innermost on top), so a
//!   mis-mapped depth is a panic at compile time rather than a silent
//!   miscompile.
//!
//! Guard `if`s opened inside a single instruction's emission (the
//! checked-error guards, `if (result i64)` selections) never straddle a
//! branch — each opens and closes within one instruction's lowering — so
//! they cannot disturb the tower's depths.
//!
//! ## WASI surface
//!
//! `fd_write` serves EMIT (fd 1) and every stderr message (fd 2) through
//! one iovec scratch; `fd_read` serves KEY (fd 0, one byte, nread 0 = EOF
//! -> push -1) and READ-FILE; `path_open` implements OPEN-FILE against
//! preopen fd 3 (`wasmtime run --dir .` provides it; with no preopen it
//! fails with an errno and pushes -1, exactly like opening a missing
//! file); `fd_close` is CLOSE-FILE; `proc_exit` terminates with BYE's 0 or
//! the error path's 1.

use crate::encode::{byte_vec, section, sleb, uleb};
use forth_core::ir::{Inst, Program};

// ---------------------------------------------------------------------------
// memory layout (the module doc has the full map)
// ---------------------------------------------------------------------------

/// Fixed memory size in pages: 2^30 bytes of RAM + 8 pages return stack + 8
/// pages data stack + 8 pages of scratch headroom. min == max, so nothing
/// ever grows the memory — the bounds that matter are the *global*
/// `ram_len`, not the memory size.
const PAGES: u64 = 16_408;

/// First byte past user RAM = start of the return-stack region.
const RSTACK_BASE: i32 = 1 << 30;
/// 65536 entries x 8 bytes.
const RSTACK_END: i32 = RSTACK_BASE + 512 * 1024;
/// The data-stack region starts where the return stack ends.
const DSTACK_BASE: i32 = RSTACK_END;
const DSTACK_END: i32 = DSTACK_BASE + 512 * 1024;

/// 64-byte scratch where `$dec` writes an out-of-bounds address in decimal,
/// most significant digit at the lowest address it returns.
const SCRATCH_BASE: i32 = DSTACK_END;
const SCRATCH_END: i32 = SCRATCH_BASE + 64;

/// One iovec trio (3 x 8 bytes) + a shared `nwritten`/`nread` out-param
/// (4) + the single data byte EMIT/KEY transfer through (1) = 32 bytes.
const IOV_BASE: i32 = SCRATCH_END;
const IOV_OUT: i32 = IOV_BASE + 24;
const IO_BYTE: i32 = IOV_BASE + 28;

/// Static error-message blob starts right after the iovec scratch.
const MSG_BASE: i32 = IOV_BASE + 32;

// ---------------------------------------------------------------------------
// globals
// ---------------------------------------------------------------------------

const G_SP: u32 = 0;
const G_RP: u32 = 1;
const G_DEPTH: u32 = 2;
const G_RAMLEN: u32 = 3;
const G_HERE: u32 = 4;

/// Scratch locals present in every word function: multi-value shuffles
/// (ROT, OVER) and the file-op argument tuples need a few named cells.
const L_T0: u32 = 0;
const L_T1: u32 = 1;
const L_T2: u32 = 2;

// ---------------------------------------------------------------------------
// type indices
// ---------------------------------------------------------------------------

const TY_WASI4: u32 = 0; // (i32, i32, i32, i32) -> i32
const TY_PATH_OPEN: u32 = 1; // (i32, i32, i32, i32, i32, i64, i64, i32, i32) -> i32
const TY_FD_CLOSE: u32 = 2; // (i32) -> i32
const TY_PROC_EXIT: u32 = 3; // (i32) -> ()
const TY_VOID: u32 = 4; // () -> ()
const TY_DIE_MSG: u32 = 5; // (i32, i32) -> ()
const TY_DIE_OOB: u32 = 6; // (i64) -> ()
const TY_DEC: u32 = 7; // (i64, i32) -> i32
const TY_FILE3: u32 = 8; // (i64, i64, i64) -> i64
const TY_ALLOC: u32 = 9; // (i64) -> i64
const TYPE_COUNT: u32 = 10;

// ---------------------------------------------------------------------------
// function indices — imports first (the function index space is imports,
// then locals, in declaration order), so these are fixed constants
// ---------------------------------------------------------------------------

const FN_FD_WRITE: u32 = 0;
const FN_FD_READ: u32 = 1;
const FN_PATH_OPEN: u32 = 2;
const FN_FD_CLOSE: u32 = 3;
const FN_PROC_EXIT: u32 = 4;

const FN_DIE_MSG: u32 = 5;
const FN_DIE_OOB: u32 = 6;
const FN_DEC: u32 = 7;
const FN_OPEN_FILE: u32 = 8;
const FN_READ_FILE: u32 = 9;
const FN_WRITE_FILE: u32 = 10;
const FN_ALLOC: u32 = 11;

/// Forth word `w` becomes wasm function `FN_FIRST_WORD + w`.
const FN_FIRST_WORD: u32 = 12;

/// Runtime helper count (the functions between the imports and the words).
const FN_HELPERS: u32 = FN_FIRST_WORD - 5;

/// Locally-defined function count, as the function and code sections'
/// vectors report it: the 7 helpers, one per word, and `_start`. The
/// function *index* space includes the 5 imports, but these two sections'
/// counts do not — an off-by-five here makes every module the backend
/// emits invalid, which is why the count lives in one named place.
fn local_function_count(words: usize) -> u32 {
    FN_HELPERS + words as u32 + 1
}

// ---------------------------------------------------------------------------
// section ids / wasm opcodes
// ---------------------------------------------------------------------------

const SECTION_TYPE: u8 = 1;
const SECTION_IMPORT: u8 = 2;
const SECTION_FUNCTION: u8 = 3;
const SECTION_MEMORY: u8 = 5;
const SECTION_GLOBAL: u8 = 6;
const SECTION_EXPORT: u8 = 7;
const SECTION_CODE: u8 = 10;
const SECTION_DATA: u8 = 11;

const TYPE_FUNC: u8 = 0x60;
const VT_I32: u8 = 0x7f;
const VT_I64: u8 = 0x7e;
const BT_VOID: u8 = 0x40;

const OP_BLOCK: u8 = 0x02;
const OP_LOOP: u8 = 0x03;
const OP_IF: u8 = 0x04;
const OP_ELSE: u8 = 0x05;
const OP_END: u8 = 0x0b;
const OP_BR: u8 = 0x0c;
const OP_BR_IF: u8 = 0x0d;
const OP_RETURN: u8 = 0x0f;
const OP_CALL: u8 = 0x10;
const OP_DROP: u8 = 0x1a;
const OP_LOCAL_GET: u8 = 0x20;
const OP_LOCAL_SET: u8 = 0x21;
const OP_LOCAL_TEE: u8 = 0x22;
const OP_GLOBAL_GET: u8 = 0x23;
const OP_GLOBAL_SET: u8 = 0x24;
const OP_I32_LOAD: u8 = 0x28;
const OP_I64_LOAD: u8 = 0x29;
const OP_I64_LOAD8_U: u8 = 0x31;
const OP_I32_STORE: u8 = 0x36;
const OP_I64_STORE: u8 = 0x37;
const OP_I32_STORE8: u8 = 0x3a;
const OP_I32_CONST: u8 = 0x41;
const OP_I64_CONST: u8 = 0x42;
const OP_I32_EQZ: u8 = 0x45;
const OP_I32_LT_S: u8 = 0x48;
const OP_I32_GT_S: u8 = 0x4a;
const OP_I32_LE_S: u8 = 0x4c;
const OP_I32_ADD: u8 = 0x6a;
const OP_I32_SUB: u8 = 0x6b;
const OP_I32_AND: u8 = 0x71;
const OP_I32_OR: u8 = 0x72;
const OP_I64_EQZ: u8 = 0x50;
const OP_I64_EQ: u8 = 0x51;
const OP_I64_LT_S: u8 = 0x53;
const OP_I64_GT_S: u8 = 0x55;
const OP_I64_GT_U: u8 = 0x56;
const OP_I64_GE_S: u8 = 0x59;
const OP_I64_LE_S: u8 = 0x57;
const OP_I64_ADD: u8 = 0x7c;
const OP_I64_SUB: u8 = 0x7d;
const OP_I64_MUL: u8 = 0x7e;
const OP_I64_DIV_S: u8 = 0x7f;
const OP_I64_DIV_U: u8 = 0x80;
const OP_I64_REM_S: u8 = 0x81;
const OP_I64_REM_U: u8 = 0x82;
const OP_I64_AND: u8 = 0x83;
const OP_I64_OR: u8 = 0x84;
const OP_I64_XOR: u8 = 0x85;
const OP_I64_SHL: u8 = 0x86;
const OP_I64_SHR_U: u8 = 0x88;
const OP_I32_WRAP_I64: u8 = 0xa7;
const OP_I64_EXTEND_I32_U: u8 = 0xad;

// ---------------------------------------------------------------------------
// static runtime-error messages (errors.rs texts, prefix included)
// ---------------------------------------------------------------------------

const MSG_UNDER: &str = "runtime error: data stack underflow\n";
const MSG_OVER: &str = "runtime error: data stack overflow\n";
const MSG_RUNDER: &str = "runtime error: return stack underflow\n";
const MSG_ROVER: &str = "runtime error: return stack overflow\n";
const MSG_DIV0: &str = "runtime error: division by zero\n";
const MSG_OOM: &str = "runtime error: out of memory\n";
const MSG_FFI: &str = "runtime error: ffi is not supported on this backend\n";
const MSG_OOB1: &str = "runtime error: memory access out of bounds (address ";
const MSG_OOB2: &str = ")\n";

/// The message blob as data-segment bytes plus each message's (offset, len),
/// so no call site hand-computes an address into the scratch page.
struct Msgs {
    blob: Vec<u8>,
    under: (i32, i32),
    over: (i32, i32),
    runder: (i32, i32),
    rover: (i32, i32),
    div0: (i32, i32),
    oom: (i32, i32),
    ffi: (i32, i32),
    oob1: (i32, i32),
    oob2: (i32, i32),
}

impl Msgs {
    fn build() -> Msgs {
        let mut blob = Vec::new();
        let mut place = |text: &str| -> (i32, i32) {
            let at = (MSG_BASE + blob.len() as i32, text.len() as i32);
            blob.extend_from_slice(text.as_bytes());
            at
        };
        Msgs {
            under: place(MSG_UNDER),
            over: place(MSG_OVER),
            runder: place(MSG_RUNDER),
            rover: place(MSG_ROVER),
            div0: place(MSG_DIV0),
            oom: place(MSG_OOM),
            ffi: place(MSG_FFI),
            oob1: place(MSG_OOB1),
            oob2: place(MSG_OOB2),
            blob,
        }
    }
}

/// Absolute branch target of `inst` at `pc` (`pc + 1 + offset`), if any.
fn branch_target(inst: &Inst, pc: usize) -> Option<usize> {
    match inst {
        Inst::Branch(off) | Inst::ZeroBranch(off) => Some((pc as i64 + 1 + *off as i64) as usize),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// module assembly
// ---------------------------------------------------------------------------

/// Lowers a whole program to a `.wasm` module: the WASI imports, the five
/// machine-state globals, one function per word plus the runtime helpers and
/// `_start` (which just calls the entry word), the program's data section at
/// address 0, and the static error-message blob in the scratch page.
pub fn compile_program(program: &Program) -> Vec<u8> {
    let msgs = Msgs::build();

    let mut module = Vec::new();
    module.extend_from_slice(b"\0asm");
    module.extend_from_slice(&[1, 0, 0, 0]);

    section(&mut module, SECTION_TYPE, &type_section());
    section(&mut module, SECTION_IMPORT, &import_section());
    section(&mut module, SECTION_FUNCTION, &function_section(program));
    section(&mut module, SECTION_MEMORY, &memory_section());
    section(&mut module, SECTION_GLOBAL, &global_section(program));
    section(&mut module, SECTION_EXPORT, &export_section(program));
    section(&mut module, SECTION_CODE, &code_section(program, &msgs));
    section(&mut module, SECTION_DATA, &data_section(program, &msgs));

    module
}

fn type_section() -> Vec<u8> {
    let mut out = Vec::new();
    uleb(&mut out, TYPE_COUNT as u64);

    // 0: the 4-arg WASI calls, fd_write and fd_read.
    out.push(TYPE_FUNC);
    uleb(&mut out, 4);
    out.extend([VT_I32; 4]);
    uleb(&mut out, 1);
    out.push(VT_I32);

    // 1: path_open — the full 9-arg form: the path arrives as ptr+len, the
    // opened fd comes back through an out-param, errno returns. A functype
    // is 0x60 then a *counted* parameter vector, so the 9 needs its own
    // ULEB128 ahead of the valtype bytes — omitting it (an easy mistake
    // since the other types' counts make the pattern look optional) shifts
    // every following parse and invalidates the whole module.
    out.push(TYPE_FUNC);
    uleb(&mut out, 9);
    out.extend([VT_I32; 5]);
    out.extend([VT_I64; 2]);
    out.extend([VT_I32; 2]);
    uleb(&mut out, 1);
    out.push(VT_I32);

    // 2: fd_close.
    out.push(TYPE_FUNC);
    uleb(&mut out, 1);
    out.push(VT_I32);
    uleb(&mut out, 1);
    out.push(VT_I32);

    // 3: proc_exit — the only WASI import that doesn't return.
    out.push(TYPE_FUNC);
    uleb(&mut out, 1);
    out.push(VT_I32);
    uleb(&mut out, 0);

    // 4: () -> () — every Forth word and _start.
    out.push(TYPE_FUNC);
    uleb(&mut out, 0);
    uleb(&mut out, 0);

    // 5: $die_msg(ptr, len).
    out.push(TYPE_FUNC);
    uleb(&mut out, 2);
    out.extend([VT_I32; 2]);
    uleb(&mut out, 0);

    // 6: $die_oob(addr).
    out.push(TYPE_FUNC);
    uleb(&mut out, 1);
    out.push(VT_I64);
    uleb(&mut out, 0);

    // 7: $dec(value, end_ptr) -> start_ptr.
    out.push(TYPE_FUNC);
    uleb(&mut out, 2);
    out.push(VT_I64);
    out.push(VT_I32);
    uleb(&mut out, 1);
    out.push(VT_I32);

    // 8: (i64, i64, i64) -> i64 — the open/read/write-file helpers.
    out.push(TYPE_FUNC);
    uleb(&mut out, 3);
    out.extend([VT_I64; 3]);
    uleb(&mut out, 1);
    out.push(VT_I64);

    // 9: (i64) -> i64 — $alloc.
    out.push(TYPE_FUNC);
    uleb(&mut out, 1);
    out.push(VT_I64);
    uleb(&mut out, 1);
    out.push(VT_I64);

    out
}

fn import_section() -> Vec<u8> {
    let mut out = Vec::new();
    uleb(&mut out, 5);
    import_func(&mut out, "wasi_snapshot_preview1", "fd_write", TY_WASI4);
    import_func(&mut out, "wasi_snapshot_preview1", "fd_read", TY_WASI4);
    import_func(
        &mut out,
        "wasi_snapshot_preview1",
        "path_open",
        TY_PATH_OPEN,
    );
    import_func(&mut out, "wasi_snapshot_preview1", "fd_close", TY_FD_CLOSE);
    import_func(
        &mut out,
        "wasi_snapshot_preview1",
        "proc_exit",
        TY_PROC_EXIT,
    );
    out
}

fn import_func(out: &mut Vec<u8>, module: &str, name: &str, type_index: u32) {
    byte_vec(out, module.as_bytes());
    byte_vec(out, name.as_bytes());
    out.push(0x00); // import kind: function
    uleb(out, type_index as u64);
}

/// Declaration order *is* the function index space: the 5 imports, then the
/// 7 runtime helpers, then one entry per word, then `_start`. This section
/// lists only the locally-defined ones (see [`local_function_count`]).
fn function_section(program: &Program) -> Vec<u8> {
    let mut out = Vec::new();
    uleb(&mut out, local_function_count(program.words.len()) as u64);
    for ty in [
        TY_DIE_MSG, TY_DIE_OOB, TY_DEC, TY_FILE3, TY_FILE3, TY_FILE3, TY_ALLOC,
    ] {
        uleb(&mut out, ty as u64);
    }
    for _ in &program.words {
        uleb(&mut out, TY_VOID as u64);
    }
    uleb(&mut out, TY_VOID as u64); // _start
    out
}

fn memory_section() -> Vec<u8> {
    let mut out = Vec::new();
    uleb(&mut out, 1);
    out.push(0x01); // limits flag: min and max both present
    uleb(&mut out, PAGES);
    uleb(&mut out, PAGES); // min == max: fixed memory, no memory.grow
    out
}

fn global_section(program: &Program) -> Vec<u8> {
    // ram_len starts at max(1 MiB, data_len) exactly like the engine, and
    // `here` starts at ram_len — the bump allocator's first allocation sits
    // above the data section, rounded up to 8.
    let ram_len = (1u64 << 20).max(program.data.len() as u64) as i64;

    let mut out = Vec::new();
    uleb(&mut out, 5);

    let global = |out: &mut Vec<u8>, valtype: u8, op: u8, value: i64| {
        out.push(valtype);
        out.push(0x01); // mutable
        out.push(op);
        sleb(out, value);
        out.push(OP_END);
    };

    // sp: data stack pointer, starts at the region base (empty stack).
    global(&mut out, VT_I32, OP_I32_CONST, DSTACK_BASE as i64);
    // rp: return stack pointer, same convention.
    global(&mut out, VT_I32, OP_I32_CONST, RSTACK_BASE as i64);
    // depth: Forth call-depth counter (checked in each word's prologue).
    global(&mut out, VT_I32, OP_I32_CONST, 0);
    // ram_len: logical valid-RAM length in bytes.
    global(&mut out, VT_I64, OP_I64_CONST, ram_len);
    // here: bump pointer for ALLOC.
    global(&mut out, VT_I64, OP_I64_CONST, ram_len);

    out
}

fn export_section(program: &Program) -> Vec<u8> {
    let start = FN_FIRST_WORD + program.words.len() as u32;
    let mut out = Vec::new();
    uleb(&mut out, 2);
    // _start is what every WASI host looks up to run a command module.
    export_entry(&mut out, "_start", 0x00, start);
    // memory is exported for the browser bundle's shim: its fd_write/
    // fd_read implementations must read the iovecs (and copy read data) out
    // of linear memory, and the module defines its own memory rather than
    // importing one.
    export_entry(&mut out, "memory", 0x02, 0);
    out
}

fn export_entry(out: &mut Vec<u8>, name: &str, kind: u8, index: u32) {
    byte_vec(out, name.as_bytes());
    out.push(kind);
    uleb(out, index as u64);
}

fn code_section(program: &Program, msgs: &Msgs) -> Vec<u8> {
    let mut out = Vec::new();
    uleb(&mut out, local_function_count(program.words.len()) as u64);
    let mut body = |bytes: &[u8]| {
        uleb(&mut out, bytes.len() as u64);
        out.extend_from_slice(bytes);
    };

    body(&fn_die_msg());
    body(&fn_die_oob(msgs));
    body(&fn_dec());
    body(&fn_open_file());
    body(&fn_read_or_write(false));
    body(&fn_read_or_write(true));
    body(&fn_alloc(msgs));
    for word in &program.words {
        body(&compile_word_body(word, msgs));
    }

    // _start: nothing but the call into the entry word. _start is not a
    // Forth word, so it takes no depth prologue — the entry word's own
    // prologue counts it as depth 1.
    let mut f = Func::new();
    uleb(&mut f.code, 0); // no locals
    f.call(FN_FIRST_WORD + program.entry as u32);
    f.end();
    body(&f.code);

    out
}

fn data_section(program: &Program, msgs: &Msgs) -> Vec<u8> {
    let mut out = Vec::new();
    uleb(&mut out, if program.data.is_empty() { 1 } else { 2 });
    if !program.data.is_empty() {
        // The Forth data section (strings, VARIABLEs) at address 0 —
        // address 0 is valid RAM in this contract, unlike C.
        active_segment(&mut out, 0, &program.data);
    }
    // The error-message blob in the scratch page, above both stack regions;
    // user RAM can never reach it because ram_len <= 2^30 < RSTACK_BASE.
    active_segment(&mut out, MSG_BASE, &msgs.blob);
    out
}

fn active_segment(out: &mut Vec<u8>, offset: i32, bytes: &[u8]) {
    uleb(out, 0); // flags: active, memory 0
    out.push(OP_I32_CONST);
    sleb(out, offset as i64);
    out.push(OP_END);
    byte_vec(out, bytes);
}

// ---------------------------------------------------------------------------
// the Func emitter: locals declaration + instruction stream
// ---------------------------------------------------------------------------

struct Func {
    code: Vec<u8>,
}

impl Func {
    fn new() -> Func {
        Func { code: Vec::new() }
    }

    fn op(&mut self, byte: u8) {
        self.code.push(byte);
    }

    fn op_block(&mut self, blocktype: u8) {
        self.code.push(OP_BLOCK);
        self.code.push(blocktype);
    }

    fn op_loop(&mut self, blocktype: u8) {
        self.code.push(OP_LOOP);
        self.code.push(blocktype);
    }

    fn op_if(&mut self, blocktype: u8) {
        self.code.push(OP_IF);
        self.code.push(blocktype);
    }

    fn op_else(&mut self) {
        self.code.push(OP_ELSE);
    }

    fn end(&mut self) {
        self.code.push(OP_END);
    }

    fn br(&mut self, depth: u32) {
        self.code.push(OP_BR);
        uleb(&mut self.code, depth as u64);
    }

    fn br_if(&mut self, depth: u32) {
        self.code.push(OP_BR_IF);
        uleb(&mut self.code, depth as u64);
    }

    fn ret(&mut self) {
        self.code.push(OP_RETURN);
    }

    fn call(&mut self, func: u32) {
        self.code.push(OP_CALL);
        uleb(&mut self.code, func as u64);
    }

    fn drop(&mut self) {
        self.code.push(OP_DROP);
    }

    fn local_get(&mut self, local: u32) {
        self.code.push(OP_LOCAL_GET);
        uleb(&mut self.code, local as u64);
    }

    fn local_set(&mut self, local: u32) {
        self.code.push(OP_LOCAL_SET);
        uleb(&mut self.code, local as u64);
    }

    fn local_tee(&mut self, local: u32) {
        self.code.push(OP_LOCAL_TEE);
        uleb(&mut self.code, local as u64);
    }

    fn global_get(&mut self, global: u32) {
        self.code.push(OP_GLOBAL_GET);
        uleb(&mut self.code, global as u64);
    }

    fn global_set(&mut self, global: u32) {
        self.code.push(OP_GLOBAL_SET);
        uleb(&mut self.code, global as u64);
    }

    fn memarg(&mut self, align: u32, offset: u32) {
        uleb(&mut self.code, align as u64);
        uleb(&mut self.code, offset as u64);
    }

    fn op_i32_load(&mut self, align: u32, offset: u32) {
        self.code.push(OP_I32_LOAD);
        self.memarg(align, offset);
    }

    fn op_i64_load(&mut self, align: u32, offset: u32) {
        self.code.push(OP_I64_LOAD);
        self.memarg(align, offset);
    }

    fn op_i64_load8_u(&mut self, align: u32, offset: u32) {
        self.code.push(OP_I64_LOAD8_U);
        self.memarg(align, offset);
    }

    fn op_i32_store(&mut self, align: u32, offset: u32) {
        self.code.push(OP_I32_STORE);
        self.memarg(align, offset);
    }

    fn op_i64_store(&mut self, align: u32, offset: u32) {
        self.code.push(OP_I64_STORE);
        self.memarg(align, offset);
    }

    fn op_i32_store8(&mut self, align: u32, offset: u32) {
        self.code.push(OP_I32_STORE8);
        self.memarg(align, offset);
    }

    fn i32_const(&mut self, value: i32) {
        self.code.push(OP_I32_CONST);
        sleb(&mut self.code, value as i64);
    }

    fn i64_const(&mut self, value: i64) {
        self.code.push(OP_I64_CONST);
        sleb(&mut self.code, value);
    }
}

/// fd_write/fd_read's shared 4-arg call shape: (fd, iovs, iovs_len, out),
/// leaving the errno on the stack for the caller to test.
fn wasi4(f: &mut Func, fd: i32, func: u32) {
    f.i32_const(fd);
    f.i32_const(IOV_BASE);
    f.i32_const(1);
    f.i32_const(IOV_OUT);
    f.call(func);
}

// ---------------------------------------------------------------------------
// runtime helper functions
// ---------------------------------------------------------------------------

/// $die_msg(ptr, len): one stderr write, then exit(1). The exact "runtime
/// error: <text>\n" comes from the static blob the caller points at.
fn fn_die_msg() -> Vec<u8> {
    let mut f = Func::new();
    uleb(&mut f.code, 0); // no locals
                          // iov[0] = {ptr, len} with the caller's params.
    f.i32_const(IOV_BASE);
    f.local_get(0);
    f.op_i32_store(2, 0);
    f.i32_const(IOV_BASE + 4);
    f.local_get(1);
    f.op_i32_store(2, 0);
    // fd_write(2, iov, 1, &nwritten); a failed stderr write has nowhere to
    // be reported, so the errno is dropped.
    wasi4(&mut f, 2, FN_FD_WRITE);
    f.drop();
    f.i32_const(1);
    f.call(FN_PROC_EXIT);
    f.end();
    f.code
}

/// $die_oob(addr): `runtime error: memory access out of bounds (address N)`
/// with N the *signed* address, so the digits are produced at runtime — one
/// fd_write over a 3-part iovec (prefix, digits, ")\n").
fn fn_die_oob(msgs: &Msgs) -> Vec<u8> {
    let mut f = Func::new();
    // one i32 local past the (i64 addr) param: the digit string's start.
    // One locals *group* of one i32 — the leading 1s are group count then
    // local count, easy to fumble into "2 1 7f" which leaves a phantom
    // second group for the first instruction byte to fail to be.
    uleb(&mut f.code, 1);
    uleb(&mut f.code, 1);
    f.code.push(VT_I32);

    // $dec writes the decimal expansion backwards from SCRATCH_END and
    // returns its start.
    f.local_get(0);
    f.i32_const(SCRATCH_END);
    f.call(FN_DEC);
    f.local_set(1);

    // iov[0] = {oob1.ptr, oob1.len}
    f.i32_const(IOV_BASE);
    f.i32_const(msgs.oob1.0);
    f.op_i32_store(2, 0);
    f.i32_const(IOV_BASE + 4);
    f.i32_const(msgs.oob1.1);
    f.op_i32_store(2, 0);
    // iov[1] = {digit_start, SCRATCH_END - digit_start}
    f.i32_const(IOV_BASE + 8);
    f.local_get(1);
    f.op_i32_store(2, 0);
    f.i32_const(IOV_BASE + 12);
    f.i32_const(SCRATCH_END);
    f.local_get(1);
    f.op(OP_I32_SUB);
    f.op_i32_store(2, 0);
    // iov[2] = {oob2.ptr, 2}  (the ")\n" tail)
    f.i32_const(IOV_BASE + 16);
    f.i32_const(msgs.oob2.0);
    f.op_i32_store(2, 0);
    f.i32_const(IOV_BASE + 20);
    f.i32_const(msgs.oob2.1);
    f.op_i32_store(2, 0);

    f.i32_const(2);
    f.i32_const(IOV_BASE);
    f.i32_const(3);
    f.i32_const(IOV_OUT);
    f.call(FN_FD_WRITE);
    f.drop();
    f.i32_const(1);
    f.call(FN_PROC_EXIT);
    f.end();
    f.code
}

/// $dec(value, end_ptr) -> start_ptr: writes value's signed decimal form
/// ending at end_ptr (exclusive), most significant digit first, and returns
/// the start. i64::MIN is handled by keeping the magnitude as an i64 bit
/// pattern and using the *unsigned* div/rem — the magnitude 2^63 has no
/// positive i64.
fn fn_dec() -> Vec<u8> {
    let mut f = Func::new();
    // params: 0 = value (i64), 1 = end_ptr (i32); locals: 2 = mag, 3 = p.
    uleb(&mut f.code, 2);
    uleb(&mut f.code, 1);
    f.code.push(VT_I64);
    uleb(&mut f.code, 1);
    f.code.push(VT_I32);

    // p = end_ptr — the digit cursor the loop pre-decrements from. Locals
    // start at 0, so skipping this would store at 0xFFFFFFFF.. and trap
    // instead of printing: exactly the miscompile the OOB e2e case catches.
    f.local_get(1);
    f.local_set(3);

    // mag = value < 0 ? 0 - value : value
    f.local_get(0);
    f.i64_const(0);
    f.op(OP_I64_LT_S);
    f.op_if(VT_I64);
    f.i64_const(0);
    f.local_get(0);
    f.op(OP_I64_SUB);
    f.op_else();
    f.local_get(0);
    f.end();
    f.local_set(2);

    // do { *--p = '0' + mag % 10; mag /= 10; } while (mag); the do-while
    // shape writes at least one digit, so value 0 prints "0".
    f.op_loop(BT_VOID);
    f.local_get(3);
    f.i32_const(1);
    f.op(OP_I32_SUB);
    f.local_set(3);
    f.local_get(3);
    f.local_get(2);
    f.i64_const(10);
    f.op(OP_I64_REM_U);
    f.i64_const(48);
    f.op(OP_I64_ADD);
    f.op(OP_I32_WRAP_I64);
    f.op_i32_store8(0, 0);
    f.local_get(2);
    f.i64_const(10);
    f.op(OP_I64_DIV_U);
    f.local_set(2);
    f.local_get(2);
    f.op(OP_I64_EQZ);
    f.op(OP_I32_EQZ);
    f.br_if(0);
    f.end();

    // negative: prepend '-' one slot below the digits.
    f.local_get(0);
    f.i64_const(0);
    f.op(OP_I64_LT_S);
    f.op_if(BT_VOID);
    f.local_get(3);
    f.i32_const(1);
    f.op(OP_I32_SUB);
    f.local_tee(3);
    f.i32_const(45); // '-'
    f.op_i32_store8(0, 0);
    f.end();

    f.local_get(3);
    f.end();
    f.code
}

/// $open_file(addr, len, mode) -> fd | -1. The WASI oflags bits are
/// O_CREAT = 1<<0 and O_TRUNC = 1<<3, so mode 1 (write, create/truncate)
/// maps to 9 and mode 2 (read+write, create) to 1.
fn fn_open_file() -> Vec<u8> {
    let mut f = Func::new();
    // params: 0 = addr, 1 = len, 2 = mode (i64); local: 3 = oflags (i32).
    uleb(&mut f.code, 1);
    uleb(&mut f.code, 1);
    f.code.push(VT_I32);

    // read_bytes(addr, len): the path must live in valid RAM, checked like
    // the engine's read_bytes — a negative len counts as (u64) huge and
    // fails the same compare.
    f.local_get(0);
    f.i64_const(0);
    f.op(OP_I64_LT_S);
    f.local_get(1);
    f.i64_const(0);
    f.op(OP_I64_LT_S);
    f.op(OP_I32_OR);
    f.local_get(0);
    f.local_get(1);
    f.op(OP_I64_ADD);
    f.global_get(G_RAMLEN);
    f.op(OP_I64_GT_U);
    f.op(OP_I32_OR);
    f.op_if(BT_VOID);
    f.local_get(0);
    f.call(FN_DIE_OOB);
    f.end();

    // valid = 0 <= mode <= 2 — StdioHost's open_file returns -1 for any
    // other mode without touching the filesystem.
    f.local_get(2);
    f.i64_const(0);
    f.op(OP_I64_GE_S);
    f.local_get(2);
    f.i64_const(2);
    f.op(OP_I64_LE_S);
    f.op(OP_I32_AND);
    f.op_if(VT_I64);
    f.local_get(2);
    f.i64_const(1);
    f.op(OP_I64_EQ);
    f.op_if(VT_I32);
    f.i32_const(9); // O_CREAT | O_TRUNC
    f.op_else();
    f.local_get(2);
    f.i64_const(2);
    f.op(OP_I64_EQ);
    f.op_if(VT_I32);
    f.i32_const(1); // O_CREAT
    f.op_else();
    f.i32_const(0);
    f.end();
    f.end();
    f.local_set(3);

    // path_open(3, 0, addr, len, oflags, ~0, 0, 0, &fd): always relative
    // to preopen fd 3 — `wasmtime run --dir .` provides it; without any
    // preopen it fails with an errno and OPEN-FILE pushes -1, like opening
    // a missing file. Requesting all rights lets the preopen's own grant
    // decide read/write.
    f.i32_const(3);
    f.i32_const(0);
    f.local_get(0);
    f.op(OP_I32_WRAP_I64);
    f.local_get(1);
    f.op(OP_I32_WRAP_I64);
    f.local_get(3);
    f.i64_const(-1); // rights_base: all of them
    f.i64_const(-1); // rights_inheriting: all of them
    f.i32_const(0); // fd_flags
    f.i32_const(IOV_OUT); // opened fd out-param
    f.call(FN_PATH_OPEN);
    f.op(OP_I32_EQZ);
    f.op_if(VT_I64);
    f.i32_const(IOV_OUT);
    f.op_i32_load(2, 0);
    f.op(OP_I64_EXTEND_I32_U);
    f.op_else();
    f.i64_const(-1);
    f.end();
    f.op_else();
    f.i64_const(-1);
    f.end();
    f.end();
    f.code
}

/// READ-FILE / WRITE-FILE share a shape: (fd, addr, len) -> n. The len and
/// range checks mirror the engine's order exactly — both report the failure
/// as an out-of-bounds access at *addr*, checked before the WASI call so a
/// bad buffer never reaches fd_read/fd_write.
fn fn_read_or_write(write: bool) -> Vec<u8> {
    let mut f = Func::new();
    uleb(&mut f.code, 0); // no locals

    // len < 0 || len > u32::MAX -> OOB(addr) (the engine clamps the iovec
    // length to u32 first).
    f.local_get(2);
    f.i64_const(0);
    f.op(OP_I64_LT_S);
    f.local_get(2);
    f.i64_const(u32::MAX as i64);
    f.op(OP_I64_GT_S);
    f.op(OP_I32_OR);
    f.op_if(BT_VOID);
    f.local_get(1);
    f.call(FN_DIE_OOB);
    f.end();

    // addr < 0 || addr + len > ram_len -> OOB(addr)
    f.local_get(1);
    f.i64_const(0);
    f.op(OP_I64_LT_S);
    f.local_get(1);
    f.local_get(2);
    f.op(OP_I64_ADD);
    f.global_get(G_RAMLEN);
    f.op(OP_I64_GT_U);
    f.op(OP_I32_OR);
    f.op_if(BT_VOID);
    f.local_get(1);
    f.call(FN_DIE_OOB);
    f.end();

    // iov[0] = {addr, len} — the iovec points straight into user RAM, no
    // copy needed.
    f.i32_const(IOV_BASE);
    f.local_get(1);
    f.op(OP_I32_WRAP_I64);
    f.op_i32_store(2, 0);
    f.i32_const(IOV_BASE + 4);
    f.local_get(2);
    f.op(OP_I32_WRAP_I64);
    f.op_i32_store(2, 0);

    // errno = fd_read/fd_write(fd, iov, 1, &n); errno != 0 -> -1 else n.
    f.local_get(0);
    f.op(OP_I32_WRAP_I64);
    f.i32_const(IOV_BASE);
    f.i32_const(1);
    f.i32_const(IOV_OUT);
    f.call(if write { FN_FD_WRITE } else { FN_FD_READ });
    f.op(OP_I32_EQZ);
    f.op_if(VT_I64);
    f.i32_const(IOV_OUT);
    f.op_i32_load(2, 0);
    f.op(OP_I64_EXTEND_I32_U);
    f.op_else();
    f.i64_const(-1);
    f.end();
    f.end();
    f.code
}

/// $alloc(n) -> addr: the engine's bump allocator verbatim — aligned =
/// (here + 7) & ~7; n outside [0, 2^30] or aligned + n past 2^30 is
/// `out of memory`; ram_len grows to cover new_here; here moves; the
/// *aligned* base is returned.
fn fn_alloc(msgs: &Msgs) -> Vec<u8> {
    let mut f = Func::new();
    // params: 0 = n (i64); locals: 1 = aligned, 2 = new_here (i64) — one
    // group of two i64s (group count 1, local count 2).
    uleb(&mut f.code, 1);
    uleb(&mut f.code, 2);
    f.code.push(VT_I64);

    // aligned = (here + 7) & ~7
    f.global_get(G_HERE);
    f.i64_const(7);
    f.op(OP_I64_ADD);
    f.i64_const(-8);
    f.op(OP_I64_AND);
    f.local_set(1);

    // n < 0 || n > RAM_MAX -> out of memory
    f.local_get(0);
    f.i64_const(0);
    f.op(OP_I64_LT_S);
    f.local_get(0);
    f.i64_const(1 << 30);
    f.op(OP_I64_GT_S);
    f.op(OP_I32_OR);
    f.op_if(BT_VOID);
    die_msg(&mut f, msgs.oom);
    f.end();

    // new_here = aligned + n; > RAM_MAX -> out of memory
    f.local_get(1);
    f.local_get(0);
    f.op(OP_I64_ADD);
    f.local_set(2);
    f.local_get(2);
    f.i64_const(1 << 30);
    f.op(OP_I64_GT_S);
    f.op_if(BT_VOID);
    die_msg(&mut f, msgs.oom);
    f.end();

    // if (new_here > ram_len) ram_len = new_here
    f.local_get(2);
    f.global_get(G_RAMLEN);
    f.op(OP_I64_GT_S);
    f.op_if(BT_VOID);
    f.local_get(2);
    f.global_set(G_RAMLEN);
    f.end();

    f.local_get(2);
    f.global_set(G_HERE);
    f.local_get(1);
    f.end();
    f.code
}

/// `call $die_msg` with a static message's (offset, len).
fn die_msg(f: &mut Func, msg: (i32, i32)) {
    f.i32_const(msg.0);
    f.i32_const(msg.1);
    f.call(FN_DIE_MSG);
}

// ---------------------------------------------------------------------------
// word bodies: the block tower
// ---------------------------------------------------------------------------

/// One open label in a word body's tower: the IR position it belongs to,
/// whether it is a `loop` (backward target) or a `block` (forward target),
/// and the position its `end` is emitted at — the target itself for a
/// block, one past the last branch site for a loop.
struct TowerLabel {
    pos: usize,
    is_loop: bool,
    close: usize,
}

/// The tower plan for one word body: which positions open a backward-target
/// loop (with each loop's close position), and which forward-target blocks
/// open at each position.
struct TowerGen {
    labels: Vec<TowerLabel>,
    open_loop: Vec<bool>,
    loop_close: Vec<usize>,
    open_blocks: Vec<Vec<usize>>,
}

impl TowerGen {
    /// Scans the body's branches and places every label:
    ///
    /// - backward targets (a branch at/after the position jumping back to
    ///   it) get a `loop` opened at that position, closed one past the
    ///   *last* branch to it — the latest position the loop still needs to
    ///   be open, and the earliest that lets a forward block enclosing the
    ///   whole loop close after it;
    /// - forward targets get a `block` closed at the target itself,
    ///   opened at the innermost loop still open *at the target* (or the
    ///   top of the body), never later than the first branch site that
    ///   needs it.
    ///
    /// Both placements are load-bearing. A loop held open to the body end
    /// (the naive scheme) makes `IF ... BEGIN ... UNTIL ... THEN` — or
    /// `DO ... LOOP`'s own exit branch — unlowerable: the enclosing block
    /// would have to end while the loop inside it is still open, and the
    /// `end` at the target would close the loop instead. Conversely, a
    /// block opened outside every loop breaks on `BEGIN ... IF ... THEN
    /// ... UNTIL`: the IF's exit must end *inside* the loop, so the block
    /// has to open inside it. Opening a forward block inside exactly the
    /// loops still open at its close position satisfies both; a jump from
    /// before a loop head into that loop's live span (irreducible flow,
    /// which no balanced Forth source produces) breaks the
    /// first-branch-site half of the rule and is rejected loudly instead
    /// of miscompiled.
    fn plan(body: &[Inst]) -> TowerGen {
        let len = body.len();
        let mut forward = vec![false; len + 1];
        let mut backward = vec![false; len + 1];
        let mut first_site = vec![usize::MAX; len + 1];
        let mut last_site = vec![0usize; len + 1];
        for (p, inst) in body.iter().enumerate() {
            if let Some(t) = branch_target(inst, p) {
                assert!(
                    t <= len,
                    "fwasm: branch target {t} leaves the word body (len {len}) — malformed IR"
                );
                if t > p {
                    forward[t] = true;
                    first_site[t] = first_site[t].min(p);
                } else {
                    backward[t] = true;
                    last_site[t] = last_site[t].max(p);
                }
            }
        }

        let mut loop_close = vec![0usize; len + 1];
        for t in 0..=len {
            if backward[t] {
                loop_close[t] = last_site[t] + 1;
            }
        }

        // For each forward target t, the innermost loop still open at t is
        // the loop with the largest head h < t whose close is > t. A sweep
        // with an "active" list keeps that linear: heads enter in ascending
        // order, proper nesting keeps their closes descending (an inner
        // loop outliving its enclosing loop is the one shape the sweep
        // refuses), and a loop whose close has passed t drops off the deep
        // end. A loop closing exactly *at* t counts as closed here: both
        // close orders at a shared position are valid nesting, and reading
        // it as closed is what lets `IF ... BEGIN ... UNTIL ... THEN`
        // place its block at the top of the body.
        let mut open_blocks: Vec<Vec<usize>> = vec![Vec::new(); len + 1];
        let mut active: Vec<(usize, usize)> = Vec::new(); // (head, close), heads ascending
        for t in 0..=len {
            while active.last().is_some_and(|&(_, c)| c <= t) {
                active.pop();
            }
            if forward[t] {
                let open_at = active.last().map_or(0, |&(h, _)| h);
                assert!(
                    open_at <= first_site[t],
                    "fwasm: irreducible control flow (branch into a loop body at {t}) \
                     cannot be lowered to structured wasm"
                );
                open_blocks[open_at].push(t);
            }
            if backward[t] {
                if let Some(&(_, c_last)) = active.last() {
                    assert!(
                        loop_close[t] <= c_last,
                        "fwasm: loop at {t} outlives its enclosing loop — improper nesting"
                    );
                }
                active.push((t, loop_close[t]));
            }
        }
        // Several blocks may open at the same position; descending target
        // order keeps the larger target outermost so nested forward targets
        // (IF/ELSE/THEN's two exits) close innermost-first, correctly —
        // closes always happen in ascending target order, which the stack
        // ordering then matches label-for-label.
        for v in open_blocks.iter_mut() {
            v.sort_unstable_by(|a, b| b.cmp(a));
        }

        TowerGen {
            labels: Vec::new(),
            open_loop: backward,
            loop_close,
            open_blocks,
        }
    }

    /// Label depth for a branch at position `p` to absolute target `t`:
    /// forward targets (t > p) branch to the BLOCK for t, backward targets
    /// to the LOOP at t. Depth counts outward through the live label
    /// stack, bottom = outermost; a missing label is a codegen bug and
    /// panics instead of emitting a wrong depth.
    fn depth(&self, t: usize, p: usize) -> u32 {
        let want_loop = t <= p;
        let idx = self
            .labels
            .iter()
            .rposition(|l| l.pos == t && l.is_loop == want_loop)
            .unwrap_or_else(|| {
                panic!("fwasm: no tower label for branch target {t} at {p} — codegen bug")
            });
        (self.labels.len() - 1 - idx) as u32
    }
}

/// Emits one Forth word as a wasm function: depth prologue, the
/// tower-planned body with every label closed exactly at its planned
/// position, the function end.
fn compile_word_body(body: &[Inst], msgs: &Msgs) -> Vec<u8> {
    let mut f = Func::new();
    // 3 x i64 scratch locals (L_T0..L_T2).
    uleb(&mut f.code, 1);
    uleb(&mut f.code, 3);
    f.code.push(VT_I64);

    // Prologue: count this frame; > 65536 deep is the contract's return
    // stack overflow (the wasm call stack would instead trap with the
    // runtime's own, differently-worded exhaustion error). The entry word
    // enters at depth 1, standing in for the reference return stack's
    // sentinel slot — so both admit the same 65535 nested calls below it.
    f.global_get(G_DEPTH);
    f.i32_const(1);
    f.op(OP_I32_ADD);
    f.global_set(G_DEPTH);
    f.global_get(G_DEPTH);
    f.i32_const(65_536);
    f.op(OP_I32_GT_S);
    f.op_if(BT_VOID);
    die_msg(&mut f, msgs.rover);
    f.end();

    let mut tower = TowerGen::plan(body);
    let len = body.len();
    for p in 0..=len {
        // Every label planned to close at p ends here, innermost first —
        // the stack top is the innermost, and the plan guarantees the
        // closes at any one position form a stack suffix, so popping while
        // the top matches emits the `end`s in nesting order. A block's end
        // lands *before* the position's opens and instruction, so a `br`
        // to it resumes exactly at the target.
        while let Some(top) = tower.labels.last() {
            assert!(
                top.close >= p,
                "fwasm: label for position {} should have closed before {p} — plan bug",
                top.pos
            );
            if top.close != p {
                break;
            }
            f.op(OP_END);
            tower.labels.pop();
        }
        if p == len {
            break;
        }
        // A backward target reached: open its loop, held until
        // loop_close[p]. A forward block constrained to open inside this
        // loop opens right after it (the order below), so the block nests
        // inside and its later close can only end its own label.
        if tower.open_loop[p] {
            f.op_loop(BT_VOID);
            tower.labels.push(TowerLabel {
                pos: p,
                is_loop: true,
                close: tower.loop_close[p],
            });
        }
        for &t in &tower.open_blocks[p] {
            f.op_block(BT_VOID);
            tower.labels.push(TowerLabel {
                pos: t,
                is_loop: false,
                close: t,
            });
        }
        emit_inst(&mut f, &tower, &body[p], p, msgs);
    }
    assert!(
        tower.labels.is_empty(),
        "fwasm: labels left open at the end of a word body — plan bug"
    );
    // Defensive frame-count restore for a body that falls off the end
    // without a Ret — only reachable through IR the compiler never emits
    // (every body ends in Ret); every real exit goes through Ret's own
    // decrement-and-return. Unreachable after a trailing return is still
    // valid wasm.
    f.global_get(G_DEPTH);
    f.i32_const(1);
    f.op(OP_I32_SUB);
    f.global_set(G_DEPTH);
    f.end();
    f.code
}

// ---------------------------------------------------------------------------
// per-instruction lowering (engine.rs is ground truth for every arm)
// ---------------------------------------------------------------------------

/// Data-stack push: overflow check first (the engine's dpush checks before
/// storing), then store at `sp`, then bump — a failed push never touches
/// `sp`.
fn push<F: FnOnce(&mut Func)>(f: &mut Func, msgs: &Msgs, value: F) {
    f.global_get(G_SP);
    f.i32_const(DSTACK_END - 8);
    f.op(OP_I32_GT_S);
    f.op_if(BT_VOID);
    die_msg(f, msgs.over);
    f.end();
    f.global_get(G_SP);
    value(f);
    // Stack cells are 8-aligned by construction (DSTACK_BASE and every
    // bump are multiples of 8), so align=3 is exact.
    f.op_i64_store(3, 0);
    f.global_get(G_SP);
    f.i32_const(8);
    f.op(OP_I32_ADD);
    f.global_set(G_SP);
}

/// Data-stack pop into local `l`: `sp -= 8`, underflow check, load.
fn pop_local(f: &mut Func, msgs: &Msgs, l: u32) {
    pop_load(f, msgs);
    f.local_set(l);
}

/// Data-stack pop leaving the value on the wasm operand stack, for ops that
/// consume it immediately (ZeroBranch's test, Drop).
fn pop_load(f: &mut Func, msgs: &Msgs) {
    f.global_get(G_SP);
    f.i32_const(8);
    f.op(OP_I32_SUB);
    f.global_set(G_SP);
    f.global_get(G_SP);
    f.i32_const(DSTACK_BASE);
    f.op(OP_I32_LT_S);
    f.op_if(BT_VOID);
    die_msg(f, msgs.under);
    f.end();
    f.global_get(G_SP);
    f.op_i64_load(3, 0);
}

/// `push` of a local's value.
fn push_local(f: &mut Func, msgs: &Msgs, l: u32) {
    push(f, msgs, |f| f.local_get(l));
}

/// Return-stack push of a local — the `>R` value; wasm return addresses
/// live on the wasm call stack and are counted by `depth`'s prologue, so
/// this region only ever holds user data.
fn rpush_local(f: &mut Func, msgs: &Msgs, l: u32) {
    f.global_get(G_RP);
    f.i32_const(RSTACK_END - 8);
    f.op(OP_I32_GT_S);
    f.op_if(BT_VOID);
    die_msg(f, msgs.rover);
    f.end();
    f.global_get(G_RP);
    f.local_get(l);
    f.op_i64_store(3, 0);
    f.global_get(G_RP);
    f.i32_const(8);
    f.op(OP_I32_ADD);
    f.global_set(G_RP);
}

/// Return-stack pop into a local.
fn rpop_local(f: &mut Func, msgs: &Msgs, l: u32) {
    f.global_get(G_RP);
    f.i32_const(8);
    f.op(OP_I32_SUB);
    f.global_set(G_RP);
    f.global_get(G_RP);
    f.i32_const(RSTACK_BASE);
    f.op(OP_I32_LT_S);
    f.op_if(BT_VOID);
    die_msg(f, msgs.runder);
    f.end();
    f.global_get(G_RP);
    f.op_i64_load(3, 0);
    f.local_set(l);
}

/// R@ — peek the top return-stack slot without popping. Empty is the same
/// "return stack underflow" as an actual under-pop, matching the engine.
fn rpeek_local(f: &mut Func, msgs: &Msgs, l: u32) {
    f.global_get(G_RP);
    f.i32_const(RSTACK_BASE);
    f.op(OP_I32_LE_S);
    f.op_if(BT_VOID);
    die_msg(f, msgs.runder);
    f.end();
    f.global_get(G_RP);
    f.i32_const(8);
    f.op(OP_I32_SUB);
    f.op_i64_load(3, 0);
    f.local_set(l);
}

/// RAM range check of the i64 in local `l`: `l < 0 || l + size > ram_len`
/// (unsigned compare) -> $die_oob(l). Both operands are non-negative once
/// the first test passes, so the addition cannot wrap. Checked against the
/// ram_len *global* — never the memory size.
fn range_check(f: &mut Func, l: u32, size: i64) {
    f.local_get(l);
    f.i64_const(0);
    f.op(OP_I64_LT_S);
    f.local_get(l);
    f.i64_const(size);
    f.op(OP_I64_ADD);
    f.global_get(G_RAMLEN);
    f.op(OP_I64_GT_U);
    f.op(OP_I32_OR);
    f.op_if(BT_VOID);
    f.local_get(l);
    f.call(FN_DIE_OOB);
    f.end();
}

/// Push of a freshly computed comparison: `(a OP b) ? -1 : 0` — Forth
/// booleans are all-ones, wasm comparisons produce 0/1.
fn push_bool<F: FnOnce(&mut Func)>(f: &mut Func, msgs: &Msgs, compare: F) {
    push(f, msgs, |f| {
        compare(f);
        f.op_if(VT_I64);
        f.i64_const(-1);
        f.op_else();
        f.i64_const(0);
        f.end();
    });
}

/// iov[0] = {IO_BYTE, 1} — the one-byte iovec EMIT/KEY transfer through.
fn iovec_byte(f: &mut Func) {
    f.i32_const(IOV_BASE);
    f.i32_const(IO_BYTE);
    f.op_i32_store(2, 0);
    f.i32_const(IOV_BASE + 4);
    f.i32_const(1);
    f.op_i32_store(2, 0);
}

/// One `Inst` at position `p` of a word body, with the tower's labels
/// already open for it.
fn emit_inst(f: &mut Func, tower: &TowerGen, inst: &Inst, p: usize, msgs: &Msgs) {
    match inst {
        Inst::Push(n) => {
            let n = *n;
            push(f, msgs, |f| f.i64_const(n));
        }
        // Engine order for Dup: pop, push, push — so a full stack can still
        // fail the second push after the first succeeded, exactly like the
        // engine's two dpush calls.
        Inst::Dup => {
            pop_local(f, msgs, L_T0);
            push_local(f, msgs, L_T0);
            push_local(f, msgs, L_T0);
        }
        Inst::Drop => {
            pop_load(f, msgs);
            f.drop();
        }
        // Engine shuffles re-push in its exact order (Swap pushes b then a,
        // Over pushes a b a, Rot pushes b c a) — the locals hold what was
        // popped, the re-push sequence below mirrors the engine one call at
        // a time, checks included.
        Inst::Swap => {
            pop_local(f, msgs, L_T0); // b
            pop_local(f, msgs, L_T1); // a
            push_local(f, msgs, L_T0);
            push_local(f, msgs, L_T1);
        }
        Inst::Over => {
            pop_local(f, msgs, L_T0); // b
            pop_local(f, msgs, L_T1); // a
            push_local(f, msgs, L_T1);
            push_local(f, msgs, L_T0);
            push_local(f, msgs, L_T1);
        }
        Inst::Rot => {
            pop_local(f, msgs, L_T0); // c
            pop_local(f, msgs, L_T1); // b
            pop_local(f, msgs, L_T2); // a
            push_local(f, msgs, L_T1);
            push_local(f, msgs, L_T0);
            push_local(f, msgs, L_T2);
        }
        Inst::ToR => {
            pop_local(f, msgs, L_T0);
            rpush_local(f, msgs, L_T0);
        }
        // FromR: rpop (underflow on the return stack) *then* dpush (its own
        // overflow check) — same order as the engine.
        Inst::FromR => {
            rpop_local(f, msgs, L_T0);
            push_local(f, msgs, L_T0);
        }
        Inst::FetchR => {
            rpeek_local(f, msgs, L_T0);
            push_local(f, msgs, L_T0);
        }
        // Wrapping arithmetic is wasm's native i64 behavior.
        Inst::Add
        | Inst::Sub
        | Inst::Mul
        | Inst::And
        | Inst::Or
        | Inst::Xor
        | Inst::Shl
        | Inst::Shr => {
            let op = match inst {
                Inst::Add => OP_I64_ADD,
                Inst::Sub => OP_I64_SUB,
                Inst::Mul => OP_I64_MUL,
                Inst::And => OP_I64_AND,
                Inst::Or => OP_I64_OR,
                Inst::Xor => OP_I64_XOR,
                Inst::Shl => OP_I64_SHL,
                _ => OP_I64_SHR_U,
            };
            pop_local(f, msgs, L_T0); // b (or shift count)
            pop_local(f, msgs, L_T1); // a
            push(f, msgs, |f| {
                f.local_get(L_T1);
                f.local_get(L_T0);
                f.op(op);
            });
        }
        // wasm's div_s/rem_s trap on a zero divisor and on i64::MIN / -1;
        // the contract wants the exact error text for the former and the
        // wrapping result (i64::MIN / quotient 0) for the latter, so both
        // are guarded explicitly.
        Inst::Div | Inst::Mod => {
            let rem = matches!(inst, Inst::Mod);
            pop_local(f, msgs, L_T0); // b — popped and tested first
            f.local_get(L_T0);
            f.op(OP_I64_EQZ);
            f.op_if(BT_VOID);
            die_msg(f, msgs.div0);
            f.end();
            pop_local(f, msgs, L_T1); // a
            push(f, msgs, |f| {
                f.local_get(L_T1);
                f.i64_const(i64::MIN);
                f.op(OP_I64_EQ);
                f.local_get(L_T0);
                f.i64_const(-1);
                f.op(OP_I64_EQ);
                f.op(OP_I32_AND);
                f.op_if(VT_I64);
                if rem {
                    f.i64_const(0); // i64::MIN % -1 wraps to 0
                } else {
                    f.i64_const(i64::MIN); // i64::MIN / -1 wraps to itself
                }
                f.op_else();
                f.local_get(L_T1);
                f.local_get(L_T0);
                f.op(if rem { OP_I64_REM_S } else { OP_I64_DIV_S });
                f.end();
            });
        }
        Inst::Eq | Inst::Lt | Inst::Gt => {
            let op = match inst {
                Inst::Eq => OP_I64_EQ,
                Inst::Lt => OP_I64_LT_S,
                _ => OP_I64_GT_S,
            };
            pop_local(f, msgs, L_T0); // b
            pop_local(f, msgs, L_T1); // a
            push_bool(f, msgs, |f| {
                f.local_get(L_T1);
                f.local_get(L_T0);
                f.op(op);
            });
        }
        Inst::ZeroEq => {
            pop_local(f, msgs, L_T0);
            push_bool(f, msgs, |f| {
                f.local_get(L_T0);
                f.op(OP_I64_EQZ);
            });
        }
        // User-RAM accesses carry align=0: Forth addresses are
        // unaligned-allowed and the alignment byte is only a hint anyway,
        // but engines may exploit it, so the stack regions (always
        // 8-aligned by construction) use align=3 and RAM uses align=0.
        Inst::Load64 => {
            pop_local(f, msgs, L_T0);
            range_check(f, L_T0, 8);
            push(f, msgs, |f| {
                f.local_get(L_T0);
                f.op(OP_I32_WRAP_I64);
                f.op_i64_load(0, 0);
            });
        }
        Inst::Load8 => {
            pop_local(f, msgs, L_T0);
            range_check(f, L_T0, 1);
            push(f, msgs, |f| {
                f.local_get(L_T0);
                f.op(OP_I32_WRAP_I64);
                f.op_i64_load8_u(0, 0);
            });
        }
        // Engine order: pop addr, pop value, *then* range-check — which
        // underflow fires first is observable through the error message.
        Inst::Store64 => {
            pop_local(f, msgs, L_T0); // addr
            pop_local(f, msgs, L_T1); // value
            range_check(f, L_T0, 8);
            f.local_get(L_T0);
            f.op(OP_I32_WRAP_I64);
            f.local_get(L_T1);
            f.op_i64_store(0, 0);
        }
        Inst::Store8 => {
            pop_local(f, msgs, L_T0); // addr
            pop_local(f, msgs, L_T1); // value
            range_check(f, L_T0, 1);
            f.local_get(L_T0);
            f.op(OP_I32_WRAP_I64);
            f.local_get(L_T1);
            f.op(OP_I32_WRAP_I64);
            f.op_i32_store8(0, 0); // store8 truncates to the low byte
        }
        // The callee's prologue counts its own frame, at the same
        // observable point the engine's Call would check its rpush.
        Inst::Call(w) => f.call(FN_FIRST_WORD + *w as u32),
        // EXIT: restore the frame count wasm never sees, then return.
        Inst::Ret => {
            f.global_get(G_DEPTH);
            f.i32_const(1);
            f.op(OP_I32_SUB);
            f.global_set(G_DEPTH);
            f.ret();
        }
        Inst::Branch(_) => {
            let t = branch_target(inst, p).unwrap();
            f.br(tower.depth(t, p));
        }
        // The engine pops the tested value before deciding, so the
        // underflow check runs even when the branch is not taken.
        Inst::ZeroBranch(_) => {
            let t = branch_target(inst, p).unwrap();
            pop_load(f, msgs);
            f.op(OP_I64_EQZ); // branch when the popped value == 0
            f.br_if(tower.depth(t, p));
        }
        // EMIT writes c & 0xFF; store8's truncation provides the mask.
        Inst::Emit => {
            pop_local(f, msgs, L_T0);
            f.i32_const(IO_BYTE);
            f.local_get(L_T0);
            f.op(OP_I32_WRAP_I64);
            f.op_i32_store8(0, 0);
            iovec_byte(f);
            // A failed stdout write has nowhere to be reported — the
            // engine's StdioHost ignores emit errors too.
            wasi4(f, 1, FN_FD_WRITE);
            f.drop();
        }
        // KEY: one byte from fd 0; errno != 0 or nread == 0 (EOF) -> -1.
        Inst::Key => {
            iovec_byte(f);
            push(f, msgs, |f| {
                f.i32_const(0);
                f.i32_const(IOV_BASE);
                f.i32_const(1);
                f.i32_const(IOV_OUT);
                f.call(FN_FD_READ);
                f.op(OP_I32_EQZ);
                f.op_if(VT_I64);
                f.i32_const(IOV_OUT);
                f.op_i32_load(2, 0);
                f.op_if(VT_I64);
                f.i32_const(IO_BYTE);
                f.op_i64_load8_u(0, 0);
                f.op_else();
                f.i64_const(-1);
                f.end();
                f.op_else();
                f.i64_const(-1);
                f.end();
            });
        }
        // BYE: clean, immediate exit 0 — proc_exit never returns.
        Inst::Bye => {
            f.i32_const(0);
            f.call(FN_PROC_EXIT);
        }
        // OPEN-FILE ( addr len mode -- fd ): engine pops mode, len, addr
        // (in that order, so their underflows interleave exactly the same
        // way), then the helper does the path bounds check and WASI call.
        Inst::OpenFile => {
            pop_local(f, msgs, L_T0); // mode
            pop_local(f, msgs, L_T1); // len
            pop_local(f, msgs, L_T2); // addr
            push(f, msgs, |f| {
                f.local_get(L_T2);
                f.local_get(L_T1);
                f.local_get(L_T0);
                f.call(FN_OPEN_FILE);
            });
        }
        // READ-FILE / WRITE-FILE ( fd addr len -- n ): engine pops len,
        // then addr, then fd.
        Inst::ReadFile | Inst::WriteFile => {
            let func = if matches!(inst, Inst::ReadFile) {
                FN_READ_FILE
            } else {
                FN_WRITE_FILE
            };
            pop_local(f, msgs, L_T0); // len
            pop_local(f, msgs, L_T1); // addr
            pop_local(f, msgs, L_T2); // fd
            push(f, msgs, |f| {
                f.local_get(L_T2);
                f.local_get(L_T1);
                f.local_get(L_T0);
                f.call(func);
            });
        }
        // CLOSE-FILE ( fd -- ): no result, errors unobservable.
        Inst::CloseFile => {
            pop_local(f, msgs, L_T0);
            f.local_get(L_T0);
            f.op(OP_I32_WRAP_I64);
            f.call(FN_FD_CLOSE);
            f.drop();
        }
        // ALLOC ( n -- addr ): the helper is the engine's allocator.
        Inst::Alloc => {
            pop_local(f, msgs, L_T0);
            push(f, msgs, |f| {
                f.local_get(L_T0);
                f.call(FN_ALLOC);
            });
        }
        // FREE is a no-op beyond consuming the address (bump allocator).
        Inst::Free => {
            pop_load(f, msgs);
            f.drop();
        }
        // FFI cannot exist in a wasm sandbox; the contract fixes the exact
        // error, raised before any stack effects like the engine's no_ffi
        // path.
        Inst::DlOpen | Inst::DlSym | Inst::FfiCall(_) => {
            die_msg(f, msgs.ffi);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forth_core::compile::Frontend;

    fn compile(source: &str) -> Vec<u8> {
        let mut fe = Frontend::new(true);
        let mut program = fe
            .compile_source(source, "(test)")
            .expect("test program must compile");
        forth_core::optimize::optimize_program(&mut program);
        compile_program(&program)
    }

    #[test]
    fn module_starts_with_magic_and_version() {
        let module = compile("42 .");
        assert_eq!(&module[0..4], b"\0asm");
        assert_eq!(&module[4..8], &[1, 0, 0, 0]);
    }

    #[test]
    fn module_embeds_the_wasi_surface_and_entry_point() {
        // The export section is where a WASI host looks up _start, and the
        // import section must satisfy all five preview-1 functions or
        // instantiation fails outright — check the names are really in the
        // bytes, not just "some section exists".
        let module = compile("1 .");
        let text = String::from_utf8_lossy(&module);
        for needle in [
            "wasi_snapshot_preview1",
            "fd_write",
            "fd_read",
            "path_open",
            "fd_close",
            "proc_exit",
            "_start",
            "memory",
        ] {
            assert!(text.contains(needle), "module is missing {needle}");
        }
        assert!(text.contains(MSG_UNDER));
        assert!(text.contains(MSG_OOB1));
        assert!(text.contains(MSG_FFI));
    }

    #[test]
    fn tower_plan_succeeds_for_every_control_shape() {
        // Each of these bodies exercises a label-layout corner: if/else's
        // two nested forward exits, while-repeat's loop-plus-outer-exit,
        // do-loop's backward head with a forward exit inside it, begin-
        // until with a *nested* if-then, and — the shapes that break naive
        // towers — a do-loop and a while-repeat *wrapped in an if* (the
        // loop's back-edge is inside a forward block that must close after
        // the loop closes, forcing the loop to close one past its last
        // site instead of at the body end). Planning + compiling them all
        // without panicking is the cheap structural test; the full
        // validation lives in tests/e2e.rs.
        for source in [
            ": X DUP 0= IF DROP 1 ELSE 2 * THEN . ; 5 X",
            ": X 0 BEGIN DUP 5 < WHILE DUP . 1+ REPEAT DROP ; X",
            ": X 5 0 DO I . LOOP ; X",
            ": X 0 BEGIN DUP 3 < IF DUP . THEN 1+ DUP 6 = UNTIL DROP ; X",
            ": X 3 0 DO 5 0 DO I . LOOP CR LOOP ; X",
            ": X 0 BEGIN DUP 10 < WHILE DUP 2 MOD 0= IF DUP . ELSE DUP 3 * . THEN 1+ REPEAT DROP ; X",
            ": X BEGIN 1 UNTIL ;",
            ": X 1 EXIT 2 ; X .",
            ": X 1 IF 3 0 DO I . LOOP THEN ; X",
            ": X 1 IF 0 BEGIN DUP 5 < WHILE DUP . 1+ REPEAT DROP THEN ; X",
            ": X 1 IF 0 BEGIN DUP 3 < IF DUP . THEN 1+ DUP 6 = UNTIL DROP THEN ; X",
            ": X 0 DO 1 IF I . ELSE I 2 * . THEN LOOP ; X CR",
        ] {
            let module = compile(source);
            assert!(&module[0..4] == b"\0asm", "bad module for {source:?}");
        }
    }

    #[test]
    fn tower_depths_stay_within_the_open_label_count() {
        // Decodes every function body's opcodes (this backend's complete
        // opcode set), tracking block/loop/if nesting the way a validator
        // does, and fails if any br/br_if targets a depth outside the
        // currently open labels — the silent-miscompile failure mode the
        // depth bookkeeping exists to prevent.
        let mut sources = vec![
            ": X DUP 0= IF DROP 1 ELSE 2 * THEN . ; 5 X".to_string(),
            ": X 0 BEGIN DUP 5 < WHILE DUP . 1+ REPEAT DROP ; X".to_string(),
            ": X 5 0 DO I . LOOP ; X".to_string(),
            ": X 0 BEGIN DUP 3 < IF DUP . THEN 1+ DUP 6 = UNTIL DROP ; X".to_string(),
            // The loop-inside-if shapes from
            // tower_plan_succeeds_for_every_control_shape, in the depth
            // checker too: their towers interleave block and loop closes
            // at shared positions, exactly what a depth mis-count would
            // expose first.
            ": X 1 IF 3 0 DO I . LOOP THEN ; X".to_string(),
        ];
        // A body with several same-position block opens (nested if/else
        // inside a while inside a do-loop) stresses the descending-order
        // rule hardest; add a deeper one.
        sources.push(
            ": X 3 0 DO 0 BEGIN DUP 2 < WHILE DUP 1 = IF DUP . ELSE DUP 2 * . THEN 1+ REPEAT DROP LOOP ; X"
                .to_string(),
        );
        for source in sources {
            let module = compile(&source);
            check_branch_depths(&module);
        }
    }

    /// Walks the code section, decoding every opcode this backend emits and
    /// asserting each br/br_if depth is within the labels open at that
    /// point, and that each body's labels balance to zero before the final
    /// function `end`. A real (type-checking) validator is out of scope for
    /// a test helper; V8 (via node, in tests/e2e.rs) provides that when
    /// available.
    fn check_branch_depths(module: &[u8]) {
        let mut i = 8usize; // past magic + version
        let mut section_id = 0u8;
        let mut code_bodies: Vec<Vec<u8>> = Vec::new();
        while i < module.len() {
            let id = module[i];
            i += 1;
            let len = read_uleb(module, &mut i) as usize;
            let end = i + len;
            assert!(id > section_id || id == 0, "sections must ascend");
            section_id = section_id.max(id);
            if id == SECTION_CODE {
                let count = read_uleb(module, &mut i);
                for _ in 0..count {
                    let size = read_uleb(module, &mut i) as usize;
                    code_bodies.push(module[i..i + size].to_vec());
                    i += size;
                }
            }
            i = end;
        }
        assert!(!code_bodies.is_empty(), "no code section found");

        for body in code_bodies {
            let mut i = 0usize;
            let groups = read_uleb(&body, &mut i);
            for _ in 0..groups {
                read_uleb(&body, &mut i); // local count
                i += 1; // valtype
            }
            let mut depth: i64 = 0;
            while i < body.len() {
                let op = body[i];
                i += 1;
                match op {
                    OP_BLOCK | OP_LOOP | OP_IF => {
                        depth += 1;
                        i += 1; // blocktype
                    }
                    OP_END => depth -= 1,
                    OP_BR | OP_BR_IF => {
                        let d = read_uleb(&body, &mut i);
                        assert!(
                            d < depth as u64,
                            "br depth {d} exceeds open labels ({depth})"
                        );
                    }
                    OP_CALL | OP_LOCAL_GET | OP_LOCAL_SET | OP_LOCAL_TEE | OP_GLOBAL_GET
                    | OP_GLOBAL_SET => {
                        read_uleb(&body, &mut i);
                    }
                    OP_I32_CONST => {
                        read_sleb(&body, &mut i);
                    }
                    OP_I64_CONST => {
                        read_sleb(&body, &mut i);
                    }
                    OP_I32_LOAD | OP_I64_LOAD | OP_I64_LOAD8_U | OP_I32_STORE | OP_I64_STORE
                    | OP_I32_STORE8 => {
                        read_uleb(&body, &mut i);
                        read_uleb(&body, &mut i);
                    }
                    _ => {} // the pure stack ops this backend emits
                }
            }
            // The final `end` closes the *function's* implicit block, which
            // this counter never counted as open — a balanced body lands at
            // -1, not 0, once that byte is included.
            assert_eq!(depth, -1, "labels did not balance before function end");
        }
    }

    fn read_uleb(code: &[u8], i: &mut usize) -> u64 {
        let mut result = 0u64;
        let mut shift = 0;
        loop {
            let byte = code[*i];
            *i += 1;
            result |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        result
    }

    fn read_sleb(code: &[u8], i: &mut usize) -> i64 {
        let mut result = 0i64;
        let mut shift = 0;
        loop {
            let byte = code[*i];
            *i += 1;
            result |= ((byte & 0x7f) as i64) << shift;
            shift += 7;
            if byte & 0x80 == 0 {
                if shift < 64 && byte & 0x40 != 0 {
                    result |= -1i64 << shift;
                }
                break;
            }
        }
        result
    }
}
