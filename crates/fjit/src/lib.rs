//! `fjit` — compile the shared IR straight to native machine code and run
//! it in-process.
//!
//! The JIT is the behavioral twin of the reference `Engine`: the same
//! stack limits, the same wrapping arithmetic, the same runtime-error
//! strings and exit codes — but executed as native code. The generated
//! code:
//!
//! - keeps the data stack in a fixed register (`r15` on x64, `x28` on
//!   arm64) pointing into a 512 KiB region,
//! - uses the hardware stack as the Forth return stack,
//! - addresses RAM directly through a `mmap`ed 1 GiB region (zero pages,
//!   committed lazily — so `ALLOC` is just a bump of the logical length),
//! - checks every stack/memory access inline and calls die-helpers that
//!   print the exact engine error and exit,
//! - calls the OS helpers in `runtime` through a GOT kept in the runtime
//!   state.
//!
//! Supported hosts: x86-64 and aarch64 on unix (Linux, macOS).

pub mod codegen;
pub mod runtime;

#[cfg(unix)]
use forth_core::host::{HostIo, StdioHost};
#[cfg(unix)]
use forth_core::ir::limits;
#[cfg(unix)]
use forth_core::Program;

/// JIT-compile `program` for the host target and run it to completion.
///
/// Returns the process exit code implied by the outcome: 0 for a clean
/// finish (or `BYE`), `n` for `Exit(n)`. Runtime errors print
/// `runtime error: <text>` to stderr and exit(1) from inside the helper
/// — this function only returns on a clean finish.
#[cfg(unix)]
pub fn run(program: &Program) -> i32 {
    let target = codegen::Target::host();
    let mut module = codegen::compile_program(program, target);
    // All fixups are label-relative; the base cancels out.
    codegen::patch(&mut module, 0);

    // --- code: RW while copying, then RX ---------------------------------
    let code_len = module.code.len();
    let code = map_rw(code_len).expect("mmap code");
    unsafe {
        std::ptr::copy_nonoverlapping(module.code.as_ptr(), code, code_len);
    }
    protect_rx(code, code_len).expect("mprotect code RX");

    // --- regions -----------------------------------------------------------
    let ds = map_rw(limits::DATA_STACK_BYTES as usize).expect("mmap data stack");
    // Return-stack region: 65536 Forth-visible entries plus one container
    // entry holding the trampoline's return address (the engine counts the
    // sentinel among its 65536 entries; the container frame plays that
    // role). arm64 frames are 16 bytes, x64 frames are the 8-byte hardware
    // return addresses. Sizing the mapping this way makes the overflow
    // point engine-exact: 65535 Forth entries fit, the 65536th push dies.
    let rs_frame = match target.arch {
        codegen::Arch::Aarch64 => 16usize,
        codegen::Arch::X86_64 => 8usize,
    };
    let rs_entries = limits::RETURN_STACK_ENTRIES;
    let rs_map_bytes = rs_entries * rs_frame + rs_frame; // +1 container frame
    // Helper calls (including the die tails) run on this region: the JIT
    // parks rsp/sp and the callee's frames go below it, so a call at the
    // deepest Forth depth writes past the region bottom. The slack below
    // rt.rs_base absorbs that; it is invisible to the Forth checks.
    let rs_slack = 256 * 1024;
    let rs = map_rw(rs_slack + rs_map_bytes).expect("mmap return stack");
    let rs_base = (rs as usize + rs_slack) as u64;
    // One past the region — also the initial sp: `call`/`blr` into the code
    // base puts the container's return address in the top slot.
    let rs_top = rs_base + rs_map_bytes as u64;
    // 1 GiB of zeroed, lazily-committed RAM; the data section sits at 0.
    let ram = map_rw(limits::RAM_MAX as usize).expect("mmap ram");
    unsafe {
        std::ptr::copy_nonoverlapping(program.data.as_ptr(), ram, program.data.len());
    }
    let ram_len = limits::RAM_INITIAL.max(program.data.len() as u64);

    // --- runtime state ------------------------------------------------------
    // Coerce the inner box FIRST: `Box::new(Box::new(...))` with the coercion
    // applied to the result would allocate the outer box for an 8-byte thin
    // pointer and then reinterpret it as a 16-byte fat pointer (UB).
    let host: Box<dyn HostIo> = Box::new(StdioHost::new());
    let host_ptr: *mut Box<dyn HostIo> = Box::into_raw(Box::new(host));
    let mut rt = runtime::RtState {
        got: [0; codegen::helpers::COUNT],
        ram_base: ram as u64,
        ds_base: ds as u64,
        ds_limit: (ds as usize + limits::DATA_STACK_BYTES) as u64,
        rs_base,
        rs_limit: rs_top,
        ram_len,
        here: ram_len,
        scratch: [0; 8],
        host: host_ptr as u64,
        saved_sp: 0,
        probe_sp: 0,
        probe2_sp: 0,
    };
    runtime::fill_got(&mut rt.got);

    unsafe { trampoline(code, &mut rt, ram, ram_len, ds, rs_top as usize) };

    // Clean finish: reclaim the host (flushes buffered output).
    drop(unsafe { Box::from_raw(host_ptr) });
    0
}

// ---------------------------------------------------------------------------
// memory
// ---------------------------------------------------------------------------

#[cfg(unix)]
mod mem {
    extern "C" {
        fn mmap(
            addr: *mut u8,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            off: i64,
        ) -> *mut u8;
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    }
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const PROT_EXEC: i32 = 4;
    const MAP_PRIVATE: i32 = 0x02;
    #[cfg(target_os = "linux")]
    const MAP_ANON: i32 = 0x20;
    #[cfg(target_os = "macos")]
    const MAP_ANON: i32 = 0x1000;
    const MAP_FAILED: isize = -1;

    pub fn map_rw(len: usize) -> Result<*mut u8, &'static str> {
        if len == 0 {
            // Nothing to map; a dangling-but-aligned non-null pointer. No
            // region is ever zero-sized in practice, but stay safe.
            return Ok(1usize as *mut u8);
        }
        let p = unsafe {
            mmap(std::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)
        };
        if p as isize == MAP_FAILED {
            return Err("mmap failed");
        }
        Ok(p)
    }

    pub fn protect_rx(ptr: *mut u8, len: usize) -> Result<(), &'static str> {
        if len == 0 {
            return Ok(());
        }
        if unsafe { mprotect(ptr, len, PROT_READ | PROT_EXEC) } != 0 {
            return Err("mprotect failed");
        }
        Ok(())
    }
}

#[cfg(unix)]
use mem::{map_rw, protect_rx};

// Debug hooks for the examples (same behavior, but pub so the examples can
// drive the runtime manually).
#[cfg(all(target_arch = "x86_64", unix))]
pub use trampoline as dbg_trampoline;
#[cfg(all(target_arch = "x86_64", unix))]
pub use mem::{map_rw as dbg_map_rw, protect_rx as dbg_protect_rx};

// ---------------------------------------------------------------------------
// trampolines (enter the JIT with the runtime registers loaded)
// ---------------------------------------------------------------------------

/// Enter the JIT code at `code` (its entry stub is at offset 0). The
/// stub's trailing `Ret`/frame-pop returns control right after the
/// `call`/`blr` below. The caller's stack pointer is parked in the
/// runtime state (`saved_sp`); the runtime-state register (r12) survives
/// the whole run because the JIT owns it.
///
/// Safety: `code` must point at a complete, patched module produced by
/// `codegen::compile_program`.
#[cfg(all(target_arch = "x86_64", unix))]
pub unsafe fn trampoline(
    code: *mut u8,
    rt: *mut runtime::RtState,
    ram: *mut u8,
    ram_len: u64,
    ds: *mut u8,
    rs_limit: usize,
) {
    let code: usize = code as usize;
    let rt: usize = rt as usize;
    let ram: usize = ram as usize;
    let ds: usize = ds as usize;
    // Operand-collision-proof: with several `in(reg)` operands the compiler
    // may bind an operand to a register that an earlier instruction in this
    // block overwrites (it bit us twice: rsp received `rt`, r13 received
    // `rt`). The robust shape: ONE pointer operand, everything else loaded
    // from memory after the single (self-safe) `mov r12, {p}` — if `p` is
    // bound to r12 the mov degenerates to a no-op, otherwise it is a plain
    // read-then-write. `call rax` pushes the sentinel return address at
    // rs_limit-8; the entry word's final Ret pops it back here.
    #[repr(C)]
    struct Params {
        code: u64,
        ram: u64,
        ram_len: u64,
        ds: u64,
        rs_limit: u64,
        rt: u64,
    }
    let p = Params {
        code: code as u64,
        ram: ram as u64,
        ram_len,
        ds: ds as u64,
        rs_limit: rs_limit as u64,
        rt: rt as u64,
    };
    std::arch::asm!(
        "mov r12, {p}",
        "mov rax, [r12 + 0]",      // code
        "mov r13, [r12 + 8]",      // ram base
        "mov r14, [r12 + 16]",     // ram_len
        "mov r15, [r12 + 24]",     // ds
        "mov r10, [r12 + 32]",     // rs_limit (r10: ordinary scratch)
        "mov r12, [r12 + 40]",     // rt
        "mov [r12 + {ssp}], rsp",  // park caller rsp
        "mov rsp, r10",
        "call rax",
        "mov rsp, [r12 + {ssp}]",
        p = in(reg) &p,
        ssp = const codegen::rtoff::SAVED_SP,
        out("rax") _, out("rcx") _, out("rdx") _,
        out("rsi") _, out("rdi") _,
        out("r8") _, out("r9") _, out("r10") _, out("r11") _,
        out("r12") _, out("r13") _, out("r14") _, out("r15") _,
    );
}

#[cfg(all(target_arch = "aarch64", unix))]
pub unsafe fn trampoline(
    code: *mut u8,
    rt: *mut runtime::RtState,
    ram: *mut u8,
    ram_len: u64,
    ds: *mut u8,
    rs_limit: usize,
) {
    let code: usize = code as usize;
    let rt: usize = rt as usize;
    let ram: usize = ram as usize;
    let ds: usize = ds as usize;
    std::arch::asm!(
        "mov x25, {rt}",
        "mov x16, sp",
        "str x16, [x25, {ssp}]",
        "mov x27, {ram}",
        "mov x26, {len}",
        "mov x28, {ds}",
        "mov sp, {rs}",
        "mov x10, {code}",
        "blr x10",
        "ldr x16, [x25, {ssp}]",
        "mov sp, x16",
        rt = in(reg) rt,
        ram = in(reg) ram,
        len = in(reg) ram_len,
        ds = in(reg) ds,
        rs = in(reg) rs_limit,
        code = in(reg) code,
        ssp = const codegen::rtoff::SAVED_SP,
        out("x0") _, out("x1") _, out("x2") _, out("x3") _,
        out("x4") _, out("x5") _, out("x6") _, out("x7") _,
        out("x8") _, out("x9") _, out("x10") _, out("x11") _,
        out("x12") _, out("x13") _, out("x14") _, out("x15") _,
        out("x16") _, out("x17") _, out("x18") _,
        out("x25") _, out("x26") _, out("x27") _, out("x28") _, out("x30") _,
    );
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!("fjit code generation supports x86-64 and aarch64 targets");
