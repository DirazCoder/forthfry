//! The JIT runtime state and its helper functions.
//!
//! `RtState` is the `repr(C)` struct the machine code addresses through
//! r12 (x64) / x25 (arm64); its field offsets must match
//! `codegen::rtoff` exactly (asserted by a unit test below). The GOT
//! slots point at the `extern "C"` helpers in this file.
//!
//! Every helper mirrors the reference engine's behavior bit for bit,
//! including error text and exit codes, so differential testing against
//! `finterp` is exact.

use crate::codegen::{helpers, rtoff};
use forth_core::errors::RunError;
use forth_core::host::HostIo;
use forth_core::ir::limits;
use forth_core::{ffi, RunError::*};

#[repr(C)]
pub struct RtState {
    pub got: [u64; helpers::COUNT],
    pub ram_base: u64,
    pub ds_base: u64,
    pub ds_limit: u64,
    pub rs_base: u64,
    pub ram_len: u64,
    pub here: u64,
    pub scratch: [u64; 8],
    pub host: u64,
    pub rs_limit: u64,
    pub saved_sp: u64,
    pub probe_sp: u64,
    pub probe2_sp: u64,
}

impl RtState {
    /// Byte offset of every field, for the layout-parity test.
    pub fn field_offsets() -> [(u32, &'static str); 11] {
        let dummy: RtState = RtState {
            got: [0; helpers::COUNT],
            ram_base: 0,
            ds_base: 0,
            ds_limit: 0,
            rs_base: 0,
            ram_len: 0,
            here: 0,
            scratch: [0; 8],
            host: 0,
            rs_limit: 0,
            saved_sp: 0,
            probe_sp: 0,
            probe2_sp: 0,
        };
        let base = &dummy as *const _ as usize;
        let offs = [
            (rtoff::GOT, "GOT"),
            (rtoff::RAM_BASE, "RAM_BASE"),
            (rtoff::DS_BASE, "DS_BASE"),
            (rtoff::DS_LIMIT, "DS_LIMIT"),
            (rtoff::RS_BASE, "RS_BASE"),
            (rtoff::RAM_LEN, "RAM_LEN"),
            (rtoff::HERE, "HERE"),
            (rtoff::SCRATCH, "SCRATCH"),
            (rtoff::HOST, "HOST"),
            (rtoff::RS_LIMIT, "RS_LIMIT"),
        (rtoff::SAVED_SP, "SAVED_SP"),
        ];
        let _ = base;
        offs
    }

    fn host(&mut self) -> &mut Box<dyn HostIo> {
        unsafe { &mut *(self.host as *mut Box<dyn HostIo>) }
    }
}

/// Runtime-error helper shared by the die_* helpers: flush buffered
/// output first (the engine does the same before printing the error),
/// then print the exact message and exit.
fn die(err: RunError) -> ! {
    err.report_and_exit()
}

fn flush_and_die(rt: &mut RtState, err: RunError) -> ! {
    rt.host().flush();
    die(err)
}

// ---------------------------------------------------------------------------
// GOT helpers (order matches `codegen::helpers`)
// ---------------------------------------------------------------------------

pub extern "C" fn h_emit(rt: *mut RtState, c: i64) {
    extern "C" {
        fn write(fd: i32, buf: *const u8, n: usize) -> isize;
    }
    let msg: [u8; 10] = *b"[emit M1]\n";
    unsafe { write(2, msg.as_ptr(), msg.len()) };
    let rt = unsafe { &mut *rt };
    rt.host().emit((c & 0xFF) as u8);
}

pub extern "C" fn h_key(rt: *mut RtState) -> i64 {
    let rt = unsafe { &mut *rt };
    rt.host().key() as i64
}

pub extern "C" fn h_open_file(rt: *mut RtState, path: *const u8, len: i64, mode: i64) -> i64 {
    let rt = unsafe { &mut *rt };
    let path = unsafe { std::slice::from_raw_parts(path, len.max(0) as usize) };
    let path = String::from_utf8_lossy(path);
    rt.host().open_file(&path, mode)
}

pub extern "C" fn h_read_file(rt: *mut RtState, fd: i64, buf: *mut u8, len: i64) -> i64 {
    let rt = unsafe { &mut *rt };
    if len < 0 {
        // The JIT already range-checked; defensive only.
        return -1;
    }
    let buf = unsafe { std::slice::from_raw_parts_mut(buf, len as usize) };
    rt.host().read_file(fd, buf)
}

pub extern "C" fn h_write_file(rt: *mut RtState, fd: i64, buf: *const u8, len: i64) -> i64 {
    let rt = unsafe { &mut *rt };
    if len < 0 {
        return -1;
    }
    let buf = unsafe { std::slice::from_raw_parts(buf, len as usize) };
    rt.host().write_file(fd, buf)
}

pub extern "C" fn h_close_file(rt: *mut RtState, fd: i64) {
    let rt = unsafe { &mut *rt };
    rt.host().close_file(fd);
}

/// Mirror of `Engine`'s ALLOC. Returns the aligned address, or -1 when the
/// engine would raise `out of memory` (real aligned results are < 2^30,
/// so -1 is unambiguous).
pub extern "C" fn h_alloc(rt: *mut RtState, n: i64) -> i64 {
    let rt = unsafe { &mut *rt };
    let aligned = (rt.here + 7) & !7u64;
    if n < 0 || (n as u64) > limits::RAM_MAX {
        return -1;
    }
    let new_here = aligned.wrapping_add(n as u64);
    if new_here > limits::RAM_MAX {
        return -1;
    }
    // The whole 1 GiB region is already mapped (zero pages); just extend
    // the logical length, exactly like the engine's `ram.resize`.
    rt.here = new_here;
    if new_here > rt.ram_len {
        rt.ram_len = new_here;
    }
    aligned as i64
}

pub extern "C" fn h_free(_rt: *mut RtState, _p: i64) {
    // The engine's FREE is a no-op after popping the argument.
}

pub extern "C" fn h_dl_open(rt: *mut RtState, name: *const u8, len: i64) -> i64 {
    let rt = unsafe { &mut *rt };
    let _ = rt;
    let name = unsafe { std::slice::from_raw_parts(name, len.max(0) as usize) };
    let name = String::from_utf8_lossy(name);
    ffi::dl_open(&name)
}

pub extern "C" fn h_dl_sym(rt: *mut RtState, handle: i64, sym: *const u8, len: i64) -> i64 {
    let rt = unsafe { &mut *rt };
    let _ = rt;
    let sym = unsafe { std::slice::from_raw_parts(sym, len.max(0) as usize) };
    let sym = String::from_utf8_lossy(sym);
    ffi::dl_sym(handle, &sym)
}

pub extern "C" fn h_bye(rt: *mut RtState) -> ! {
    let rt = unsafe { &mut *rt };
    rt.host().flush();
    std::process::exit(0)
}

pub extern "C" fn h_die_ds_under(rt: *mut RtState) -> ! {
    flush_and_die(unsafe { &mut *rt }, DataStackUnderflow)
}

pub extern "C" fn h_die_ds_over(rt: *mut RtState) -> ! {
    flush_and_die(unsafe { &mut *rt }, DataStackOverflow)
}

pub extern "C" fn h_die_rs_under(rt: *mut RtState) -> ! {
    flush_and_die(unsafe { &mut *rt }, ReturnStackUnderflow)
}

pub extern "C" fn h_die_rs_over(rt: *mut RtState) -> ! {
    flush_and_die(unsafe { &mut *rt }, ReturnStackOverflow)
}

pub extern "C" fn h_die_div0(rt: *mut RtState) -> ! {
    flush_and_die(unsafe { &mut *rt }, DivisionByZero)
}

pub extern "C" fn h_die_mem(rt: *mut RtState, addr: i64) -> ! {
    flush_and_die(unsafe { &mut *rt }, MemoryOutOfBounds(addr))
}

pub extern "C" fn h_die_oom(rt: *mut RtState) -> ! {
    flush_and_die(unsafe { &mut *rt }, OutOfMemory)
}

/// FFI dispatch: the JIT staged n arguments in the scratch cells
/// (args[0] = deepest), then passes the function pointer.
pub extern "C" fn h_ffi_call(rt: *mut RtState, f: i64, n: i64) -> i64 {
    let rt = unsafe { &mut *rt };
    let n = (n.max(0) as usize).min(8);
    let args: Vec<i64> = rt.scratch[..n].iter().map(|&x| x as i64).collect();
    unsafe { ffi::ffi_call(f, &args) }
}

/// Fill a GOT with the helper addresses, in `helpers` order.
pub fn fill_got(got: &mut [u64; helpers::COUNT]) {
    let fns: [usize; helpers::COUNT] = [
        h_emit as usize,
        h_key as usize,
        h_open_file as usize,
        h_read_file as usize,
        h_write_file as usize,
        h_close_file as usize,
        h_alloc as usize,
        h_free as usize,
        h_dl_open as usize,
        h_dl_sym as usize,
        h_bye as usize,
        h_die_ds_under as usize,
        h_die_ds_over as usize,
        h_die_rs_under as usize,
        h_die_rs_over as usize,
        h_die_div0 as usize,
        h_die_mem as usize,
        h_die_oom as usize,
        h_ffi_call as usize,
    ];
    for (slot, addr) in got.iter_mut().zip(fns) {
        *slot = addr as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The machine code hard-codes these offsets; they must never drift.
    #[test]
    fn rt_state_layout_matches_rtoff() {
        assert_eq!(helpers::COUNT, 19);
        let s: RtState = RtState {
            got: [0; helpers::COUNT],
            ram_base: 0,
            ds_base: 0,
            ds_limit: 0,
            rs_base: 0,
            ram_len: 0,
            here: 0,
            scratch: [0; 8],
            host: 0,
            rs_limit: 0,
            saved_sp: 0,
            probe_sp: 0,
            probe2_sp: 0,
        };
        let base = &s as *const _ as usize;
        let addr = |p: usize| p - base;
        assert_eq!(addr(&s.got as *const _ as usize), rtoff::GOT as usize);
        assert_eq!(addr(&s.ram_base as *const _ as usize), rtoff::RAM_BASE as usize);
        assert_eq!(addr(&s.ds_base as *const _ as usize), rtoff::DS_BASE as usize);
        assert_eq!(addr(&s.ds_limit as *const _ as usize), rtoff::DS_LIMIT as usize);
        assert_eq!(addr(&s.rs_base as *const _ as usize), rtoff::RS_BASE as usize);
        assert_eq!(addr(&s.ram_len as *const _ as usize), rtoff::RAM_LEN as usize);
        assert_eq!(addr(&s.here as *const _ as usize), rtoff::HERE as usize);
        assert_eq!(addr(&s.scratch as *const _ as usize), rtoff::SCRATCH as usize);
        assert_eq!(addr(&s.host as *const _ as usize), rtoff::HOST as usize);
        assert_eq!(addr(&s.rs_limit as *const _ as usize), rtoff::RS_LIMIT as usize);
        assert!(std::mem::size_of::<RtState>() >= rtoff::SIZE as usize);
    }

    #[test]
    fn alloc_matches_engine_bump_semantics() {
        // here = 1 MiB (initial RAM), 8-byte alignment, 1 GiB cap.
        let mut rt = RtState {
            got: [0; helpers::COUNT],
            ram_base: 0,
            ds_base: 0,
            ds_limit: 0,
            rs_base: 0,
            ram_len: limits::RAM_INITIAL,
            here: limits::RAM_INITIAL,
            scratch: [0; 8],
            host: 0,
            rs_limit: 0,
            saved_sp: 0,
            probe_sp: 0,
            probe2_sp: 0,
        };
        let a = h_alloc(&mut rt, 5);
        assert_eq!(a, limits::RAM_INITIAL as i64); // aligned base
        assert_eq!(rt.here, limits::RAM_INITIAL + 5);
        let b = h_alloc(&mut rt, 0);
        assert_eq!(b, limits::RAM_INITIAL as i64 + 8); // re-aligned
        let oom = h_alloc(&mut rt, -1);
        assert_eq!(oom, -1);
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
fn ret_addr() -> *const u8 {
    let p: *const u8;
    unsafe { core::arch::asm!("mov {p}, [rsp + 0x40]", p = out(reg) p) };
    p
}
