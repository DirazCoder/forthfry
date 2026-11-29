//! Debug runner: build the runtime state exactly like fjit::run, print
//! it, then execute. Add visibility into the crash.

#[cfg(all(unix, target_arch = "x86_64"))]
use fjit::codegen::{self, helpers, rtoff};
#[cfg(all(unix, target_arch = "x86_64"))]
use forth_core::host::HostIo;

/// Unbuffered host: every byte goes straight to fd 1 so nothing is lost
/// when the JIT crashes.
#[cfg(all(unix, target_arch = "x86_64"))]
struct RawHost;
#[cfg(all(unix, target_arch = "x86_64"))]
impl HostIo for RawHost {
    fn emit(&mut self, byte: u8) {
        use std::io::Write;
        let mut o = std::io::stdout();
        let _ = o.write_all(&[byte]);
        let _ = o.flush();
    }
    fn key(&mut self) -> i32 { -1 }
    fn open_file(&mut self, _p: &str, _m: i64) -> i64 { -1 }
    fn read_file(&mut self, _fd: i64, _b: &mut [u8]) -> i64 { -1 }
    fn write_file(&mut self, _fd: i64, _b: &[u8]) -> i64 { -1 }
    fn close_file(&mut self, _fd: i64) {}
    fn as_any(&mut self) -> &mut dyn std::any::Any { self }
}
#[cfg(all(unix, target_arch = "x86_64"))]
use forth_core::ir::limits;
#[cfg(all(unix, target_arch = "x86_64"))]
use forth_core::Frontend;
#[cfg(all(unix, target_arch = "x86_64"))]
use std::io::Write;

#[cfg(all(unix, target_arch = "x86_64"))]
fn main() {
    let src = std::env::args().nth(1).unwrap_or_else(|| "65 EMIT".into());
    let mut fe = Frontend::new(true);
    let program = fe.compile_source(&src, "prog.f").expect("compile");


    let target = codegen::Target::host();
    let mut module = codegen::compile_program(&program, target);
    codegen::patch(&mut module, 0);
    let code_len = module.code.len();
    let code = fjit::dbg_map_rw(code_len).expect("map code");
    unsafe { std::ptr::copy_nonoverlapping(module.code.as_ptr(), code, code_len) };
    fjit::dbg_protect_rx(code, code_len).expect("protect");

    let ds = fjit::dbg_map_rw(limits::DATA_STACK_BYTES as usize).expect("ds");
    // 65536 Forth entries + 1 container frame + helper-frame slack below
    // the Forth-visible base (see fjit::run).
    let rs_bytes = limits::RETURN_STACK_BYTES + 8;
    let rs = fjit::dbg_map_rw(256 * 1024 + rs_bytes).expect("rs");
    let rs_base = rs as usize + 256 * 1024;
    let rs_top = rs_base + rs_bytes;
    let ram = fjit::dbg_map_rw(limits::RAM_MAX as usize).expect("ram");
    unsafe { std::ptr::copy_nonoverlapping(program.data.as_ptr(), ram, program.data.len()) };
    let ram_len = limits::RAM_INITIAL.max(program.data.len() as u64);

    let host: Box<dyn HostIo> = Box::new(RawHost);
    let host_ptr: *mut Box<dyn HostIo> = Box::into_raw(Box::new(host));
    let mut rt = fjit::runtime::RtState {
        got: [0; helpers::COUNT],
        ram_base: ram as u64,
        ds_base: ds as u64,
        ds_limit: (ds as usize + limits::DATA_STACK_BYTES) as u64,
        rs_base: rs_base as u64,
        rs_limit: rs_top as u64,
        ram_len,
        here: ram_len,
        scratch: [0; 8],
        host: host_ptr as u64,
        saved_sp: 0,
        probe_sp: 0,
        probe2_sp: 0,
    };
    fjit::runtime::fill_got(&mut rt.got);

    // ---- debug print ----
    let rtp = &rt as *const _ as usize;
    println!("rt        = {rtp:#x}");
    println!("code      = {:p} ({code_len} bytes)", code);
    println!("ram       = {ram:p} len {ram_len}");
    println!("ds        = {ds:p}..{:#x}", ds as usize + limits::DATA_STACK_BYTES);
    println!("rs        = {rs:p}..{:#x}", rs_top);
    println!("host_ptr  = {:#x}", host_ptr as usize);
    unsafe {
        let fat = host_ptr as *const u64;
        println!("  [host_ptr+0] (data)    = {:#018x}", *fat);
        println!("  [host_ptr+8] (vtable)  = {:#018x}", *fat.add(1));
    }

    println!("got[0] (h_emit) = {:#018x}", rt.got[0]);
    println!("rtoff: GOT={} RAM_BASE={} DS_BASE={} DS_LIMIT={} RS_BASE={} RAM_LEN={} HERE={} SCRATCH={} HOST={} RS_LIMIT={} SAVED_SP={}",
        rtoff::GOT, rtoff::RAM_BASE, rtoff::DS_BASE, rtoff::DS_LIMIT, rtoff::RS_BASE,
        rtoff::RAM_LEN, rtoff::HERE, rtoff::SCRATCH, rtoff::HOST, rtoff::RS_LIMIT, rtoff::SAVED_SP);
    println!("sizeof RtState = {}", std::mem::size_of::<fjit::runtime::RtState>());
    let _ = std::io::stdout().flush();

    // call h_emit directly from Rust to sanity check it
    println!("--- direct h_emit call ---");
    unsafe {
        let f: extern "C" fn(*mut fjit::runtime::RtState, i64) =
            std::mem::transmute(rt.got[0]);
        f(&mut rt, 88); // 'X'
    }
    println!("[direct call returned ok]");
    let _ = std::io::stdout().flush();

    println!("module.code buffer = {:p}", module.code.as_ptr());
    println!("code mmap          = {:p} (entry)", code);
    println!("--- entering JIT ---");
    let _ = std::io::stdout().flush();
    unsafe { fjit::dbg_trampoline(code, &mut rt, ram, ram_len, ds, rs_top) };
    println!("[JIT returned] probe_rsp={:#x} probe2={:#x} saved={:#x}", rt.probe_sp, rt.probe2_sp, rt.saved_sp);
    drop(unsafe { Box::from_raw(host_ptr) });
    let _ = std::io::stdout().flush();
}

#[cfg(not(all(unix, target_arch = "x86_64")))]
fn main() {}
