//! C FFI: `dlopen`/`dlsym` and static-arity calls through the host C ABI.
//!
//! All backends that run in a hosted process (finterp, frun, fjit) use
//! this. `fnative` emits its own import-table calls with the same
//! conventions, `fwasm` raises the ffi runtime error instead.

/// Encode of a null return from dlopen/dlsym.
pub const FFI_NULL: i64 = 0;

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const u8, flag: i32) -> *mut u8;
    fn dlsym(handle: *mut u8, symbol: *const u8) -> *mut u8;
}

#[cfg(unix)]
pub fn dl_open(name: &str) -> i64 {
    if name.is_empty() {
        // dlopen(NULL) = main program handle
        let h = unsafe { dlopen(std::ptr::null(), 2 /* RTLD_NOW */) };
        return h as i64;
    }
    let mut c = name.as_bytes().to_vec();
    c.push(0);
    let h = unsafe { dlopen(c.as_ptr(), 2) };
    h as i64
}

#[cfg(unix)]
pub fn dl_sym(handle: i64, sym: &str) -> i64 {
    if handle == 0 {
        return 0;
    }
    let mut c = sym.as_bytes().to_vec();
    c.push(0);
    let p = unsafe { dlsym(handle as *mut u8, c.as_ptr()) };
    p as i64
}

#[cfg(windows)]
pub fn dl_open(name: &str) -> i64 {
    unsafe extern "C" {
        fn LoadLibraryA(name: *const u8) -> *mut u8;
    }
    let mut c = name.as_bytes().to_vec();
    c.push(0);
    unsafe { LoadLibraryA(c.as_ptr()) as i64 }
}

#[cfg(windows)]
pub fn dl_sym(handle: i64, sym: &str) -> i64 {
    unsafe extern "C" {
        fn GetProcAddress(module: *mut u8, name: *const u8) -> *mut u8;
    }
    if handle == 0 {
        return 0;
    }
    let mut c = sym.as_bytes().to_vec();
    c.push(0);
    unsafe { GetProcAddress(handle as *mut u8, c.as_ptr()) as i64 }
}

/// Call `fnptr` with `args` (a1 first) through the platform C ABI and
/// return the i64 result. Only integer/pointer arguments are supported —
/// which is all the Forth dialect has.
#[allow(clippy::too_many_lines)]
pub unsafe fn ffi_call(fnptr: i64, args: &[i64]) -> i64 {
    if fnptr == 0 {
        return 0;
    }
    let f = fnptr as usize;
    // SAFETY: the arities are static, so each arm calls through a
    // correctly-typed (integer-only) function pointer. This matches what
    // fjit/fnative emit and what f2c's switch does.
    unsafe {
        match args.len() {
            0 => std::mem::transmute::<usize, extern "C" fn() -> i64>(f)(),
            1 => std::mem::transmute::<usize, extern "C" fn(i64) -> i64>(f)(args[0]),
            2 => std::mem::transmute::<usize, extern "C" fn(i64, i64) -> i64>(f)(
                args[0], args[1],
            ),
            3 => std::mem::transmute::<usize, extern "C" fn(i64, i64, i64) -> i64>(f)(
                args[0], args[1], args[2],
            ),
            4 => std::mem::transmute::<
                usize,
                extern "C" fn(i64, i64, i64, i64) -> i64,
            >(f)(args[0], args[1], args[2], args[3]),
            5 => std::mem::transmute::<
                usize,
                extern "C" fn(i64, i64, i64, i64, i64) -> i64,
            >(f)(args[0], args[1], args[2], args[3], args[4]),
            6 => std::mem::transmute::<
                usize,
                extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64,
            >(f)(args[0], args[1], args[2], args[3], args[4], args[5]),
            7 => std::mem::transmute::<
                usize,
                extern "C" fn(i64, i64, i64, i64, i64, i64, i64) -> i64,
            >(f)(args[0], args[1], args[2], args[3], args[4], args[5], args[6]),
            8 => std::mem::transmute::<
                usize,
                extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64) -> i64,
            >(f)(
                args[0], args[1], args[2], args[3], args[4], args[5], args[6],
                args[7],
            ),
            _ => unreachable!("front end caps FFI calls at 8 arguments"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn libc_ffi_calls_work() {
        // abs() from libc, through dlopen/dlsym/ffi_call.
        let h = dl_open("libc.so.6");
        let abs = if h != 0 { dl_sym(h, "abs") } else { 0 };
        if abs == 0 {
            eprintln!("skipping: no libc.so.6 on this host");
            return;
        }
        let r = unsafe { ffi_call(abs, &[-42]) };
        assert_eq!(r, 42);
    }

    #[test]
    fn null_pointer_call_is_a_noop_zero() {
        assert_eq!(unsafe { ffi_call(0, &[1, 2]) }, 0);
    }
}
