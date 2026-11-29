//! End-to-end differential tests for the C backend: `f2c::transpile` →
//! `cc -O2` → run the binary, against the reference interpreter
//! semantics executed in-process, asserting byte-identical stdout,
//! stderr, and exit code for each of the 16 canonical programs in the
//! f2c task contract.
//!
//! ## What each side is
//!
//! * **Expected** — exactly what `finterp` runs: the program compiled
//!   unoptimized through `Frontend::new(true)` (standard prelude), then
//!   executed by `forth_core::engine::Engine` with a capturing host.
//!   Runtime errors are reported the way `finterp`'s `main` does —
//!   `runtime error: <text>\n` on stderr, exit code 1 (`BYE` maps to
//!   `RunError::Exit(n)` → n).
//! * **Actual** — `transpile(source, "prog.f", true)` (the CLI default:
//!   same front end, then the shared optimizer), handed to `cc -O2
//!   … -ldl` in a temp dir and executed with empty stdin.
//!
//! So each test also checks that the optimizer is transparent to
//! observable behavior for the program under test: the reference side
//! never runs it.
//!
//! ## Hosts
//!
//! Pure-computation programs use `forth_core::host::BufferHost` (the
//! in-memory capture host the differential harness uses). The file-IO
//! program needs a host with *real* files to have anything to compare
//! against — `BufferHost::open_file` returns -1 — so that one test runs
//! the reference side against `FileHost`: a byte-exact in-process
//! replica of `finterp`'s `StdioHost` (same fd-table semantics, quirks
//! included: the first `OPEN-FILE` lands in slot 0, fd 0/1/2 always hit
//! the std streams, `CLOSE-FILE` only frees slots >= 3) with the std
//! streams swapped for in-memory capture. Both sides write and re-read
//! the same `/tmp/f2c_io_test.txt`, so both must see `abc`.
//!
//! ## Skipping
//!
//! The whole suite skips gracefully (one eprintln, passing test) when
//! `cc` isn't on PATH — the transpiled C is still exercised by the lib
//! unit tests in that environment.

use forth_core::engine::Engine;
use forth_core::errors::RunError;
use forth_core::host::{BufferHost, HostIo};
use forth_core::Frontend;
use std::any::Any;
use std::fs;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------

/// One execution's complete observable behavior.
#[derive(Debug)]
struct Outcome {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    code: i32,
}

/// Is a C compiler reachable as `cc`? Probed once per test binary; the
/// task contract prescribes plain `cc`, which every gcc/clang/bsd
/// toolchain installs.
fn cc_available() -> bool {
    static CC: OnceLock<bool> = OnceLock::new();
    *CC.get_or_init(|| Command::new("cc").arg("--version").output().is_ok())
}

/// The expected side: the reference engine (what `finterp` runs),
/// unoptimized, with a capturing host. `files` selects the host —
/// `BufferHost` normally, `FileHost` for the file-IO program (see the
/// module docs).
fn run_reference(source: &str, files: bool) -> Outcome {
    let mut fe = Frontend::new(true);
    let program = fe
        .compile_source(source, "prog.f")
        .expect("test program must compile through the shared front end");
    let host: Box<dyn HostIo> = if files {
        Box::new(FileHost::default())
    } else {
        Box::new(BufferHost::with_stdin(Vec::new()))
    };
    let mut engine = Engine::with_io(&program, host);
    let result = engine.run();

    // Pull the captured streams back out through as_any(), whichever
    // host ran.
    let (stdout, mut stderr) = if files {
        let h = engine.io.as_any().downcast_ref::<FileHost>().unwrap();
        (h.stdout.clone(), h.stderr.clone())
    } else {
        let h = engine.io.as_any().downcast_ref::<BufferHost>().unwrap();
        (h.stdout.clone(), h.stderr.clone())
    };

    // Map the run result exactly like finterp's main: clean end → 0,
    // BYE → its status, anything else → the errors.rs text on stderr
    // with exit code 1 (after whatever the program had already written
    // to fd 2, which is the reference's write order).
    let code = match result {
        Ok(()) => 0,
        Err(RunError::Exit(c)) => c,
        Err(err) => {
            stderr.extend_from_slice(format!("runtime error: {}\n", err.message()).as_bytes());
            1
        }
    };
    Outcome { stdout, stderr, code }
}

/// The actual side: transpile (optimized, like the CLI default), hand
/// the single C file to `cc -O2 … -ldl`, run it with empty stdin.
fn run_compiled(name: &str, source: &str) -> Outcome {
    let dir = temp_dir(name);
    fs::create_dir_all(&dir).expect("create temp dir");
    let c_path = dir.join("program.c");
    let bin_path = dir.join("program");

    let c = f2c::transpile(source, "prog.f", true).expect("transpile must succeed");
    fs::write(&c_path, c).expect("write program.c");

    let cc = Command::new("cc")
        .arg("-O2")
        .arg("-o")
        .arg(&bin_path)
        .arg(&c_path)
        .arg("-ldl")
        .output()
        .expect("spawn cc");
    assert!(
        cc.status.success(),
        "cc -O2 failed on the transpiled {name}:\n{}",
        String::from_utf8_lossy(&cc.stderr),
    );

    let run = Command::new(&bin_path)
        .stdin(Stdio::null())
        .output()
        .expect("run the compiled binary");
    Outcome {
        stdout: run.stdout,
        stderr: run.stderr,
        code: run.status.code().unwrap_or(-1),
    }
}

/// A fresh scratch dir per test, so parallel tests never share one.
fn temp_dir(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("f2c-e2e-{name}-{}", std::process::id()))
}

/// The whole differential assertion: byte-identical stdout, byte-identical
/// stderr, identical exit code.
fn assert_matches_reference(name: &str, source: &str, files: bool) {
    if !cc_available() {
        eprintln!("skipping f2c e2e `{name}`: no cc on PATH");
        return;
    }
    let expected = run_reference(source, files);
    let actual = run_compiled(name, source);

    assert_eq!(
        expected.stdout,
        actual.stdout,
        "{name}: stdout mismatch\n  reference: {:?}\n  binary:    {:?}",
        expected.stdout,
        actual.stdout,
    );
    assert_eq!(
        expected.stderr,
        actual.stderr,
        "{name}: stderr mismatch\n  reference: {:?}\n  binary:    {:?}",
        expected.stderr,
        actual.stderr,
    );
    assert_eq!(
        expected.code, actual.code,
        "{name}: exit code mismatch (reference {} vs binary {})",
        expected.code, actual.code,
    );

    // Best-effort cleanup; a leftover dir never fails a test.
    let _ = fs::remove_dir_all(temp_dir(name));
}

// ---------------------------------------------------------------------------
// the reference StdioHost, re-captured in memory (file-IO test)
// ---------------------------------------------------------------------------

/// `finterp`'s `StdioHost` with the process std streams swapped for
/// in-memory buffers: real `std::fs` files through the exact fd-table
/// semantics of the reference, so the file-IO test compares the binary
/// against precisely what `finterp X.f` would do.
struct FileHost {
    files: Vec<Option<fs::File>>,
    stdin: std::io::Cursor<Vec<u8>>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

impl Default for FileHost {
    fn default() -> Self {
        FileHost {
            files: Vec::new(),
            stdin: std::io::Cursor::new(Vec::new()),
            stdout: Vec::new(),
            stderr: Vec::new(),
        }
    }
}

impl HostIo for FileHost {
    fn as_any(&mut self) -> &mut dyn Any {
        self
    }

    fn emit(&mut self, byte: u8) {
        self.stdout.push(byte);
    }

    fn key(&mut self) -> i32 {
        let mut buf = [0u8; 1];
        match self.stdin.read(&mut buf) {
            Ok(1) => buf[0] as i32,
            _ => -1,
        }
    }

    // The reference's fd table, quirks included: free slots are scanned
    // from index 3, but an empty table grows at 0/1/2 (so the first
    // OPEN-FILE returns 0, verified against finterp), and a failed open
    // reports -1.
    fn open_file(&mut self, path: &str, mode: i64) -> i64 {
        let file = match mode {
            0 => fs::OpenOptions::new().read(true).open(path),
            1 => fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(path),
            2 => fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .open(path),
            _ => return -1,
        };
        match file {
            Ok(f) => {
                let mut slot = None;
                for (i, s) in self.files.iter().enumerate().skip(3) {
                    if s.is_none() {
                        slot = Some(i);
                        break;
                    }
                }
                let idx = match slot {
                    Some(i) => i,
                    None => {
                        self.files.push(None);
                        self.files.len() - 1
                    }
                };
                self.files[idx] = Some(f);
                idx as i64
            }
            Err(_) => -1,
        }
    }

    fn read_file(&mut self, fd: i64, buf: &mut [u8]) -> i64 {
        if buf.is_empty() {
            return 0;
        }
        let file = match fd {
            0 => {
                return match self.stdin.read(buf) {
                    Ok(n) => n as i64,
                    Err(_) => -1,
                }
            }
            fd => match self.files.get_mut(fd.max(0) as usize).and_then(|f| f.as_mut()) {
                Some(f) => f,
                None => return -1,
            },
        };
        match file.read(buf) {
            Ok(n) => n as i64,
            Err(_) => -1,
        }
    }

    fn write_file(&mut self, fd: i64, buf: &[u8]) -> i64 {
        if buf.is_empty() {
            return 0;
        }
        match fd {
            1 => {
                self.stdout.extend_from_slice(buf);
                buf.len() as i64
            }
            2 => {
                self.stderr.extend_from_slice(buf);
                buf.len() as i64
            }
            fd => match self.files.get_mut(fd.max(0) as usize).and_then(|f| f.as_mut()) {
                Some(f) => match f.write_all(buf) {
                    Ok(()) => buf.len() as i64,
                    Err(_) => -1,
                },
                None => -1,
            },
        }
    }

    fn close_file(&mut self, fd: i64) {
        if fd >= 3 {
            if let Some(slot) = self.files.get_mut(fd as usize) {
                *slot = None;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// the 16 canonical programs
// ---------------------------------------------------------------------------

/// (1) `." hello" CR` — string literals in the data section, TYPE, EMIT.
#[test]
fn e2e_01_hello() {
    assert_matches_reference("hello", ".\" hello\" CR", false);
}

/// (2) `1 2 + .` — the optimizer folds this to `Push(3)` before the
/// lowering even sees it; number printing without a trailing CR.
#[test]
fn e2e_02_add_dot() {
    assert_matches_reference("add_dot", "1 2 + .", false);
}

/// (3) Naive recursive FIB — word calls become C recursion; the `depth`
/// budget prologue/epilogue must keep RECURSE honest.
#[test]
fn e2e_03_fib() {
    assert_matches_reference(
        "fib",
        ": FIB DUP 2 < IF DROP 1 ELSE DUP 1 - RECURSE SWAP 2 - RECURSE + THEN ; \
         15 FIB . CR",
        false,
    );
}

/// (4) `DO … LOOP` — the prelude's return-stack juggling (>R >R R@ R>)
/// exercises the `rs` array in the generated C.
#[test]
fn e2e_04_do_loop() {
    assert_matches_reference("do_loop", "10 1 DO I . LOOP CR", false);
}

/// (5) `BEGIN … WHILE … REPEAT` — Branch/ZeroBranch lowered to gotos.
#[test]
fn e2e_05_begin_while() {
    assert_matches_reference(
        "begin_while",
        "0 BEGIN DUP 5 < WHILE DUP . 1 + REPEAT DROP CR",
        false,
    );
}

/// (6) `VARIABLE` + `!` `@` `+!` — 64-bit little-endian stores/loads in
/// RAM at a compile-time data address.
#[test]
fn e2e_06_variable() {
    assert_matches_reference("variable", "VARIABLE X 5 X ! X @ 2 * . CR 3 X +! X @ . CR", false);
}

/// (7) `CREATE`/`ALLOT`/`C!`/`C@` — byte-granular data section,
/// single-byte store/load, EMIT of the low 8 bits.
#[test]
fn e2e_07_create_allot() {
    assert_matches_reference("create_allot", "CREATE B 8 ALLOT 65 B C! B C@ EMIT CR", false);
}

/// (8) The i64::MIN literal — has no positive C literal form, so it must
/// be spelled (-INT64_MAX - 1) and print back as -9223372036854775808.
#[test]
fn e2e_08_i64_min() {
    assert_matches_reference("i64_min", "-9223372036854775808 . CR", false);
}

/// (9) MAX+1 — wrapping addition through uint64_t casts must land back
/// on INT64_MIN, matching the interpreter's wrapping_add.
#[test]
fn e2e_09_wrap_add() {
    assert_matches_reference("wrap_add", "9223372036854775807 1 + . CR", false);
}

/// (10) Division by zero — the divisor check fires before the dividend
/// is popped, with the exact errors.rs text and exit code 1.
#[test]
fn e2e_10_div_zero() {
    assert_matches_reference("div_zero", "1 0 / .", false);
}

/// (11) `DROP` on an empty stack — the POP() underflow guard.
#[test]
fn e2e_11_underflow() {
    assert_matches_reference("underflow", "DROP", false);
}

/// (12) An out-of-bounds fetch — signed-decimal address in the memory
/// OOB message (the +8-byte range check for a 64-bit load).
#[test]
fn e2e_12_oob_fetch() {
    assert_matches_reference("oob_fetch", "99999999 @ .", false);
}

/// (13) Recursion 300 deep — enough nesting to prove the C call stack
/// carries Forth word calls and the depth counter bookkeeping works.
#[test]
fn e2e_13_countdown() {
    assert_matches_reference(
        "countdown",
        ": C DUP 0 > IF DUP . 1 - RECURSE ELSE DROP THEN ; 300 C CR",
        false,
    );
}

/// (14) File IO — open for write, write `abc`, close, reopen for read,
/// read into an ALLOC buffer (realloc'd RAM), TYPE it. The reference
/// side runs against FileHost (see module docs); both sides use
/// /tmp/f2c_io_test.txt.
#[test]
fn e2e_14_file_io() {
    assert_matches_reference(
        "file_io",
        "S\" /tmp/f2c_io_test.txt\" 1 OPEN-FILE >R\n\
         R@ S\" abc\" WRITE-FILE DROP\n\
         R> CLOSE-FILE\n\
         64 ALLOC DUP\n\
         S\" /tmp/f2c_io_test.txt\" 0 OPEN-FILE >R\n\
         R@ ROT 64 READ-FILE\n\
         R> CLOSE-FILE\n\
         TYPE CR",
        true,
    );
}

/// (15) `CONSTANT` — a compile-time-literal-consuming defining word.
#[test]
fn e2e_15_constant() {
    assert_matches_reference("constant", "42 CONSTANT A A . CR", false);
}

/// (16) A 100-iteration accumulating DO LOOP — loop indices through the
/// return stack plus wrapping arithmetic on the accumulator.
#[test]
fn e2e_16_sum_loop() {
    assert_matches_reference("sum_loop", ": D 0 SWAP 0 DO I + LOOP . ; 100 D CR", false);
}
