//! End-to-end tests: `fjit-run <prog.f>` (JIT-compiled, optimizer on)
//! versus the reference engine executed in-process with a capturing
//! host — exactly what `finterp` runs. Byte-identical stdout, stderr,
//! and exit code, including the runtime-error paths.

#![cfg(unix)]

use forth_core::engine::Engine;
use forth_core::errors::RunError;
use forth_core::host::BufferHost;
use forth_core::Frontend;
use std::process::Command;

/// The reference outcome: unoptimized compile through the standard
/// prelude, executed by the shared engine, errors reported the way the
/// CLIs do (`runtime error: <text>\n` on stderr, exit 1; `Exit(n)` → n).
fn run_reference(source: &str) -> (Vec<u8>, Vec<u8>, i32) {
    let mut fe = Frontend::new(true);
    let program = fe.compile_source(source, "prog.f").expect("reference compile");
    let mut engine = Engine::with_io(&program, Box::new(BufferHost::with_stdin(Vec::new())));
    let outcome = engine.run();
    let host = engine.io.as_any().downcast_ref::<BufferHost>().expect("buffer host");
    match outcome {
        Ok(()) => (host.stdout.clone(), Vec::new(), 0),
        Err(RunError::Exit(code)) => (host.stdout.clone(), Vec::new(), code),
        Err(err) => (
            host.stdout.clone(),
            format!("runtime error: {}\n", err.message()).into_bytes(),
            1,
        ),
    }
}

/// The JIT outcome: the `fjit-run` binary (same front end, optimizer on,
/// JIT-compiled) run as a subprocess with empty stdin.
fn run_jit(source: &str) -> (Vec<u8>, Vec<u8>, i32) {
    let dir = std::env::temp_dir().join(format!(
        "fjit-e2e-{}-{}",
        std::process::id(),
        source.len()
    ));
    std::fs::create_dir_all(&dir).expect("tempdir");
    let file = dir.join("prog.f");
    std::fs::write(&file, source).expect("write prog.f");
    let out = Command::new(env!("CARGO_BIN_EXE_fjit-run"))
        .arg(&file)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("spawn fjit-run");
    let _ = std::fs::remove_dir_all(&dir);
    (out.stdout, out.stderr, out.status.code().unwrap_or(-1))
}

fn check(source: &str) {
    let (want_out, want_err, want_code) = run_reference(source);
    let (got_out, got_err, got_code) = run_jit(source);
    assert_eq!(got_out, want_out, "stdout mismatch for {source:?}");
    assert_eq!(got_err, want_err, "stderr mismatch for {source:?}");
    assert_eq!(got_code, want_code, "exit code mismatch for {source:?}");
}

#[test]
fn hello() {
    check(".\" Hello, world!\" CR");
}

#[test]
fn arithmetic_and_dots() {
    check("1 2 + . 3 4 * . 100 7 / . 100 7 MOD . -5 . CR");
}

#[test]
fn wrapping_arithmetic() {
    check(
        ": BIG 9223372036854775807 ; \
         BIG BIG + . \
         BIG 1+ . \
         -9223372036854775808 DUP . ABS . \
         -1 63 LSHIFT . \
         1 63 LSHIFT 1 RSHIFT .",
    );
}

#[test]
fn fib_loop() {
    // OVER duplicates the current fib seed, TUCK evolves ( a b -- b a+b ).
    check(
        ": FIB ( n -- ) 0 1 ROT 0 DO OVER . TUCK + LOOP 2DROP ; \
         10 FIB CR",
    );
}

#[test]
fn stack_shuffles() {
    check("1 2 3 ROT . . . 5 6 TUCK . . . 7 8 NIP . 9 10 2DUP . . . . CR");
}

#[test]
fn memory_words() {
    check(
        "VARIABLE X 42 X ! X @ . \
         65 X C! X C@ . \
         100 ALLOC DUP 7 SWAP ! DUP @ . CR",
    );
}

#[test]
fn comparisons() {
    check("1 2 < . 2 1 < . 3 3 = . 0 0= . 4 5 <> . 3 3 <= . 3 3 >= . CR");
}

#[test]
fn nested_calls_and_return_stack() {
    check(
        ": C 25 ; : B C C + ; : A B B * ; A . CR \
         1 2 >R R> + . R@ . CR",
    );
}

#[test]
fn string_and_type() {
    check(".\" abc\" CR S\" def\" TYPE CR");
}

#[test]
fn do_loop_with_i() {
    check(": GO 5 0 DO I . LOOP CR ; GO GO");
}

#[test]
fn division_by_zero() {
    check("1 0 / .");
}

#[test]
fn modulo_by_zero() {
    check("10 0 MOD .");
}

#[test]
fn data_stack_underflow() {
    check("DROP");
}

#[test]
fn data_stack_underflow_after_work() {
    check("1 2 + . DROP DROP");
}

#[test]
fn memory_out_of_bounds() {
    check("0 @ .");
}

#[test]
fn memory_negative_address() {
    check("-1 @ .");
}

#[test]
fn out_of_memory() {
    check("2000000000 ALLOC .");
}

#[test]
fn bye_exits_clean() {
    check(".\" pre\" CR BYE .\" post\"");
}

#[test]
fn top_level_exit_ends_the_program() {
    // EXIT at top level pops the sentinel like the engine does — a clean
    // end, with everything behind it dead.
    check(".\" a\" EXIT .\" b\" CR .\" c\"");
}

#[test]
fn return_stack_capacity_matches_engine() {
    // The engine's return stack holds 65536 entries INCLUDING the sentinel:
    // 65535 nested calls fit, the 65536th push dies with `return stack
    // overflow`. Core words only — `1+` is a prelude word whose own call
    // frame would muddy the count. Region sizing on both native arches must
    // land on that exact number.
    check(
        "VARIABLE D : R D @ 1 + DUP D ! 65535 < IF RECURSE THEN ; R D @ . CR",
    );
    check("VARIABLE D : R D @ 1 + DUP D ! 65536 < IF RECURSE THEN ; R");
}
