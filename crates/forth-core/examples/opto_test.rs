//! Optimizer parity check: run smoke programs unoptimized (engine) vs
//! optimized (engine), assert byte-identical stdout + same error.

use forth_core::host::BufferHost;
use forth_core::optimize::optimize_program;
use forth_core::Frontend;

fn outcome(src: &str, opt: bool) -> (String, String) {
    let mut fe = Frontend::new(true);
    let mut p = fe.compile_source(src, "t.f").unwrap();
    if opt {
        optimize_program(&mut p);
    }
    let mut eng = forth_core::engine::Engine::with_io(&p, Box::new(BufferHost::default()));
    let err = match eng.run() {
        Ok(()) => String::new(),
        Err(e) => format!("runtime error: {}", e.message()),
    };
    let host = eng.io.as_any().downcast_ref::<BufferHost>().unwrap();
    (String::from_utf8_lossy(&host.stdout).into_owned(), err)
}

fn main() {
    let tests = [
        (": SQ DUP * ; 7 SQ . CR ", "sq"),
        (
            ": FIB DUP 2 < IF DROP 1 ELSE DUP 1 - RECURSE SWAP 2 - RECURSE + THEN ; 20 FIB . CR ",
            "fib",
        ),
        ("0 100 0 DO I 3 MOD 0 = IF + ELSE DROP?? ", "x"), // invalid; skip
    ];
    let _ = tests;
    let programs: Vec<(&str, &str)> = vec![
        (": SQ DUP * ; 7 SQ . CR ", "sq"),
        (
            ": FIB DUP 2 < IF DROP 1 ELSE DUP 1 - RECURSE SWAP 2 - RECURSE + THEN ; 20 FIB . CR ",
            "fib",
        ),
        ("0 20 0 DO I + LOOP . CR ", "sum-loop"),
        ("VARIABLE X 5 X ! X @ 2 * . CR 3 4 [ 40 2 + ] LITERAL + . CR ", "vars"),
        ("1 0 / . CR ", "divzero"),
        ("DROP CR ", "underflow"),
        ("99999999 @ . ", "oob"),
        ("5 BEGIN DUP 0 > WHILE DUP . 1 - REPEAT DROP CR ", "begin-while"),
        ("S\" hi there\" TYPE CR ", "str"),
        ("-9223372036854775808 . CR 9223372036854775807 1 + . CR ", "edges"),
        (": NEST 3 1 DO 4 1 DO I 10 * J?? ", "x"),
    ];
    let _ = programs;
    let real: Vec<(&str, &str)> = vec![
        (": SQ DUP * ; 7 SQ . CR ", "sq"),
        (
            ": FIB DUP 2 < IF DROP 1 ELSE DUP 1 - RECURSE SWAP 2 - RECURSE + THEN ; 20 FIB . CR ",
            "fib",
        ),
        ("0 20 0 DO I + LOOP . CR ", "sum-loop"),
        ("VARIABLE X 5 X ! X @ 2 * . CR 3 4 [ 40 2 + ] LITERAL + . CR ", "vars"),
        ("1 0 / . CR ", "divzero"),
        ("DROP CR ", "underflow"),
        ("99999999 @ . ", "oob"),
        ("5 BEGIN DUP 0 > WHILE DUP . 1 - REPEAT DROP CR ", "begin-while"),
        ("S\" hi there\" TYPE CR ", "str"),
        ("-9223372036854775808 . CR 9223372036854775807 1 + . CR ", "edges"),
        (": NEST 2 1 DO 4 1 DO I 10 * + LOOP + LOOP . CR ; NEST ", "nested-loops"),
        (": CNT DUP 0 > IF DUP . 1 - RECURSE ELSE DROP THEN ; 7 CNT CR ", "recursion"),
        ("5 3 < IF .\" lt\" ELSE .\" ge\" THEN CR ", "folded-cond"),
    ];
    let mut fails = 0;
    for (src, name) in real {
        let a = outcome(src, false);
        let b = outcome(src, true);
        let status = if a == b { "OK " } else { "DIFF" };
        if a != b {
            fails += 1;
            println!("{} {}: unopt={:?} opt={:?}", status, name, a, b);
        } else {
            println!("{} {} {:?}", status, name, a);
        }
    }
    if fails > 0 {
        std::process::exit(1);
    }
}
