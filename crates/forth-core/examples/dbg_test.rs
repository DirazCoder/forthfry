//! Ad-hoc smoke test driving real programs through the engine.

use forth_core::host::BufferHost;
use std::io::Write;

fn run(name: &str, src: &str) {
    print!("-- {}: ", name);
    let _ = std::io::stdout().flush();
    let mut fe = forth_core::Frontend::new(true);
    match fe.compile_source(src, "t.f") {
        Ok(p) => {
            let mut eng = forth_core::engine::Engine::with_io(&p, Box::new(BufferHost::default()));
            let errout = match eng.run() {
                Ok(()) => String::new(),
                Err(e) => format!("runtime error: {}", e.message()),
            };
            let host = match eng.io.as_any().downcast_ref::<BufferHost>() {
                Some(h) => h,
                None => panic!("wrong host"),
            };
            println!(
                "out={:?} err={:?}",
                String::from_utf8_lossy(&host.stdout),
                errout
            );
            let _ = std::io::stdout().flush();
        }
        Err(e) => println!("COMPILE ERROR: {}", e),
    }
}

fn main() {
    run("hello", ": HI .\" hello world\" ; HI CR ");
    run("arith", "1 2 + . 10 3 - . 6 7 * . CR ");
    run(
        "fib",
        ": FIB DUP 2 < IF DROP 1 ELSE DUP 1 - RECURSE SWAP 2 - RECURSE + THEN ; 15 FIB . CR ",
    );
    run("loop-sum", "0 10 0 DO 1 + LOOP . CR ");
    run("loop-i", ": SUM0 ( n -- ) 0 SWAP 0 DO 1 + LOOP . ; 5 SUM0 CR ");
    run("vars", "VARIABLE X 42 X ! X @ . CR 7 X +! X @ . CR ");
    run(
        "mem",
        "CREATE BUF 16 ALLOT 99 BUF ! BUF @ . CR 65 BUF C! BUF C@ EMIT CR ",
    );
    run("strings", "S\" abc\" TYPE CR ");
    run("cond", "5 3 > IF .\" yes\" ELSE .\" no\" THEN CR ");
    run("begin-while", "0 BEGIN DUP 5 < WHILE DUP . 1 + REPEAT DROP CR ");
    run("neg", "-42 . CR -9223372036854775808 . CR ");
    run("minmax", "3 9 MIN . 3 9 MAX . CR ");
    run("abs", "-7 ABS . CR ");
    run("i64wrap", "9223372036854775807 1 + . CR ");
    run("divzero", "1 0 / . CR ");
    run("underflow", "DROP CR ");
    run("nest-loops", ": LINE ( n -- ) 10 1 DO DUP . LOOP DROP CR ; 3 LINE ");
    run(
        "deep-recursion",
        ": CNT ( n -- ) DUP 0 > IF DUP . 1 - RECURSE ELSE DROP THEN ; 5 CNT CR ",
    );
    run("constant", "42 CONSTANT ANSWER ANSWER . CR ");
    run("bracket-literal", ": X [ 40 2 + ] LITERAL ; X . CR ");
    run("bye", "1 . BYE 2 . ");
    run("oob", "99999999 @ . CR ");
}
