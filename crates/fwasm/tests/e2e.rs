//! End-to-end verification of the fwasm backend, the way the backend
//! contract means it to be checked: compile real programs through the same
//! public API the CLI uses (`fwasm::compile_wasm` / `fwasm::compile_browser`),
//! execute the artifacts, and diff stdout, stderr, and exit status against
//! `forth_core::engine::Engine` — the ground-truth interpreter — running the
//! identical source in-process over `BufferHost`, exactly like `finterp`
//! (unoptimized engine, errors mapped to `runtime error: <text>\n` + exit 1,
//! `BYE` to exit 0).
//!
//! Three execution tiers, strongest available first:
//!
//! 1. `node out.js` — the browser bundle (embedded module + minimal WASI
//!    shim). Node compiles the module with V8, so this tier both *validates*
//!    every function body and runs it end-to-end. Runs whenever `node` is
//!    on PATH (it is in this sandbox; if it is not, the tier skips with a
//!    note rather than failing).
//! 2. `wasmtime run prog.wasm` — the raw WASI module under a real
//!    preview-1 host. Runs whenever `wasmtime` is on PATH; absent here, so
//!    the tier reports the skip with `eprintln!` per the contract and the
//!    structural tier below still runs.
//! 3. Structural checks — section walk, import/export surface, counts,
//!    branch-label balance, data-segment bounds — always, even when no
//!    wasm runtime exists anywhere on the machine.
//!
//! The program list starts with the required verification set from the
//! backend contract (printing, arithmetic, recursion through RECURSE,
//! DO/LOOP, WHILE/REPEAT, VARIABLE/CREATE/ALLOT, the i64::MIN literal,
//! wraparound, division by zero, data-stack underflow, the out-of-bounds
//! address message, and the loop-sum word) and then adds the corners that
//! historically break wasm lowerings: KEY at EOF and with input, ALLOC
//! growth and exhaustion, shift/modulo edge values, >R/R@/R>, the ffi
//! rejection, nested DO-loops, IF inside LOOP, IF/ELSE inside WHILE, LOOP
//! inside IF, a failed OPEN-FILE, and a WRITE-FILE onto stdout.

use forth_core::compile::Frontend;
use forth_core::engine::Engine;
use forth_core::errors::RunError;
use forth_core::host::BufferHost;
use fwasm::{compile_browser, compile_wasm};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

// ---------------------------------------------------------------------------
// the program corpus
// ---------------------------------------------------------------------------

struct Case {
    name: &'static str,
    source: &'static str,
    /// Bytes KEY drains (empty = EOF immediately for every read).
    stdin: &'static str,
}

const fn case(name: &'static str, source: &'static str) -> Case {
    Case {
        name,
        source,
        stdin: "",
    }
}

/// The required 13 verification programs, verbatim from the backend
/// contract. Their expected outputs are NOT hand-written —
/// [`reference`] computes them from the engine so the diff is against the
/// same ground truth every other backend is differentially tested against.
const REQUIRED: &[Case] = &[
    case("hello", ".\" hello\" CR"),
    case("add", "1 2 + . CR"),
    case(
        "fib15",
        ": FIB DUP 2 < IF DROP 1 ELSE DUP 1 - RECURSE SWAP 2 - RECURSE + THEN ; 15 FIB . CR",
    ),
    case("doloop", "10 1 DO I . LOOP CR"),
    case(
        "whilerepeat",
        "0 BEGIN DUP 5 < WHILE DUP . 1 + REPEAT DROP CR",
    ),
    case("variable", "VARIABLE X 5 X ! X @ 2 * . CR"),
    case("create-allot", "CREATE B 8 ALLOT 65 B C! B C@ EMIT CR"),
    case("int-min", "-9223372036854775808 . CR"),
    case("wrap", "9223372036854775807 1 + . CR"),
    case("div-zero", "1 0 / ."),
    case("underflow", "DROP"),
    case("oob", "99999999 @ ."),
    case("sum-loop", ": D 0 SWAP 0 DO I + LOOP . ; 100 D CR"),
];

/// Extra corners beyond the required set. Every one of these has caught a
/// real miscompile in some wasm backend at some point: `$dec`'s digit
/// cursor (the OOB message), the f32-confusable comparison opcodes, the
/// shift mask, the div/rem MIN guard, the tower's block-inside-loop
/// placements, and the shim's fd routing.
const CORNERS: &[Case] = &[
    case("key-eof", "KEY . CR"),
    Case {
        name: "key-two",
        source: "KEY EMIT KEY EMIT CR",
        stdin: "AB",
    },
    // ALLOC's first block sits at ram_len (1 MiB here) and the second
    // exhausts the 1 GiB cap: exercises both the bump arithmetic, the
    // `out of memory` text, and FREE's consume-only no-op.
    case("alloc-exhaust", "1024 ALLOC DUP . FREE CR 1073741824 ALLOC ."),
    // Shift counts masked mod 64, logical (not arithmetic) RSHIFT on a
    // negative value, INT64_MIN / -1 wrapping (wasm i64.div_s would trap
    // there), INT64_MIN % -1 = 0, and MOD following the dividend.
    case(
        "shift-mod",
        "1 65 LSHIFT . -1 1 RSHIFT . -9223372036854775808 -1 / . -9223372036854775808 -1 MOD . -7 3 MOD . CR",
    ),
    // BYE exits 0 immediately — the trailing text after it never runs.
    case("bye", ".\" x\" BYE .\" y\" CR"),
    // EXIT mid-word returns to the caller; the rest of X is dead.
    case("exit-word", ": X 1 EXIT 2 ; 5 X . CR"),
    // A data section past 1 MiB must lift ram_len on both sides (the wasm
    // global init and the engine agree on max(1 MiB, data_len)), so the
    // last alloted cells are valid addresses.
    case("ram-len-data", "CREATE B 1048576 ALLOT 42 B 1048572 + ! B 1048572 + @ . CR"),
    // Unaligned 8-byte access: the engine assembles bytes little-endian,
    // wasm loads are alignment-hinted with align=0.
    case("unaligned", "CREATE B 16 ALLOT 7 B 1 + ! B 1 + @ . CR"),
    case("rstack", "1 >R R@ . R> DROP CR"),
    case("ffi", ": F FFI-CALL 0 ; 5 F"),
    // Stack shuffles with every cell printed: ROT is (a b c -- b c a)
    // and OVER is (a b -- a b a) in the engine's exact pop/push order.
    case("rot", "1 2 3 ROT . . . CR"),
    case("over", "1 2 OVER . . . CR"),
    // Every boolean-producing op at once: comparisons must yield -1/0,
    // not wasm's raw 0/1 comparison bits.
    case(
        "booleans",
        "1 2 < . 2 1 < . 1 1 = . 5 0= . 5 3 AND . 5 3 OR . 5 3 XOR . CR",
    ),
    // Sub and Mul wraparound to complement the required add-wrap case
    // (and its optimizer-folded twin).
    case("arith-wrap", "0 1 - . 4611686018427387904 2 * . CR"),
    // EMIT masks to the low byte: the engine's `c & 0xFF` and store8's
    // truncation agree on -1 -> 0xFF.
    case("emit-mask", "-1 EMIT CR"),
    // The 65537th push: the data-stack region's exact ceiling, reached
    // two cells per iteration (65536 of them) so the engine and the
    // module fail on the same push with the same text.
    case("stack-overflow", "BEGIN 1 0 UNTIL"),
    // Negative and minimal out-of-bounds addresses exercise $dec's sign
    // byte and its 2^63 magnitude path (unsigned div/rem over the
    // i64::MIN bit pattern).
    case("oob-negative", "-1 @ ."),
    case("oob-min", "-9223372036854775808 @ ."),
    // File-op argument tuples in the engine's exact pop order (fd addr
    // len): a read from a bad fd fails -1 on both hosts, and a write into
    // an out-of-range buffer dies with the address message before any
    // WASI call, exactly like the engine's check_range.
    case("read-bad-fd", "CREATE BUF 8 ALLOT 5 BUF 4 READ-FILE . CR"),
    case("write-oob", "9 99999999 9 WRITE-FILE ."),
    // The tower stress shapes: nested backward loops, a forward exit
    // inside a backward loop, a loop inside a forward block (the case a
    // loop-open-to-body-end tower cannot express), and if/else in a while.
    case("nested-do", ": X 3 0 DO 5 0 DO I . LOOP CR LOOP ; X"),
    case("if-in-loop", ": X 8 0 DO I 5 < IF I . THEN LOOP CR ; X"),
    case(
        "ifelse-in-while",
        ": X 0 BEGIN DUP 10 < WHILE DUP 2 MOD 0= IF DUP . ELSE DUP 3 * . THEN 1 + REPEAT DROP CR ; X",
    ),
    case("loop-in-if", ": X 1 IF 3 0 DO I . LOOP THEN CR ; X"),
    // File IO that behaves identically in engine-BufferHost, the browser
    // shim (path_open -> errno 8 -> -1) and wasmtime without a preopen: a
    // failed open (with CLOSE-FILE exercising its consume-only lowering),
    // and a write onto the stdout fd.
    case("open-missing", "S\" fwasm-no-such-file\" 0 OPEN-FILE . 5 CLOSE-FILE CR"),
    case("write-stdout", "1 S\" hi\" WRITE-FILE . CR"),
];

fn all_cases() -> Vec<&'static Case> {
    REQUIRED.iter().chain(CORNERS.iter()).collect()
}

// ---------------------------------------------------------------------------
// expected behavior: the reference engine, in-process
// ---------------------------------------------------------------------------

/// Runs `case.source` on the unoptimized engine over a `BufferHost` —
/// exactly finterp's execution, error mapping included — and returns
/// (stdout, stderr, exit code). `set_no_ffi(true)` makes DL-OPEN/DL-SYM/
/// FFI-CALL raise the backend's ffi error instead of attempting a real
/// foreign call, which is the only place the reference must be told which
/// backend it is standing in for.
fn reference(case: &Case) -> (Vec<u8>, Vec<u8>, i32) {
    let mut fe = Frontend::new(true);
    let program = fe
        .compile_source(case.source, case.name)
        .expect("reference compile");
    let mut engine = Engine::with_io(
        &program,
        Box::new(BufferHost::with_stdin(case.stdin.as_bytes().to_vec())),
    );
    engine.set_no_ffi(true);
    let result = engine.run();
    let host = engine
        .io
        .as_any()
        .downcast_ref::<BufferHost>()
        .expect("engine keeps the BufferHost");
    let stdout = host.stdout.clone();
    let mut stderr = Vec::new();
    let code = match result {
        Ok(()) => 0,
        Err(RunError::Exit(code)) => code,
        Err(err) => {
            stderr.extend_from_slice(format!("runtime error: {}\n", err.message()).as_bytes());
            1
        }
    };
    (stdout, stderr, code)
}

// ---------------------------------------------------------------------------
// wasm runtimes, when present
// ---------------------------------------------------------------------------

/// Probes for an external tool the cheap way: `tool --version` succeeding.
/// Only node and wasmtime are ever probed, and each miss degrades the
/// matching tier to a skip note, never a failure.
fn tool_available(tool: &str) -> bool {
    Command::new(tool)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

/// A minimal JS string literal escaper for the stdin config line. The test
/// stdins are plain ASCII, but escaping anyway keeps the runner honest if
/// anyone ever adds a case with quotes, backslashes, or control bytes.
fn js_string_literal(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Writes the bundle to `out.js` and runs it under `node`. The bundle's
/// shim never touches process.stdin — KEY is served from
/// `globalThis.__fwasm.stdin` — so a case with input gets a config line
/// prepended instead of relying on a pipe the module would never drain
/// (which would hang `wait_with_output` on any stdin larger than a pipe
/// buffer).
fn run_node(dir: &Path, bundle: &[u8], stdin: &str) -> Output {
    let path = dir.join("out.js");
    let contents = if stdin.is_empty() {
        bundle.to_vec()
    } else {
        let mut contents = format!(
            "globalThis.__fwasm = {{ stdin: {} }};\n",
            js_string_literal(stdin)
        )
        .into_bytes();
        contents.extend_from_slice(bundle);
        contents
    };
    fs::write(&path, contents).expect("writing out.js");
    let mut child = Command::new("node")
        .arg(&path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawning node");
    {
        // Tiny stdins only; the shim reads none of it, so the pipe is
        // discarded when proc_exit tears the process down.
        let mut pipe = child.stdin.take().expect("node stdin pipe");
        let _ = pipe.write_all(stdin.as_bytes());
    }
    child.wait_with_output().expect("node ran to completion")
}

/// Runs the module under `wasmtime run`. Unlike the shim, wasmtime's fd 0
/// is the process's real stdin, so the case stdin is piped straight in.
fn run_wasmtime(dir: &Path, module: &[u8], stdin: &str) -> Output {
    let path = dir.join("prog.wasm");
    fs::write(&path, module).expect("writing prog.wasm");
    let mut child = Command::new("wasmtime")
        .arg("run")
        .arg(&path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawning wasmtime");
    {
        let mut pipe = child.stdin.take().expect("wasmtime stdin pipe");
        let _ = pipe.write_all(stdin.as_bytes());
    }
    child
        .wait_with_output()
        .expect("wasmtime ran to completion")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fwasm-e2e-{tag}"));
    fs::create_dir_all(&dir).expect("creating temp dir");
    dir
}

/// Diffs one run's stdout/stderr/exit code against the engine's reference
/// behavior, with the case and tier name in every message so a failure in
/// a 50-invocation sweep still names its program.
fn diff_against_reference(case: &Case, label: &str, output: Output) {
    let (want_out, want_err, want_code) = reference(case);
    assert_eq!(
        output.stdout,
        want_out,
        "{label}/{}: stdout differs\n  got:  {:?}\n  want: {:?}",
        case.name,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&want_out),
    );
    assert_eq!(
        output.stderr,
        want_err,
        "{label}/{}: stderr differs\n  got:  {:?}\n  want: {:?}",
        case.name,
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&want_err),
    );
    assert_eq!(
        output.status.code(),
        Some(want_code),
        "{label}/{}: exit code differs (nonzero output above)",
        case.name,
    );
}

/// One case's node-tier differential: the module through the structural
/// checks, then the bundle under `node`, both diffed against the engine.
fn check_case_node(case: &Case, opt: bool, label: &str) {
    let module = compile_wasm(case.source, case.name, opt).expect("compile_wasm");
    structural_check(&module);
    let bundle = compile_browser(case.source, case.name, opt).expect("compile_browser");
    let dir = temp_dir(&format!("{}-{}", case.name, label));
    let output = run_node(&dir, bundle.as_bytes(), case.stdin);
    diff_against_reference(case, label, output);
}

/// One case's wasmtime-tier differential: the raw .wasm under a real
/// preview-1 host. The module goes through the same structural checks
/// first — a runtime that rejects the module should fail with the
/// structural reason, not just "wasmtime errored".
fn check_case_wasmtime(case: &Case) {
    let module = compile_wasm(case.source, case.name, true).expect("compile_wasm");
    structural_check(&module);
    let dir = temp_dir(&format!("{}-wasmtime", case.name));
    let output = run_wasmtime(&dir, &module, case.stdin);
    diff_against_reference(case, "wasmtime", output);
}

// ---------------------------------------------------------------------------
// structural checks (always run, even with no wasm runtime around)
// ---------------------------------------------------------------------------

/// First byte past both stack regions: the scratch, iovec and message blob
/// all live at or above this address, and program data lives at 0 — a data
/// segment anywhere else (or stretching past the fixed 16408 pages) means
/// the module is corrupt, whatever a runtime would say.
const HIGH_SCRATCH: i64 = (1 << 30) + (1 << 20);

/// Fixed memory this backend declares: min == max == 16408 pages.
const PAGES: u64 = 16_408;

fn read_uleb(bytes: &[u8], i: &mut usize) -> u64 {
    let mut result = 0u64;
    let mut shift = 0;
    loop {
        let byte = bytes[*i];
        *i += 1;
        result |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            return result;
        }
        shift += 7;
    }
}

fn read_sleb(bytes: &[u8], i: &mut usize) -> i64 {
    let mut result = 0i64;
    let mut shift = 0;
    loop {
        let byte = bytes[*i];
        *i += 1;
        result |= ((byte & 0x7f) as i64) << shift;
        shift += 7;
        if byte & 0x80 == 0 {
            if shift < 64 && byte & 0x40 != 0 {
                result |= -1i64 << shift;
            }
            return result;
        }
    }
}

/// Reads a length-prefixed name (the import/export encoding).
fn read_name(bytes: &[u8], i: &mut usize) -> String {
    let len = read_uleb(bytes, i) as usize;
    let name = String::from_utf8_lossy(&bytes[*i..*i + len]).into_owned();
    *i += len;
    name
}

/// Decodes one code body, asserting every br/br_if depth is inside the
/// labels open at that point and the structured constructs balance to -1
/// before the function's own final `end`. A real type-checking validator
/// is out of scope for a test helper; V8 (via the node tier) provides that
/// when available. The decoder only knows the opcodes this backend emits,
/// so an unknown byte is a loud tripwire, not a skip.
fn check_body_labels(body: &[u8]) {
    let mut i = 0usize;
    let groups = read_uleb(body, &mut i) as usize;
    for _ in 0..groups {
        read_uleb(body, &mut i); // local count
        i += 1; // valtype
    }
    let mut depth: i64 = 0;
    while i < body.len() {
        let op = body[i];
        i += 1;
        match op {
            0x02 | 0x03 | 0x04 => {
                // block / loop / if, each with a single blocktype byte.
                depth += 1;
                i += 1;
            }
            0x05 => {}          // else: closes the if's label and opens another
            0x0b => depth -= 1, // end
            0x0c | 0x0d => {
                // br / br_if: the depth must index an open label.
                let d = read_uleb(body, &mut i);
                assert!(
                    d < depth as u64,
                    "br depth {d} exceeds the {depth} open labels"
                );
            }
            0x0f | 0x1a => {} // return / drop
            0x10 | 0x20 | 0x21 | 0x22 | 0x23 | 0x24 => {
                read_uleb(body, &mut i); // call / local / global index
            }
            0x28 | 0x29 | 0x31 | 0x36 | 0x37 | 0x3a => {
                read_uleb(body, &mut i); // align
                read_uleb(body, &mut i); // offset
            }
            0x41 | 0x42 => {
                read_sleb(body, &mut i); // i32.const / i64.const
            }
            // Everything else this backend emits is a pure stack op with
            // no immediates: comparisons, eqz, arithmetic, wrap/extend.
            0x45 | 0x48 | 0x4a | 0x4c | 0x50 | 0x51 | 0x53 | 0x55 | 0x56 | 0x57 | 0x59 | 0x6a
            | 0x6b | 0x71 | 0x72 | 0x7c | 0x7d | 0x7e | 0x7f | 0x80 | 0x81 | 0x82 | 0x83 | 0x84
            | 0x85 | 0x86 | 0x88 | 0xa7 | 0xad => {}
            other => panic!(
                "structural decoder: unknown opcode {other:#04x} at byte {}",
                i - 1
            ),
        }
    }
    // The body's last byte is the function-level `end`, which closes the
    // implicit function block this counter never counted as open.
    assert_eq!(depth, -1, "labels did not balance before the function end");
}

/// Walks the whole module: header, section order, the WASI import surface,
/// the fixed memory, five mutable machine-state globals, `_start` + memory
/// exports, function/code count agreement, label balance per body, and
/// data segments confined to [0, data) and the high scratch page.
fn structural_check(module: &[u8]) {
    assert_eq!(&module[0..4], b"\0asm", "wasm magic");
    assert_eq!(&module[4..8], &[1, 0, 0, 0], "wasm version");

    // Split the module into (id, body) sections.
    let mut sections: Vec<(u8, &[u8])> = Vec::new();
    let mut i = 8usize;
    while i < module.len() {
        let id = module[i];
        i += 1;
        let size = read_uleb(module, &mut i) as usize;
        assert!(i + size <= module.len(), "section {id} overruns the module");
        sections.push((id, &module[i..i + size]));
        i += size;
    }
    assert_eq!(i, module.len(), "trailing bytes after the last section");
    let ids: Vec<u8> = sections.iter().map(|(id, _)| *id).collect();
    assert_eq!(
        ids,
        vec![1, 2, 3, 5, 6, 7, 10, 11],
        "unexpected section set/order"
    );

    let section = |id: u8| -> &[u8] {
        sections
            .iter()
            .find(|(sid, _)| *sid == id)
            .unwrap_or_else(|| panic!("section {id} missing"))
            .1
    };

    // Type section: the backend's fixed ten signatures.
    let mut i = 0usize;
    assert_eq!(read_uleb(section(1), &mut i), 10, "type count");

    // Import section: the five preview-1 functions, in declaration order —
    // the order *is* the function index space 0..4 the codegen calls.
    let imports = section(2);
    let mut i = 0usize;
    assert_eq!(read_uleb(imports, &mut i), 5, "import count");
    let mut names = Vec::new();
    for _ in 0..5 {
        let module_name = read_name(imports, &mut i);
        names.push(read_name(imports, &mut i));
        assert_eq!(imports[i], 0x00, "import kind must be function");
        i += 1;
        read_uleb(imports, &mut i); // type index
        assert_eq!(module_name, "wasi_snapshot_preview1");
    }
    assert_eq!(
        names,
        ["fd_write", "fd_read", "path_open", "fd_close", "proc_exit"]
    );

    // Function + code sections must declare the same local functions.
    let funcs = section(3);
    let mut i = 0usize;
    let fn_count = read_uleb(funcs, &mut i) as usize;
    for _ in 0..fn_count {
        read_uleb(funcs, &mut i); // one type index per local function
    }
    assert_eq!(
        i,
        funcs.len(),
        "function section is a bare type-index vector"
    );
    let code = section(10);
    let mut i = 0usize;
    let body_count = read_uleb(code, &mut i) as usize;
    assert_eq!(
        fn_count, body_count,
        "function/code section counts disagree"
    );
    // 7 runtime helpers + at least one word + _start.
    assert!(
        fn_count >= 9,
        "expected the helper set plus words plus _start"
    );
    let mut bodies = Vec::new();
    for _ in 0..body_count {
        let size = read_uleb(code, &mut i) as usize;
        bodies.push(&code[i..i + size]);
        i += size;
    }
    assert_eq!(i, code.len(), "trailing bytes in the code section");
    for body in &bodies {
        check_body_labels(body);
    }

    // Memory: exactly one, fixed min == max — nothing ever grows it.
    let memory = section(5);
    let mut i = 0usize;
    assert_eq!(read_uleb(memory, &mut i), 1, "memory count");
    assert_eq!(memory[i], 0x01, "limits flag: min and max present");
    i += 1;
    assert_eq!(read_uleb(memory, &mut i), PAGES, "memory min");
    assert_eq!(read_uleb(memory, &mut i), PAGES, "memory max");

    // Globals: five, all mutable — sp, rp, depth as i32; ram_len, here as
    // i64. Mutability is load-bearing: the whole machine state lives in
    // these, and a read-only global would make every word body invalid.
    let globals = section(6);
    let mut i = 0usize;
    assert_eq!(read_uleb(globals, &mut i), 5, "global count");
    for (index, want_type) in [0x7f, 0x7f, 0x7f, 0x7e, 0x7e].iter().enumerate() {
        assert_eq!(globals[i], *want_type, "global {index} valtype");
        i += 1;
        assert_eq!(globals[i], 0x01, "global {index} must be mutable");
        i += 1;
        let is_i64 = *want_type == 0x7e;
        assert_eq!(
            globals[i],
            if is_i64 { 0x42 } else { 0x41 },
            "init const opcode"
        );
        i += 1;
        read_sleb(globals, &mut i); // the init value
        assert_eq!(globals[i], 0x0b, "init expr end");
        i += 1;
    }
    assert_eq!(i, globals.len(), "trailing bytes in the global section");

    // Exports: _start (what a WASI host invokes) and memory (for the
    // browser shim's iovec reads).
    let exports = section(7);
    let mut i = 0usize;
    assert_eq!(read_uleb(exports, &mut i), 2, "export count");
    let start = read_name(exports, &mut i);
    assert_eq!(exports[i], 0x00, "_start must be a function export");
    i += 1;
    read_uleb(exports, &mut i); // function index
    let mem = read_name(exports, &mut i);
    assert_eq!(exports[i], 0x02, "memory must be a memory export");
    i += 1;
    read_uleb(exports, &mut i); // memory index
    assert_eq!(i, exports.len(), "trailing bytes in the export section");
    assert_eq!((start.as_str(), mem.as_str()), ("_start", "memory"));

    // Data: the program's section at 0 (when it has one) plus the
    // error-message blob up in the scratch page, and nothing else.
    let data = section(11);
    let mut i = 0usize;
    let seg_count = read_uleb(data, &mut i) as usize;
    assert!((1..=2).contains(&seg_count), "data segments: {seg_count}");
    let mut saw_blob = false;
    for _ in 0..seg_count {
        assert_eq!(
            read_uleb(data, &mut i),
            0,
            "segment flags: active, memory 0"
        );
        assert_eq!(data[i], 0x41, "segment offset must be i32.const");
        i += 1;
        let offset = read_sleb(data, &mut i);
        assert_eq!(data[i], 0x0b, "offset expr end");
        i += 1;
        let len = read_uleb(data, &mut i) as usize;
        let bytes = &data[i..i + len];
        i += len;
        assert!(
            offset == 0 || offset >= HIGH_SCRATCH,
            "data segment at {offset} is neither program data (0) nor scratch (>= {HIGH_SCRATCH})"
        );
        assert!(
            offset + len as i64 <= (PAGES * 65_536) as i64,
            "segment past memory end"
        );
        if offset >= HIGH_SCRATCH {
            assert!(
                bytes.starts_with(b"runtime error: "),
                "the blob segment is the error text"
            );
            saw_blob = true;
        }
    }
    assert!(saw_blob, "the error-message blob segment is missing");
    assert_eq!(i, data.len(), "trailing bytes in the data section");
}

// ---------------------------------------------------------------------------
// the tiers
// ---------------------------------------------------------------------------

#[test]
fn modules_pass_structural_checks_with_and_without_the_optimizer() {
    for case in all_cases() {
        for opt in [true, false] {
            let module = compile_wasm(case.source, case.name, opt)
                .unwrap_or_else(|err| panic!("{}/opt={opt} must compile: {err}", case.name));
            structural_check(&module);
        }
    }
}

#[test]
fn node_output_matches_the_reference_engine_for_every_case() {
    if !tool_available("node") {
        eprintln!(
            "fwasm e2e: node not found on PATH; skipping wasm execution \
             (structural checks still ran in modules_pass_structural_checks)"
        );
        return;
    }
    for case in all_cases() {
        check_case_node(case, true, "opt");
    }
}

#[test]
fn node_output_matches_the_reference_engine_without_the_optimizer() {
    if !tool_available("node") {
        eprintln!("fwasm e2e: node not found on PATH; skipping the --no-opt execution tier");
        return;
    }
    // The optimizer is contractually transparent to observable behavior,
    // so the unopt lowering must produce the same bytes as the folded one.
    for case in all_cases() {
        check_case_node(case, false, "noopt");
    }
}

#[test]
fn wasmtime_output_matches_the_reference_engine_when_available() {
    if !tool_available("wasmtime") {
        eprintln!(
            "fwasm e2e: wasmtime not found on PATH; skipping raw .wasm \
             execution (structural checks still ran; the node tier covers \
             validation and execution through V8)"
        );
        return;
    }
    for case in all_cases() {
        check_case_wasmtime(case);
    }
}

// ---------------------------------------------------------------------------
// the CLI binary surface, through the real executable
// ---------------------------------------------------------------------------

fn run_binary(args: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fwasm"))
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("running the fwasm binary")
}

#[test]
fn cli_help_wasi_default_browser_split_and_no_opt_all_work() {
    let dir = temp_dir("cli");
    let source = dir.join("prog.f");
    fs::write(&source, ".\" hello\" CR").expect("writing prog.f");

    // --help exits 0 with the usage text.
    let out = run_binary(&[Path::new("--help")]);
    assert_eq!(out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out.stdout).contains("usage: fwasm"));

    // Default: prog.f -> prog.wasm, a structurally valid module.
    let out = run_binary(&[&source]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let default_wasm = dir.join("prog.wasm");
    structural_check(&fs::read(&default_wasm).expect("default prog.wasm"));

    // --no-opt keeps the module valid.
    let no_opt = dir.join("noopt.wasm");
    let out = run_binary(&[&source, Path::new("-o"), &no_opt, Path::new("--no-opt")]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    structural_check(&fs::read(&no_opt).expect("noopt.wasm"));

    // --target browser writes a self-contained bundle...
    let out = run_binary(&[&source, Path::new("--target"), Path::new("browser")]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bundle = fs::read_to_string(dir.join("prog.js")).expect("browser prog.js");
    assert!(bundle.contains("wasi_snapshot_preview1"));
    assert!(bundle.contains("atob(\""));

    // ...and --split writes the loader plus the .wasm side by side.
    let split_js = dir.join("split.js");
    let out = run_binary(&[
        &source,
        Path::new("--target"),
        Path::new("browser"),
        Path::new("--split"),
        Path::new("-o"),
        &split_js,
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let loader = fs::read_to_string(&split_js).expect("split loader");
    assert!(loader.contains("new URL(\"./split.wasm\", import.meta.url)"));
    structural_check(&fs::read(dir.join("split.wasm")).expect("split sidecar wasm"));
}

#[test]
fn cli_compiled_bundle_runs_identically_under_node() {
    if !tool_available("node") {
        eprintln!("fwasm e2e: node not found on PATH; skipping the CLI-driven run");
        return;
    }
    // The literal contract sentence: `node out.js` on the artifact the CLI
    // writes must reproduce the reference interpreter's output.
    let dir = temp_dir("cli-run");
    let source = dir.join("fib.f");
    fs::write(
        &source,
        ": FIB DUP 2 < IF DROP 1 ELSE DUP 1 - RECURSE SWAP 2 - RECURSE + THEN ; 15 FIB . CR",
    )
    .expect("writing fib.f");
    let out = run_binary(&[&source, Path::new("-o"), &dir.join("out.js")]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let node_out = Command::new("node")
        .arg(dir.join("out.js"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("node out.js");
    let (want_out, want_err, want_code) =
        reference(REQUIRED.iter().find(|c| c.name == "fib15").unwrap());
    assert_eq!(node_out.stdout, want_out);
    assert_eq!(node_out.stderr, want_err);
    assert_eq!(node_out.status.code(), Some(want_code));
}

#[test]
fn cli_reports_compile_errors_with_the_contract_prefix() {
    let dir = temp_dir("cli-error");
    let source = dir.join("bad.f");
    fs::write(&source, ": broken").expect("writing bad.f");
    let out = run_binary(&[&source]);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    // The CLI prints the path exactly as given (absolute here), so the
    // contract check is the prefix plus the file:line:col the CompileError
    // Display carries.
    assert!(stderr.contains("compile error: "), "{stderr}");
    assert!(stderr.contains("bad.f:1:1:"), "{stderr}");
    assert!(stderr.contains("missing ;"), "{stderr}");
}
