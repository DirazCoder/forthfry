//! `fwasm` — forthfry's WebAssembly backend.
//!
//! Same front end as every other backend in this workspace
//! (`forth_core::compile::Frontend` with the standard prelude), then the
//! shared IR optimizer, then a hand-encoded lowering (no `wat2wasm`, no
//! `wasm-bindgen`, no Emscripten — every byte goes through `encode.rs`)
//! to a standalone WASI preview 1 module: RAM + explicit stacks in one
//! fixed 16408-page linear memory, machine state in five globals, one
//! wasm function per Forth word, and runtime helpers that replicate the
//! reference interpreter's error texts byte for byte. The output runs
//! under any WASI-preview-1-capable runtime:
//!
//! ```text
//! fwasm program.f && wasmtime run program.wasm
//! ```
//!
//! `--target browser` swaps the WASI shell for a self-contained `.js`
//! bundle — the module bytes inlined as base64 plus a minimal preview-1
//! shim — runnable under plain `node` and in the browser:
//!
//! ```text
//! fwasm program.f --target browser && node program.js
//! ```
//!
//! The lowering contract (exact error texts, check order per
//! instruction, the memory map, the block-tower control-flow scheme)
//! lives in `codegen`'s module docs; the shim's contract in `browser`'s.
//! The semantics contract every backend shares lives in the workspace
//! `DESIGN.md`.

pub mod browser;
pub mod codegen;
pub mod encode;

use forth_core::compile::Frontend;

/// Compiles Forth source to a standalone WASI preview 1 `.wasm` module.
///
/// Runs the exact pipeline the CLI runs by default — `Frontend::new(true)`
/// (standard prelude), `compile_source`, then `optimize_program` when
/// `opt` is set (the optimizer is transparent to observable behavior) —
/// and lowers the resulting `Program` to module bytes.
pub fn compile_wasm(
    source: &str,
    filename: &str,
    opt: bool,
) -> Result<Vec<u8>, forth_core::CompileError> {
    let mut fe = Frontend::new(true);
    let mut program = fe.compile_source(source, filename)?;
    if opt {
        forth_core::optimize::optimize_program(&mut program);
    }
    Ok(codegen::compile_program(&program))
}

/// Compiles Forth source to the self-contained browser `.js` bundle: the
/// WASI module from [`compile_wasm`] embedded as base64 plus the minimal
/// shim. `node out.js` produces the reference interpreter's output for
/// every non-file-IO program; file IO fails cleanly with `-1` (the shim
/// has no filesystem).
pub fn compile_browser(
    source: &str,
    filename: &str,
    opt: bool,
) -> Result<String, forth_core::CompileError> {
    let module = compile_wasm(source, filename, opt)?;
    Ok(browser::compile(&module))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_a_wasi_module_with_the_full_surface() {
        let module = compile_wasm("1 2 + . CR", "test.f", true).expect("compile_wasm");
        assert_eq!(&module[0..4], b"\0asm");
        assert_eq!(&module[4..8], &[1, 0, 0, 0]);
        // The five preview-1 imports plus the entry point must be in the
        // bytes — the names live in the import/export sections.
        let text = String::from_utf8_lossy(&module);
        for needle in [
            "wasi_snapshot_preview1",
            "fd_write",
            "fd_read",
            "path_open",
            "fd_close",
            "proc_exit",
            "_start",
        ] {
            assert!(text.contains(needle), "module is missing {needle}");
        }
    }

    #[test]
    fn optimizer_flag_changes_the_module_without_changing_validity() {
        // `1 2 +` folds to a single Push(3) under the optimizer, so the
        // optimized module must differ byte-wise while staying a module.
        let folded = compile_wasm("1 2 + . CR", "test.f", true).expect("opt compile");
        let raw = compile_wasm("1 2 + . CR", "test.f", false).expect("no-opt compile");
        assert_eq!(&folded[0..4], b"\0asm");
        assert_eq!(&raw[0..4], b"\0asm");
        assert_ne!(folded, raw);
    }

    #[test]
    fn propagates_front_end_errors() {
        let err = compile_wasm(": broken", "bad.f", true).expect_err("must fail");
        // CompileError's Display formats as file:line:col: text.
        assert!(format!("{err}").starts_with("bad.f:"), "{err}");
    }

    #[test]
    fn browser_bundle_embeds_the_module_and_shim() {
        let js = compile_browser(".\" hi\" CR", "test.f", true).expect("compile_browser");
        assert!(js.contains("atob("));
        assert!(js.contains("wasi_snapshot_preview1"));
        assert!(js.contains("runModule(wasmBytes)"));
        // The exact module must be embedded: compiling the same source
        // twice is deterministic, so its base64 shows up verbatim.
        let module = compile_wasm(".\" hi\" CR", "test.f", true).expect("compile_wasm");
        let encoded = crate::browser::compile(&module);
        assert_eq!(js, encoded);
    }
}
