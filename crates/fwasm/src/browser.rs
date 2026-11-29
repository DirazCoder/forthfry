//! The `--target browser` output: one self-contained `.js` file embedding
//! the `.wasm` module as base64 plus a minimal WASI-preview-1 shim, modeled
//! on `bfwasm`'s `browser.rs` (same single-file/split split, same config
//! hooks) with the Forth backend's five-import surface. `node prog.js` must
//! print exactly what `finterp prog.f` prints (minus file I/O, which fails
//! cleanly with -1 instead of touching a filesystem that isn't there).
//!
//! ## Shim semantics
//!
//! - `fd_write`: fd 1 -> stdout, fd 2 -> stderr, anything else -> errno 8
//!   (EBADF), which the generated WRITE-FILE code turns into -1 — the same
//!   answer the engine's StdioHost gives for an unknown fd.
//! - `fd_read`: fd 0 serves bytes from the configured stdin
//!   (`globalThis.__fwasm = { stdin: "..." }`), nread 0 at EOF, so KEY
//!   pushes -1; fd != 0 -> errno 8.
//! - `path_open`: always errno 8 — no filesystem in a browser shim, so
//!   OPEN-FILE pushes -1.
//! - `fd_close`: always 0; CLOSE-FILE has no observable result.
//! - `proc_exit`: flush and terminate — `process.exit(code)` on Node, a
//!   caught sentinel on browsers (output collected, then printed, with the
//!   code left in `globalThis.__fwasmExitCode`).
//!
//! ## Node writes are `fs.writeSync`
//!
//! `process.stdout.write` is asynchronous on a pipe, and `proc_exit` calls
//! `process.exit`, which would truncate pending pipe writes — the classic
//! way CLI tools lose their last output chunk under test harnesses.
//! `fs.writeSync(1, ...)` / `fs.writeSync(2, ...)` are synchronous
//! everywhere, byte-exact, and immune to that truncation (the same choice
//! brainfry's `bfjs` makes).

const RUNTIME: &str = r#"
const config = globalThis.__fwasm || {};
const stdinBytes = typeof config.stdin === "string"
  ? new TextEncoder().encode(config.stdin)
  : config.stdin instanceof Uint8Array ? config.stdin : new Uint8Array();
const onStdout = typeof config.onStdout === "function" ? config.onStdout : null;
const onStderr = typeof config.onStderr === "function" ? config.onStderr : null;
const isNode = typeof process === "object" && process !== null &&
               process.versions != null && typeof process.versions.node === "string";
let fs = null;                          // lazy: only Node reaches it
const stdout = [];                      // browser-only sinks
const stderr = [];
let inputOffset = 0;
let exitCode = 0;
let memory = null;                      // set by runModule once instantiated
const exitSignal = {};

function writeOut(fd, pointer, length) {
  if (length <= 0) return;
  const chunk = new Uint8Array(memory.buffer, pointer, length).slice();
  const hook = fd === 1 ? onStdout : onStderr;
  if (hook) {
    hook(chunk);
    return;
  }
  if (isNode) {
    if (fs === null) fs = require("fs");
    fs.writeSync(fd, chunk);            // synchronous: process.exit can't truncate it
  } else {
    const sink = fd === 1 ? stdout : stderr;
    for (const byte of chunk) sink.push(byte);
  }
}

const wasi = {
  fd_write(fd, iovs, iovsLen, nwritten) {
    if (fd !== 1 && fd !== 2) return 8;
    const view = new DataView(memory.buffer);
    let total = 0;
    for (let i = 0; i < iovsLen; i++) {
      const base = iovs + i * 8;
      const pointer = view.getUint32(base, true);
      const length = view.getUint32(base + 4, true);
      writeOut(fd, pointer, length);
      total += length;
    }
    view.setUint32(nwritten, total, true);
    return 0;
  },
  fd_read(fd, iovs, iovsLen, nread) {
    if (fd !== 0) return 8;
    const view = new DataView(memory.buffer);
    let bytesRead = 0;
    for (let i = 0; i < iovsLen; i++) {
      const base = iovs + i * 8;
      const pointer = view.getUint32(base, true);
      const length = view.getUint32(base + 4, true);
      const count = Math.min(length, stdinBytes.length - inputOffset);
      if (count > 0) {
        new Uint8Array(memory.buffer, pointer, count)
          .set(stdinBytes.subarray(inputOffset, inputOffset + count));
        inputOffset += count;
        bytesRead += count;
      }
      if (count < length) break;       // short iovec = EOF
    }
    view.setUint32(nread, bytesRead, true);
    return 0;
  },
  path_open() {
    return 8;                          // no filesystem in the shim: OPEN-FILE -> -1
  },
  fd_close() {
    return 0;
  },
  proc_exit(code) {
    exitCode = code;
    if (isNode) {
      process.exit(code);              // writes were synchronous, nothing to flush
    }
    throw exitSignal;                  // browser: unwind to the collector below
  }
};

function toConsoleText(bytes) {
  let text = "";
  for (const byte of bytes) text += String.fromCharCode(byte);
  return text;
}

function finish() {
  globalThis.__fwasmExitCode = exitCode;
  if (isNode) process.exitCode = exitCode;
  if (!isNode) {
    if (!onStdout && stdout.length > 0) console.log(toConsoleText(stdout));
    if (!onStderr && stderr.length > 0) console.error(toConsoleText(stderr).replace(/\n$/, ""));
  }
}

function runModule(wasmBytes) {
  // Synchronous compile + instantiate: the module is small (the 1 GiB
  // memory is reserved address space, not emitted bytes) and sync keeps
  // output ordering deterministic under `node prog.js`.
  const instance = new WebAssembly.Instance(
    new WebAssembly.Module(wasmBytes),
    { wasi_snapshot_preview1: wasi });
  memory = instance.exports.memory;
  try {
    instance.exports._start();
  } catch (error) {
    if (error !== exitSignal) {
      console.error(String(error));
      exitCode = 134;
    }
  }
  finish();
}
"#;

const SINGLE_TEMPLATE: &str = r#"(function () {
"use strict";
const wasmBytes = Uint8Array.from(atob("__FW_WASM_BASE64__"), c => c.charCodeAt(0));
__FW_WASI_RUNTIME__
runModule(wasmBytes);
})();
"#;

const SPLIT_TEMPLATE: &str = r#"const wasmUrl = new URL("./__FW_WASM_FILENAME__", import.meta.url);
__FW_WASI_RUNTIME__
(async () => {
  const response = await fetch(wasmUrl);
  runModule(new Uint8Array(await response.arrayBuffer()));
})();
"#;

/// Builds the self-contained bundle: wasm bytes inlined as base64, the WASI
/// shim, and the synchronous run.
pub fn compile(module: &[u8]) -> String {
    SINGLE_TEMPLATE
        .replace("__FW_WASI_RUNTIME__", RUNTIME)
        .replace("__FW_WASM_BASE64__", &base64_encode(module))
}

/// Builds the split loader for `--split`: a browser-oriented ES module that
/// fetches the `.wasm` written next to it. (The single-file bundle is the
/// one that runs under plain `node`.)
pub fn compile_split(wasm_filename: &str) -> String {
    SPLIT_TEMPLATE
        .replace("__FW_WASI_RUNTIME__", RUNTIME)
        .replace("__FW_WASM_FILENAME__", &encode_url_component(wasm_filename))
}

fn encode_url_component(value: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                encoded.push(byte as char);
            }
            _ => {
                encoded.push('%');
                encoded.push(HEX[(byte >> 4) as usize] as char);
                encoded.push(HEX[(byte & 0x0F) as usize] as char);
            }
        }
    }
    encoded
}

fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);

    for chunk in bytes.chunks(3) {
        let first = chunk[0];
        let second = chunk.get(1).copied().unwrap_or(0);
        let third = chunk.get(2).copied().unwrap_or(0);

        encoded.push(ALPHABET[(first >> 2) as usize] as char);
        encoded.push(ALPHABET[(((first & 0b11) << 4) | (second >> 4)) as usize] as char);

        match chunk.len() {
            1 => encoded.push_str("=="),
            2 => {
                encoded.push(ALPHABET[((second & 0b1111) << 2) as usize] as char);
                encoded.push('=');
            }
            _ => {
                encoded.push(ALPHABET[(((second & 0b1111) << 2) | (third >> 6)) as usize] as char);
                encoded.push(ALPHABET[(third & 0b111111) as usize] as char);
            }
        }
    }

    encoded
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_encodes_each_chunk_length_and_empty_input() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
    }

    #[test]
    fn browser_source_embeds_the_module_and_the_full_wasi_shim() {
        let source = compile(b"\0asm");
        assert!(source.contains("atob(\"AGFzbQ==\")"));
        assert!(source.contains("wasi_snapshot_preview1"));
        for word in ["fd_write", "fd_read", "path_open", "fd_close", "proc_exit"] {
            assert!(source.contains(word), "shim is missing {word}");
        }
        // The Forth-specific shim behaviors.
        assert!(source.contains("path_open() {\n    return 8"));
        assert!(source.contains("fs.writeSync(fd, chunk)"));
        assert!(source.contains("globalThis.__fwasmExitCode = exitCode"));
        assert!(source.contains("runModule(wasmBytes)"));
        assert!(!source.contains("fetch("));
    }

    #[test]
    fn split_loader_fetches_a_relative_module() {
        let source = compile_split("program.wasm");
        assert!(source.contains("new URL(\"./program.wasm\", import.meta.url)"));
        assert!(source.contains("await fetch(wasmUrl)"));
        assert!(source.contains("wasi_snapshot_preview1"));
        assert!(source.contains("fd_write"));
    }

    #[test]
    fn split_loader_url_encodes_non_path_filename_characters() {
        assert_eq!(encode_url_component("a-_.~"), "a-_.~");
        assert_eq!(encode_url_component("my app#?.wasm"), "my%20app%23%3F.wasm");
    }
}
