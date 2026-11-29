# forthfry — semantics contract (v1)

This document is the **single source of truth** every backend implements.
It is deliberately executable-precise: identical stdout, stderr, and exit
code across `finterp`, `frun`, `fjit`, `fnative`, `fwasm`, and `f2c` for the
same program. Modeled on `DirazCoder/brainfry`.

## Runtime model (all backends)

- **Cells**: 64-bit, two's complement. All arithmetic **wraps**.
- **Booleans**: true = `-1`, false = `0`.
- **Division**: signed, truncating toward zero (C semantics). `MOD` sign
  follows the dividend. `DIV`/`MOD` by zero → runtime error.
- **Shifts**: `LSHIFT`/`RSHIFT` shift the count masked with `& 63`.
- **Data stack**: max **65536 cells** (512 KiB). Under/overflow → error.
- **Return stack**: max **65536 entries** (512 KiB); holds both return
  addresses and `>R` values. Under/overflow → error. Abusing it (e.g.
  `R> DROP ;`) is undefined behavior.
- **Memory**: byte-addressed, little-endian, unaligned access allowed.
  Valid range `[0, ram_len)`. `ram_len` starts at `max(1 MiB, data_len)`
  and grows **only** via `ALLOC` (bump allocator, 8-byte aligned), up to
  **1 GiB**. Addresses are signed cells; negative → out of bounds.
- **Strings/variables** live in the data section starting at address 0;
  addresses are plain offsets (address 0 is valid, unlike C).

### Exact runtime error messages (stderr, then `exit(1)`)

Each message is followed by a newline and printed as
`runtime error: <text>`:

| situation | text |
|---|---|
| data stack pop on empty | `data stack underflow` |
| data stack push past 65536 cells | `data stack overflow` |
| return stack pop on empty | `return stack underflow` |
| return stack push past 65536 entries | `return stack overflow` |
| division / modulo by zero | `division by zero` |
| `@ ! C@ C!` address outside `[0, ram_len)` | `memory access out of bounds (address N)` (N = signed decimal) |
| `ALLOC` past 1 GiB or negative n | `out of memory` |
| `R@` on empty return stack | `return stack underflow` |
| ffi ops on backends without ffi | `ffi is not supported on this backend` |

Success (end of main or `BYE`) exits `0`.

## Words and semantics

Core primitive words (each lowers to exactly one IR instruction):

```
+ - * / MOD AND OR XOR LSHIFT RSHIFT = < > 0=
DUP DROP SWAP OVER ROT >R R> R@
@ ! C@ C! EMIT KEY BYE
OPEN-FILE READ-FILE WRITE-FILE CLOSE-FILE ALLOC FREE DL-OPEN DL-SYM
```

- `EMIT` ( c -- ): writes `c & 0xFF` to stdout.
- `KEY` ( -- c ): reads one byte from stdin; `-1` on EOF.
- `OPEN-FILE` ( addr len mode -- fd ): mode 0=read, 1=write(create/truncate),
  2=read+write(create). fd 0/1/2 = stdin/stdout/stderr. `-1` on failure.
- `READ-FILE` ( fd addr len -- n ): n bytes read, 0=EOF, `-1` on failure.
- `WRITE-FILE` ( fd addr len -- n ): bytes written, `-1` on failure.
- `CLOSE-FILE` ( fd -- ).
- `ALLOC` ( n -- addr ): bump-allocates n bytes (aligned up to 8), grows
  ram_len; failure → `out of memory`.
- `FREE` ( addr -- ): no-op (bump allocator).
- `DL-OPEN` ( addr len -- handle ): dlopen/LoadLibraryA; 0 on failure.
- `DL-SYM` ( handle addr len -- fptr ): dlsym/GetProcAddress; 0 on failure.
- `BYE` ( -- ): exits with status 0 immediately.

Stack notation is `( before -- after )`, top of stack on the right.

### FFI

`FFI-CALL` is an **immediate** word: it parses the next token (must be an
integer 0..=8) and compiles `FfiCall(n)`. At runtime the stack holds
`( fnptr a1 ... an -- result )` — `a1` is the first C argument. Integer-only
System V AMD64 / Windows x64 / AAPCS64 calling conventions. Calling more
than 8 arguments is a compile error.

On `fwasm`, `DL-OPEN`/`DL-SYM`/`FFI-CALL` raise the ffi runtime error above.

### Compilation words

`: name ... ;` `IMMEDIATE` `VARIABLE` `CONSTANT` `CREATE` `ALLOT` `( ... )`
`S" ... "` `." ... "` `[` `]` `POSTPONE` `LITERAL` `HERE` `BRANCH,`
`0BRANCH,` `>RESOLVE` `<RESOLVE` `RECURSE` `EXIT` `FFI-CALL`

- `VARIABLE name` / `CREATE name`: define word pushing its data address
  (8 bytes zeroed for VARIABLE). Address assigned at compile time.
- `CONSTANT name`: consumes a compile-time literal (see below).
- `ALLOT`: consumes a compile-time literal n, reserves n bytes in the data
  section at the most recent `CREATE`/`VARIABLE` pointer.
- `S" ... "`: appends the string to the data section; compiles
  `Push(addr) Push(len)`. At top level interpret-mode it pushes the pair on
  the (meta) stack instead.
- `." ... "`: like `S"` followed by a call to `TYPE`.
- `[ ... ]`: switches to compile-time interpretation (`LITERAL` consumes
  from it), `]` returns to compilation.
- `LITERAL` ( n -- ) at compile time: pops n, compiles `Push(n)`.
- `HERE` ( -- n ) at compile time: pushes the current IR position.
- `BRANCH,` / `0BRANCH,` ( -- slot ): append an unconditional/conditional
  (branch when top of stack == 0) branch placeholder, push its slot index.
- `>RESOLVE` ( slot -- ): patch the branch at `slot` to target the current
  IR position. `<RESOLVE` ( slot dest -- ): patch to target `dest`.
- `RECURSE`: compile a call to the word currently being defined.
- `EXIT`: compile a `Ret`.
- Immediate words are stored as token lists and re-interpreted at each use
  during compilation; inside them, normal words **execute** on the
  compile-time stack while `POSTPONE <name>` appends `<name>`'s compilation
  semantics to the definition under construction. This is what lets the
  whole control-flow layer live in `prelude.f` in Forth itself.
- The **top level** of a file compiles into an implicit word `(main)`
  (so `DO ... LOOP` etc. work at top level). Defining words may also appear
  there: a literal immediately before `CONSTANT`/`ALLOT` is consumed at
  compile time and its `Push` removed from `(main)`.
- Dictionary lookup is case-insensitive; redefinition shadows.

## IR

```rust,ignore
enum Inst {
    Push(i64), Dup, Drop, Swap, Over, Rot, ToR, FromR, FetchR,
    Add, Sub, Mul, Div, Mod, And, Or, Xor, Shl, Shr, Eq, Lt, Gt, ZeroEq,
    Load64, Store64, Load8, Store8,
    Call(WordId), Ret, Branch(i32), ZeroBranch(i32), // target = pc + 1 + offset
    Emit, Key, Bye,
    OpenFile, ReadFile, WriteFile, CloseFile, Alloc, Free,
    DlOpen, DlSym, FfiCall(u16),
}
```

`finterp` runs this unoptimized (ground truth). `fc` writes it (optimized)
to `.fbc`. `fjit`/`fnative` compile it to x86-64/aarch64 machine code.
`fwasm` lowers it 1:1 to WebAssembly with explicit checks. `f2c` emits C99.

### Optimizer (`fc`, `fjit`, `fnative`, `fwasm` run it; `finterp`/`fdbg` do not)

Constant folding (`3 4 +` → `Push(7)`; Div/Mod folded only when the
divisor literal is non-zero), `DUP DROP`/`SWAP SWAP`→nop, `Push(x) DROP`→nop,
`Push(a) Dup` → `Push(a) Push(a)`, constant-condition branch resolution,
dead-code elimination (reachability from pc 0 through Branch/ZeroBranch/
Call/Ret), and jump-offset recalculation. Must be transparent to observable
behavior.

`fdbg` steps the unoptimized Forth IR and maps the current instruction back
to its source token and line/column. It supports breakpoints by word and
instruction index, stack and RAM inspection, and instruction rewind. Rewind
is blocked across I/O, FFI, and process-exit instructions because those
external side effects cannot be undone.

## Backend-specific layout facts

- **fjit** (host exec): x86-64: `r15` = data stack pointer, `r13` = RAM
  base, `r14` = ram_len, `r12` = runtime struct; aarch64: `x28`, `x27`,
  `x26`, `x25`. Hardware RSP/SP = return stack. Explicit bounds checks per
  push/pop/memory op (exact error messages). Code emitted into `mmap`
  RX pages after writing RW.
- **fnative**: same register budget as fjit; standalone ET_EXEC ELF64
  (dynamic: imports write/read/open/close/mmap/exit/dlopen/dlsym +
  libdl.so.2 needed entry for older glibc), PIE Mach-O 64 (libSystem
  imports + ad-hoc code signature), PE32+ (kernel32 imports). RAM is an
  anonymous 1 GiB reservation (Windows: reserve 1 GiB, commit on demand).
- **fwasm**: linear memory layout: `[0, 2^30)` RAM, `[2^30, 2^30+512KiB)`
  return stack, `[2^30+512KiB, 2^30+1MiB)` data stack; memory declared
  with fixed min = max = 16408 pages; WASI preview 1 imports (`fd_read`,
  `fd_write`, `fd_close`, `path_open`, `proc_exit`). `--target browser`
  emits a self-contained `.js` bundle.
- **f2c**: C99, POSIX I/O (`_open/_read/_write/_close` + `_setmode`
  binary on Windows), 64 KiB-cell static stacks, data section in a static
  array copied into a malloc'd RAM that reallocs on `ALLOC`.

## Toolchain layout

```
forth-core  front end (lexer, dictionary, immediate evaluator, IR,
            optimizer, interpreter engine, prelude.f, .fbc bytecode)
finterp     reference interpreter (unoptimized) + REPL
fvm         `fc` (compile .f -> .fbc) and `frun` (run .fbc)
fjit        in-memory JIT (x86-64 + aarch64) — also the encoder lib for fnative
fnative     standalone executables: linux/macos/windows × x86_64/aarch64
fwasm       WASI .wasm + browser .js bundle
f2c         C99 transpiler
fdbg        time-traveling debugger (token-level, unoptimized)
dtests      differential test harness (cargo test) + corpus
```
