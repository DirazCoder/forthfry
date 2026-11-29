//! `fnative` — compile Forth programs into **standalone executables**.
//!
//! The generated binary embeds everything the program needs at runtime:
//!
//! - a small **container** of hand-emitted machine code (`container/`):
//!   `_start`, the 19 runtime helpers the JIT's GOT points at (with the
//!   engine's exact buffering, fd-table and error semantics), and the
//!   exit paths,
//! - the program itself, JIT-compiled through `fjit::codegen` (the same
//!   encoder `fjit` uses in-process),
//! - the data section (copied into RAM at startup),
//! - static state (the runtime state, 64 KiB output/error funnels, the
//!   fd table) in a writable segment.
//!
//! Three container object formats, two architectures, two calling
//! conventions:
//!
//! | target | object | imports |
//! |---|---|---|
//! | Linux x86-64 | ET_EXEC ELF64, dynamic | write/read/open/close/mmap/exit/dlopen/dlsym (libc.so.6 + libdl.so.2 for older glibc) |
//! | Linux aarch64 | ET_EXEC ELF64, dynamic | same |
//! | macOS x86_64 | PIE Mach-O 64 | write/read/open/close/mmap/exit/dlopen/dlsym (libSystem) |
//! | macOS aarch64 | PIE Mach-O 64 + ad-hoc signature | same |
//! | Windows x86-64 | PE32+ | GetStdHandle/WriteFile/ReadFile/CreateFileA/CloseHandle/VirtualAlloc/ExitProcess/LoadLibraryA/GetProcAddress (kernel32) |
//! | Windows aarch64 | PE32+ | same |
//!
//! RAM is an anonymous 1 GiB reservation (Windows: VirtualAlloc reserve +
//! commit); the return-stack mapping carries helper-frame slack below the
//! Forth-visible base, exactly like `fjit::run`.

pub mod asm;
pub mod container;
pub mod elf;
pub mod macho;
pub mod pe;

use forth_core::errors::CompileError;
use forth_core::Program;

/// Everything the backends need to know about the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target {
    pub os: container::Os,
    pub arch: container::Arch,
}

impl Target {
    /// The host running `fnative` (the default target).
    pub fn host() -> Target {
        Target {
            os: container::Os::host(),
            arch: container::Arch::host(),
        }
    }

    /// Parse `linux-x86_64`-style target names.
    pub fn parse(s: &str) -> Option<Target> {
        let (os, arch) = s.split_once('-')?;
        let os = match os {
            "linux" => container::Os::Linux,
            "macos" => container::Os::Macos,
            "windows" => container::Os::Windows,
            _ => return None,
        };
        let arch = match arch {
            "x86_64" => container::Arch::X86_64,
            "aarch64" => container::Arch::Aarch64,
            _ => return None,
        };
        Some(Target { os, arch })
    }

    /// The file name extension the executable gets on this target.
    pub fn exe_ext(&self) -> &'static str {
        match self.os {
            container::Os::Windows => ".exe",
            _ => "",
        }
    }
}

impl std::fmt::Display for Target {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let os = match self.os {
            container::Os::Linux => "linux",
            container::Os::Macos => "macos",
            container::Os::Windows => "windows",
        };
        let arch = match self.arch {
            container::Arch::X86_64 => "x86_64",
            container::Arch::Aarch64 => "aarch64",
        };
        write!(f, "{os}-{arch}")
    }
}

/// Compile `source` and link it into a standalone executable image for
/// `target`. Returns the raw bytes of the executable file (write them out
/// and mark them executable).
pub fn compile_native_source(
    source: &str,
    filename: &str,
    target: Target,
    opt: bool,
) -> Result<Vec<u8>, CompileError> {
    let mut fe = forth_core::Frontend::new(true);
    let mut program = fe.compile_source(source, filename)?;
    if opt {
        forth_core::optimize::optimize_program(&mut program);
    }
    Ok(compile_native(&program, target))
}

/// Link a compiled `Program` into a standalone executable image.
pub fn compile_native(program: &Program, target: Target) -> Vec<u8> {
    let plan = container::build(program, target);
    match target.os {
        container::Os::Linux => elf::link(&plan),
        container::Os::Macos => macho::link(&plan),
        container::Os::Windows => pe::link(&plan),
    }
}