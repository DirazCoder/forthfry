//! Host I/O abstraction. The engine owns the RAM and does all bounds
//! checking; the host only sees real buffers, so the differential harness
//! can capture output in-process while the CLIs use real stdio and files.

use std::io::{Read, Write};

pub trait HostIo {
    /// Write one byte to stdout.
    fn emit(&mut self, byte: u8);
    /// Read one byte from stdin; -1 on EOF.
    fn key(&mut self) -> i32;
    /// mode: 0=read, 1=write(create/truncate), 2=read+write(create).
    /// Returns fd or -1. fd 0/1/2 are the standard streams.
    fn open_file(&mut self, path: &str, mode: i64) -> i64;
    /// Read up to `buf.len()` bytes; returns count, 0=EOF, -1=error.
    fn read_file(&mut self, fd: i64, buf: &mut [u8]) -> i64;
    /// Write `buf`; returns count or -1.
    fn write_file(&mut self, fd: i64, buf: &[u8]) -> i64;
    fn close_file(&mut self, fd: i64);

    /// Downcast support (tests capture output through `BufferHost`).
    fn as_any(&mut self) -> &mut dyn std::any::Any;

    /// Flush any buffered output (REPL interactivity). The default is a
    /// no-op for hosts that don't buffer.
    fn flush(&mut self) {}
}

/// Real stdin/stdout/stderr and `std::fs` files.
pub struct StdioHost {
    files: Vec<Option<std::fs::File>>,
    out_buf: Vec<u8>,
    err_buf: Vec<u8>,
}

const OUT_CAP: usize = 1 << 16;

impl StdioHost {
    pub fn new() -> Self {
        StdioHost {
            // Slots 0-2 are the standard streams (never handed out).
            files: vec![None, None, None],
            out_buf: Vec::new(),
            err_buf: Vec::new(),
        }
    }

    fn file(&mut self, fd: i64) -> Option<&mut std::fs::File> {
        self.files.get_mut(fd.max(0) as usize).and_then(|f| f.as_mut())
    }

    fn flush_out(&mut self) {
        if !self.out_buf.is_empty() {
            let mut out = std::io::stdout();
            let _ = out.write_all(&self.out_buf);
            let _ = out.flush();
            self.out_buf.clear();
        }
    }

    fn flush_err(&mut self) {
        if !self.err_buf.is_empty() {
            let mut err = std::io::stderr();
            let _ = err.write_all(&self.err_buf);
            let _ = err.flush();
            self.err_buf.clear();
        }
    }

    pub fn flush(&mut self) {
        self.flush_out();
        self.flush_err();
    }
}

impl Default for StdioHost {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for StdioHost {
    fn drop(&mut self) {
        self.flush();
    }
}

impl HostIo for StdioHost {
    fn as_any(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn flush(&mut self) {
        StdioHost::flush(self);
    }

    fn emit(&mut self, byte: u8) {
        self.out_buf.push(byte);
        if self.out_buf.len() >= OUT_CAP {
            self.flush_out();
        }
    }

    fn key(&mut self) -> i32 {
        self.flush();
        let mut buf = [0u8; 1];
        match std::io::stdin().read(&mut buf) {
            Ok(1) => buf[0] as i32,
            _ => -1,
        }
    }

    fn open_file(&mut self, path: &str, mode: i64) -> i64 {
        use std::fs::OpenOptions;
        let file = match mode {
            0 => OpenOptions::new().read(true).open(path),
            1 => OpenOptions::new().write(true).create(true).truncate(true).open(path),
            2 => OpenOptions::new().read(true).write(true).create(true).open(path),
            _ => return -1,
        };
        match file {
            Ok(f) => {
                // First free slot at index >= 3; 0/1/2 are std streams.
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
        match fd {
            0 => {
                self.flush();
                let mut input = std::io::stdin();
                use std::io::Read as _;
                match input.read(buf) {
                    Ok(n) => n as i64,
                    Err(_) => -1,
                }
            }
            fd => match self.file(fd) {
                Some(f) => match f.read(buf) {
                    Ok(n) => n as i64,
                    Err(_) => -1,
                },
                None => -1,
            },
        }
    }

    fn write_file(&mut self, fd: i64, buf: &[u8]) -> i64 {
        if buf.is_empty() {
            return 0;
        }
        match fd {
            1 => {
                self.out_buf.extend_from_slice(buf);
                if self.out_buf.len() >= OUT_CAP {
                    self.flush_out();
                }
                buf.len() as i64
            }
            2 => {
                self.err_buf.extend_from_slice(buf);
                if self.err_buf.len() >= OUT_CAP {
                    self.flush_err();
                }
                buf.len() as i64
            }
            fd => match self.file(fd) {
                Some(f) => {
                    use std::io::Write as _;
                    match f.write_all(buf) {
                        Ok(()) => buf.len() as i64,
                        Err(_) => -1,
                    }
                }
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

/// In-memory capture host for tests.
#[derive(Default)]
pub struct BufferHost {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub stdin: std::io::Cursor<Vec<u8>>,
}

impl BufferHost {
    pub fn with_stdin(data: Vec<u8>) -> Self {
        BufferHost {
            stdout: Vec::new(),
            stderr: Vec::new(),
            stdin: std::io::Cursor::new(data),
        }
    }
}

impl HostIo for BufferHost {
    fn as_any(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn emit(&mut self, byte: u8) {
        self.stdout.push(byte);
    }

    fn key(&mut self) -> i32 {
        use std::io::Read as _;
        let mut buf = [0u8; 1];
        match self.stdin.read(&mut buf) {
            Ok(1) => buf[0] as i32,
            _ => -1,
        }
    }

    fn open_file(&mut self, _path: &str, _mode: i64) -> i64 {
        -1
    }

    fn read_file(&mut self, fd: i64, _buf: &mut [u8]) -> i64 {
        if fd == 0 {
            if self.key() >= 0 {
                1
            } else {
                -1
            }
        } else {
            -1
        }
    }

    fn write_file(&mut self, fd: i64, buf: &[u8]) -> i64 {
        if fd == 1 {
            self.stdout.extend_from_slice(buf);
            buf.len() as i64
        } else if fd == 2 {
            self.stderr.extend_from_slice(buf);
            buf.len() as i64
        } else {
            -1
        }
    }

    fn close_file(&mut self, _fd: i64) {}
}
