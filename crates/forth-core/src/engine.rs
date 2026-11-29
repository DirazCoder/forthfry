//! The reference execution engine: `Vec<i64>` data stack, `Vec<i64>`
//! return stack, linear `Vec<u8>` RAM (1 MiB initial, growable to 1 GiB
//! through `ALLOC` only). `finterp` runs it unoptimized as the ground
//! truth; `frun` runs it on `.fbc` bytecode; `fdbg` drives it stepwise.

use crate::errors::RunError::*;
use crate::errors::RResult;
use crate::ffi;
use crate::host::{HostIo, StdioHost};
use crate::ir::{Inst, Program, WordId};

/// Return-stack sentinel pushed when main is entered; popping it ends the
/// program cleanly.
const SENTINEL: i64 = -1;

fn frame(wid: WordId, pc: usize) -> i64 {
    (((wid as u64) << 32) | ((pc + 1) as u64)) as i64
}

pub struct Engine {
    pub ram: Vec<u8>,
    /// Logical valid length; grows only through ALLOC.
    pub ram_len: u64,
    /// here pointer for the bump allocator.
    here: u64,
    dstack: Vec<i64>,
    rstack: Vec<i64>,
    words: Vec<Vec<Inst>>,
    entry: WordId,
    pub io: Box<dyn HostIo>,
    /// Set when this engine runs on a backend without FFI (fwasm harness).
    no_ffi: bool,
    /// Current (word, pc) — exposed for the debugger.
    pub cur_wid: WordId,
    pub cur_pc: usize,
    undo_enabled: bool,
    undo: Vec<UndoRecord>,
    active_undo: Option<UndoRecord>,
}

struct UndoRecord {
    cur_wid: WordId,
    cur_pc: usize,
    dstack_len: usize,
    dstack_popped: Vec<i64>,
    rstack_len: usize,
    rstack_popped: Vec<i64>,
    ram_len: usize,
    logical_ram_len: u64,
    here: u64,
    ram_changes: Vec<(usize, Vec<u8>)>,
    irreversible: bool,
}

impl Engine {
    pub fn new(program: &Program) -> Self {
        Self::with_io(program, Box::new(StdioHost::new()))
    }

    pub fn with_io(program: &Program, io: Box<dyn HostIo>) -> Self {
        let ram_len = (crate::ir::limits::RAM_INITIAL).max(program.data.len() as u64);
        let mut ram = program.data.clone();
        ram.resize(ram_len as usize, 0);
        Engine {
            ram,
            ram_len,
            here: ram_len,
            dstack: Vec::new(),
            rstack: Vec::new(),
            words: program.words.clone(),
            entry: program.entry,
            io,
            no_ffi: false,
            cur_wid: program.entry,
            cur_pc: 0,
            undo_enabled: false,
            undo: Vec::new(),
            active_undo: None,
        }
    }

    pub fn set_no_ffi(&mut self, no_ffi: bool) {
        self.no_ffi = no_ffi;
    }

    /// Flush the host's output buffers.
    pub fn flush(&mut self) {
        self.io.flush();
    }

    // -- stack helpers ------------------------------------------------------

    fn dpop(&mut self) -> RResult<i64> {
        let value = self.dstack.pop().ok_or(DataStackUnderflow)?;
        if let Some(record) = &mut self.active_undo {
            record.dstack_popped.push(value);
        }
        Ok(value)
    }

    fn dpush(&mut self, v: i64) -> RResult<()> {
        if self.dstack.len() >= crate::ir::limits::DATA_STACK_CELLS {
            return Err(DataStackOverflow);
        }
        self.dstack.push(v);
        Ok(())
    }

    fn rpop(&mut self) -> RResult<i64> {
        let value = self.rstack.pop().ok_or(ReturnStackUnderflow)?;
        if let Some(record) = &mut self.active_undo {
            record.rstack_popped.push(value);
        }
        Ok(value)
    }

    fn rpush(&mut self, v: i64) -> RResult<()> {
        if self.rstack.len() >= crate::ir::limits::RETURN_STACK_ENTRIES {
            return Err(ReturnStackOverflow);
        }
        self.rstack.push(v);
        Ok(())
    }

    // -- memory helpers -----------------------------------------------------

    fn check_range(&self, addr: i64, size: u64) -> RResult<usize> {
        if addr < 0 || (addr as u64) + size > self.ram_len {
            return Err(MemoryOutOfBounds(addr));
        }
        Ok(addr as usize)
    }

    fn load(&self, addr: i64, size: u64) -> RResult<i64> {
        let a = self.check_range(addr, size)?;
        let mut v: u64 = 0;
        for i in 0..size as usize {
            v |= (self.ram[a + i] as u64) << (8 * i);
        }
        Ok(v as i64)
    }

    fn store(&mut self, addr: i64, size: u64, val: i64) -> RResult<()> {
        let a = self.check_range(addr, size)?;
        self.record_ram_change(a, size as usize);
        let v = val as u64;
        for i in 0..size as usize {
            self.ram[a + i] = ((v >> (8 * i)) & 0xFF) as u8;
        }
        Ok(())
    }

    fn record_ram_change(&mut self, start: usize, len: usize) {
        if let Some(record) = &mut self.active_undo {
            record.ram_changes.push((start, self.ram[start..start + len].to_vec()));
        }
    }

    fn mark_irreversible(&mut self) {
        if let Some(record) = &mut self.active_undo {
            record.irreversible = true;
        }
    }

    fn read_bytes(&self, addr: i64, len: u64) -> RResult<String> {
        let a = self.check_range(addr, len)?;
        let bytes = &self.ram[a..a + len as usize];
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    // -- run ------------------------------------------------------------------

    /// Reset all execution state to program start: empty data stack, the
    /// sentinel alone on the return stack, pc at the entry word.
    pub fn reset(&mut self) {
        self.rstack.clear();
        self.dstack.clear();
        self.rstack.push(SENTINEL);
        self.cur_wid = self.entry;
        self.cur_pc = 0;
        self.undo.clear();
        self.active_undo = None;
    }

    /// Execute exactly one instruction at `cur_wid`/`cur_pc`. Returns
    /// `Ok(true)` to continue, `Ok(false)` when the program finished (the
    /// main word's trailing `Ret` popped the sentinel), `Err` on a runtime
    /// error. This is the single definition of execution semantics —
    /// [`Engine::run`] is just `reset` + a loop over it — so `fdbg` can step
    /// and rewind without duplicating the reference behavior.
    pub fn step(&mut self) -> RResult<bool> {
        if !self.undo_enabled {
            return self.step_inner();
        }
        self.active_undo = Some(UndoRecord {
            cur_wid: self.cur_wid,
            cur_pc: self.cur_pc,
            dstack_len: self.dstack.len(),
            dstack_popped: Vec::new(),
            rstack_len: self.rstack.len(),
            rstack_popped: Vec::new(),
            ram_len: self.ram.len(),
            logical_ram_len: self.ram_len,
            here: self.here,
            ram_changes: Vec::new(),
            irreversible: false,
        });
        let result = self.step_inner();
        self.undo.push(self.active_undo.take().expect("step undo record"));
        result
    }

    fn step_inner(&mut self) -> RResult<bool> {
        let wid = self.cur_wid;
        let pc = self.cur_pc;
        let inst = match self.words.get(wid as usize).and_then(|b| b.get(pc)) {
            Some(i) => *i,
            None => return Err(InvalidReturn),
        };
        match inst {
                Inst::Push(n) => self.dpush(n)?,
                Inst::Dup => {
                    let a = self.dpop()?;
                    self.dpush(a)?;
                    self.dpush(a)?;
                }
                Inst::Drop => {
                    self.dpop()?;
                }
                Inst::Swap => {
                    let b = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(b)?;
                    self.dpush(a)?;
                }
                Inst::Over => {
                    let b = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(a)?;
                    self.dpush(b)?;
                    self.dpush(a)?;
                }
                Inst::Rot => {
                    let c = self.dpop()?;
                    let b = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(b)?;
                    self.dpush(c)?;
                    self.dpush(a)?;
                }
                Inst::ToR => {
                    let v = self.dpop()?;
                    self.rpush(v)?;
                }
                Inst::FromR => {
                    let v = self.rpop()?;
                    self.dpush(v)?;
                }
                Inst::FetchR => {
                    let v = *self.rstack.last().ok_or(ReturnStackUnderflow)?;
                    self.dpush(v)?;
                }
                Inst::Add => {
                    let b = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(a.wrapping_add(b))?;
                }
                Inst::Sub => {
                    let b = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(a.wrapping_sub(b))?;
                }
                Inst::Mul => {
                    let b = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(a.wrapping_mul(b))?;
                }
                Inst::Div => {
                    let b = self.dpop()?;
                    if b == 0 {
                        return Err(DivisionByZero);
                    }
                    let a = self.dpop()?;
                    self.dpush(a.wrapping_div(b))?;
                }
                Inst::Mod => {
                    let b = self.dpop()?;
                    if b == 0 {
                        return Err(DivisionByZero);
                    }
                    let a = self.dpop()?;
                    self.dpush(a.wrapping_rem(b))?;
                }
                Inst::And => {
                    let b = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(a & b)?;
                }
                Inst::Or => {
                    let b = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(a | b)?;
                }
                Inst::Xor => {
                    let b = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(a ^ b)?;
                }
                Inst::Shl => {
                    let n = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(a.wrapping_shl(n as u32))?;
                }
                Inst::Shr => {
                    let n = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(((a as u64).wrapping_shr(n as u32)) as i64)?;
                }
                Inst::Eq => {
                    let b = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(if a == b { -1 } else { 0 })?;
                }
                Inst::Lt => {
                    let b = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(if a < b { -1 } else { 0 })?;
                }
                Inst::Gt => {
                    let b = self.dpop()?;
                    let a = self.dpop()?;
                    self.dpush(if a > b { -1 } else { 0 })?;
                }
                Inst::ZeroEq => {
                    let a = self.dpop()?;
                    self.dpush(if a == 0 { -1 } else { 0 })?;
                }
                Inst::Load64 => {
                    let addr = self.dpop()?;
                    let v = self.load(addr, 8)?;
                    self.dpush(v)?;
                }
                Inst::Load8 => {
                    let addr = self.dpop()?;
                    let v = self.load(addr, 1)?;
                    self.dpush(v)?;
                }
                Inst::Store64 => {
                    let addr = self.dpop()?;
                    let v = self.dpop()?;
                    self.store(addr, 8, v)?;
                }
                Inst::Store8 => {
                    let addr = self.dpop()?;
                    let v = self.dpop()?;
                    self.store(addr, 1, v & 0xFF)?;
                }
                Inst::Call(w) => {
                    self.rpush(frame(wid, pc))?;
                    self.cur_wid = w;
                    self.cur_pc = 0;
                    return Ok(true);
                }
                Inst::Ret => {
                    let v = self.rpop()?;
                    if v == SENTINEL {
                        return Ok(false);
                    }
                    let u = v as u64;
                    let w = (u >> 32) as u32;
                    if w as usize >= self.words.len() {
                        return Err(InvalidReturn);
                    }
                    // The frame stores the resume point (call index + 1).
                    let p = (u & 0xFFFF_FFFF) as usize;
                    self.cur_wid = w;
                    self.cur_pc = p;
                    return Ok(true);
                }
                Inst::Branch(o) => {
                    let t = pc as i64 + 1 + o as i64;
                    if t < 0 {
                        return Err(InvalidReturn);
                    }
                    self.cur_pc = t as usize;
                    return Ok(true);
                }
                Inst::ZeroBranch(o) => {
                    let v = self.dpop()?;
                    if v == 0 {
                        let t = pc as i64 + 1 + o as i64;
                        if t < 0 {
                            return Err(InvalidReturn);
                        }
                        self.cur_pc = t as usize;
                        return Ok(true);
                    }
                }
                Inst::Emit => {
                    let c = self.dpop()?;
                    self.mark_irreversible();
                    self.io.emit((c & 0xFF) as u8);
                }
                Inst::Key => {
                    self.mark_irreversible();
                    let c = self.io.key();
                    self.dpush(c as i64)?;
                }
                Inst::Bye => {
                    self.mark_irreversible();
                    return Err(crate::errors::RunError::Exit(0));
                }
                Inst::OpenFile => {
                    let mode = self.dpop()?;
                    let len = self.dpop()?;
                    let addr = self.dpop()?;
                    let path = self.read_bytes(addr, len as u64)?;
                    self.mark_irreversible();
                    let fd = self.io.open_file(&path, mode);
                    self.dpush(fd)?;
                }
                Inst::ReadFile => {
                    let len = self.dpop()?;
                    let addr = self.dpop()?;
                    let fd = self.dpop()?;
                    if len < 0 || (len as u64) > u32::MAX as u64 {
                        return Err(MemoryOutOfBounds(addr));
                    }
                    let a = self.check_range(addr, len as u64)?;
                    self.record_ram_change(a, len as usize);
                    self.mark_irreversible();
                    let n = {
                        let buf = &mut self.ram[a..a + len as usize];
                        self.io.read_file(fd, buf)
                    };
                    self.dpush(n)?;
                }
                Inst::WriteFile => {
                    let len = self.dpop()?;
                    let addr = self.dpop()?;
                    let fd = self.dpop()?;
                    if len < 0 || (len as u64) > u32::MAX as u64 {
                        return Err(MemoryOutOfBounds(addr));
                    }
                    let a = self.check_range(addr, len as u64)?;
                    self.mark_irreversible();
                    let n = {
                        let buf = &self.ram[a..a + len as usize];
                        self.io.write_file(fd, buf)
                    };
                    self.dpush(n)?;
                }
                Inst::CloseFile => {
                    let fd = self.dpop()?;
                    self.mark_irreversible();
                    self.io.close_file(fd);
                }
                Inst::Alloc => {
                    let n = self.dpop()?;
                    let aligned = (self.here + 7) & !7u64;
                    if n < 0 || n as u64 > crate::ir::limits::RAM_MAX {
                        return Err(OutOfMemory);
                    }
                    let new_here = aligned + n as u64;
                    if new_here > crate::ir::limits::RAM_MAX {
                        return Err(OutOfMemory);
                    }
                    if new_here > self.ram_len {
                        self.ram.resize(new_here as usize, 0);
                        self.ram_len = new_here;
                    }
                    self.here = new_here;
                    self.dpush(aligned as i64)?;
                }
                Inst::Free => {
                    self.dpop()?;
                }
                Inst::DlOpen => {
                    if self.no_ffi {
                        return Err(crate::errors::RunError::FfiUnsupported);
                    }
                    let len = self.dpop()?;
                    let addr = self.dpop()?;
                    let name = self.read_bytes(addr, len as u64)?;
                    self.mark_irreversible();
                    let h = ffi::dl_open(&name);
                    self.dpush(h)?;
                }
                Inst::DlSym => {
                    if self.no_ffi {
                        return Err(crate::errors::RunError::FfiUnsupported);
                    }
                    let len = self.dpop()?;
                    let addr = self.dpop()?;
                    let handle = self.dpop()?;
                    let sym = self.read_bytes(addr, len as u64)?;
                    self.mark_irreversible();
                    let p = ffi::dl_sym(handle, &sym);
                    self.dpush(p)?;
                }
                Inst::FfiCall(n) => {
                    if self.no_ffi {
                        return Err(crate::errors::RunError::FfiUnsupported);
                    }
                    let n = n as usize;
                    let mut args = vec![0i64; n];
                    for slot in args.iter_mut().rev() {
                        *slot = self.dpop()?;
                    }
                    let f = self.dpop()?;
                    self.mark_irreversible();
                    let r = unsafe { ffi::ffi_call(f, &args) };
                    self.dpush(r)?;
                }
        }
        self.cur_pc += 1;
        Ok(true)
    }

    /// Run the whole program (reset + step until it finishes).
    pub fn run(&mut self) -> RResult<()> {
        self.reset();
        while self.step()? {}
        Ok(())
    }

    /// Rewind the most recently executed instruction. External side effects
    /// cannot be rolled back, so I/O, FFI, and process-exit instructions are
    /// rewind barriers.
    pub fn step_back(&mut self) -> Result<(), &'static str> {
        if !self.undo_enabled {
            return Err("rewind is disabled");
        }
        let record = self.undo.last().ok_or("no instruction to rewind")?;
        if record.irreversible {
            return Err("cannot rewind across an external side effect");
        }
        let record = self.undo.pop().expect("undo record checked above");

        self.dstack.truncate(record.dstack_len - record.dstack_popped.len());
        self.dstack.extend(record.dstack_popped.into_iter().rev());
        self.rstack.truncate(record.rstack_len - record.rstack_popped.len());
        self.rstack.extend(record.rstack_popped.into_iter().rev());
        for (start, bytes) in record.ram_changes.into_iter().rev() {
            self.ram[start..start + bytes.len()].copy_from_slice(&bytes);
        }
        self.ram.truncate(record.ram_len);
        self.ram_len = record.logical_ram_len;
        self.here = record.here;
        self.cur_wid = record.cur_wid;
        self.cur_pc = record.cur_pc;
        Ok(())
    }

    pub fn data_stack(&self) -> &[i64] {
        &self.dstack
    }

    pub fn return_stack(&self) -> &[i64] {
        &self.rstack
    }

    pub fn enable_undo(&mut self) {
        self.undo_enabled = true;
    }
}
