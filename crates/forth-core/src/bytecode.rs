//! `.fbc` bytecode: what `fc` writes and `frun` loads. Magic header,
//! version tag, word table, static data section, resolved (relative) jump
//! offsets, and no debug info (the debugger runs from source, not
//! bytecode).

use crate::errors::RunError;
use crate::ir::{Inst, Program};

pub const MAGIC: [u8; 4] = *b"FBC\x01";
pub const FORMAT_VERSION: u32 = 1;

#[derive(Debug)]
pub enum FormatError {
    BadMagic,
    UnsupportedVersion(u32),
    Truncated,
    UnknownOpTag(u8),
    InvalidWordId(u32),
    InvalidJumpTarget { word: usize, pc: usize, target: i64, len: usize },
    InvalidEntry(u32),
    DataTooLarge(u64),
}

impl std::fmt::Display for FormatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FormatError::BadMagic => write!(f, "not an .fbc file (bad magic)"),
            FormatError::UnsupportedVersion(v) => {
                write!(f, "unsupported bytecode version {v} (expected {FORMAT_VERSION})")
            }
            FormatError::Truncated => write!(f, "truncated bytecode file"),
            FormatError::UnknownOpTag(t) => write!(f, "unknown opcode tag {t}"),
            FormatError::InvalidWordId(w) => write!(f, "call to undefined word {w}"),
            FormatError::InvalidJumpTarget { word, pc, target, len } => write!(
                f,
                "jump out of bounds in word {word} at {pc}: target {target} not in 0..{len}"
            ),
            FormatError::InvalidEntry(e) => write!(f, "entry word {e} out of range"),
            FormatError::DataTooLarge(n) => write!(f, "data section {n} exceeds 1 GiB"),
        }
    }
}

impl From<FormatError> for RunError {
    fn from(_: FormatError) -> RunError {
        RunError::InvalidReturn
    }
}

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn bytes(&mut self, v: &[u8]) {
        self.buf.extend_from_slice(v);
    }
}

pub fn serialize(program: &Program) -> Vec<u8> {
    let mut w = Writer { buf: Vec::new() };
    w.bytes(&MAGIC);
    w.u32(FORMAT_VERSION);
    w.u32(0); // reserved
    w.u32(program.data.len() as u32);
    w.bytes(&program.data);
    w.u32(program.words.len() as u32);
    w.u32(program.entry);
    for (i, body) in program.words.iter().enumerate() {
        let name = program.names.get(i).map(|s| s.as_str()).unwrap_or("");
        let name = name.as_bytes();
        w.u8(name.len() as u8);
        w.bytes(name);
        w.u32(body.len() as u32);
        for inst in body {
            w.u8(inst.tag());
            match inst {
                Inst::Push(n) => w.i64(*n),
                Inst::Call(wid) => w.u32(*wid),
                Inst::Branch(o) | Inst::ZeroBranch(o) => w.i64(*o as i64),
                Inst::FfiCall(n) => w.u16(*n),
                _ => {}
            }
        }
    }
    w.buf
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], FormatError> {
        if self.pos + n > self.buf.len() {
            return Err(FormatError::Truncated);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, FormatError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, FormatError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, FormatError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i64(&mut self) -> Result<i64, FormatError> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(i64::from_le_bytes(a))
    }
}

/// Parse and fully validate: magic, version, word ids, and that every
/// jump lands inside its word body.
pub fn deserialize(bytes: &[u8]) -> Result<Program, FormatError> {
    let mut r = Reader { buf: bytes, pos: 0 };
    if r.take(4)? != MAGIC {
        return Err(FormatError::BadMagic);
    }
    let version = r.u32()?;
    if version != FORMAT_VERSION {
        return Err(FormatError::UnsupportedVersion(version));
    }
    let _reserved = r.u32()?;
    let data_len = r.u32()? as u64;
    if data_len > crate::ir::limits::RAM_MAX {
        return Err(FormatError::DataTooLarge(data_len));
    }
    let data = r.take(data_len as usize)?.to_vec();
    let word_count = r.u32()? as usize;
    let entry = r.u32()?;
    if entry as usize >= word_count.max(1) {
        return Err(FormatError::InvalidEntry(entry));
    }
    let mut words = Vec::with_capacity(word_count.min(crate::ir::limits::RAM_INITIAL as usize));
    let mut names = Vec::with_capacity(word_count.min(4096));
    for wi in 0..word_count {
        let nlen = r.u8()? as usize;
        let name = String::from_utf8_lossy(r.take(nlen)?).into_owned();
        let body_len = r.u32()? as usize;
        let mut body = Vec::with_capacity(body_len.min(1 << 20));
        for _ in 0..body_len {
            let tag = r.u8()?;
            let inst = match tag {
                0 => Inst::Push(r.i64()?),
                27 => {
                    let wid = r.u32()?;
                    if wid as usize >= word_count {
                        return Err(FormatError::InvalidWordId(wid));
                    }
                    Inst::Call(wid)
                }
                29 | 30 => {
                    let off = r.i64()?;
                    Inst::from_tag_with_payload(tag, off)
                }
                42 => Inst::FfiCall(r.u16()?),
                t if (1..=41).contains(&t) => Inst::from_tag(t),
                t => return Err(FormatError::UnknownOpTag(t)),
            };
            body.push(inst);
        }
        // Validate jump targets.
        for (pc, inst) in body.iter().enumerate() {
            if let Some(off) = match inst {
                Inst::Branch(o) | Inst::ZeroBranch(o) => Some(*o as i64),
                _ => None,
            } {
                let target = pc as i64 + 1 + off;
                if target < 0 || target as usize >= body.len() {
                    return Err(FormatError::InvalidJumpTarget {
                        word: wi,
                        pc,
                        target,
                        len: body.len(),
                    });
                }
            }
        }
        words.push(body);
        names.push(name);
    }
    Ok(Program {
        words,
        names,
        data,
        entry,
        debug: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::compile;

    #[test]
    fn round_trips_a_program() {
        let src = ": SQ DUP * ; 7 SQ . CR ";
        let p = compile(src, "t.f").unwrap();
        let bytes = serialize(&p);
        let q = deserialize(&bytes).unwrap();
        assert_eq!(q.words, p.words);
        assert_eq!(q.data, p.data);
        assert_eq!(q.entry, p.entry);
        assert_eq!(q.names, p.names);
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        assert!(matches!(deserialize(b"nope"), Err(FormatError::BadMagic)));
        let p = compile("1 .", "t.f").unwrap();
        assert!(matches!(
            deserialize(&serialize(&p)[..10]),
            Err(FormatError::Truncated)
        ));
    }

    #[test]
    fn rejects_out_of_range_jumps() {
        let mut p = compile("1 .", "t.f").unwrap();
        p.words[0][0] = Inst::Branch(999);
        assert!(matches!(
            deserialize(&serialize(&p)),
            Err(FormatError::InvalidJumpTarget { .. })
        ));
    }
}
