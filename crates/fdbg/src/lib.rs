//! Interactive, source-aware debugger for unoptimized Forth IR.

use forth_core::engine::Engine;
use forth_core::errors::RunError;
use forth_core::{Inst, Program, WordId};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    Finished,
    Breakpoint,
}

pub struct Debugger {
    program: Program,
    engine: Engine,
    breakpoints: BTreeSet<(WordId, usize)>,
    finished: bool,
    skip_current_breakpoint: bool,
}

impl Debugger {
    pub fn new(program: Program) -> Self {
        let mut engine = Engine::new(&program);
        engine.reset();
        engine.enable_undo();
        Debugger {
            program,
            engine,
            breakpoints: BTreeSet::new(),
            finished: false,
            skip_current_breakpoint: false,
        }
    }

    pub fn program(&self) -> &Program {
        &self.program
    }

    pub fn position(&self) -> (WordId, usize) {
        (self.engine.cur_wid, self.engine.cur_pc)
    }

    pub fn instruction(&self) -> Option<Inst> {
        let (wid, pc) = self.position();
        self.program.words.get(wid as usize)?.get(pc).copied()
    }

    pub fn source_position(&self) -> Option<(u32, u32, &str)> {
        let (wid, pc) = self.position();
        let debug = self.program.debug.get(wid as usize)?;
        let token_id = *debug.src.get(pc)? as usize;
        let token = debug.tokens.get(token_id)?;
        Some((token.line, token.col, &token.text))
    }

    pub fn set_breakpoint(&mut self, wid: WordId, pc: usize) -> Result<(), String> {
        if self
            .program
            .words
            .get(wid as usize)
            .map_or(true, |body| pc >= body.len())
        {
            return Err("instruction location is outside the program".into());
        }
        self.breakpoints.insert((wid, pc));
        Ok(())
    }

    pub fn clear_breakpoints(&mut self) {
        self.breakpoints.clear();
    }

    pub fn breakpoints(&self) -> impl Iterator<Item = (WordId, usize)> + '_ {
        self.breakpoints.iter().copied()
    }

    pub fn word_id(&self, name: &str) -> Option<WordId> {
        self.program
            .names
            .iter()
            .position(|candidate| candidate.eq_ignore_ascii_case(name))
            .map(|id| id as WordId)
    }

    pub fn data_stack(&self) -> &[i64] {
        self.engine.data_stack()
    }

    pub fn return_stack(&self) -> &[i64] {
        self.engine.return_stack()
    }

    pub fn ram(&self) -> &[u8] {
        &self.engine.ram
    }

    pub fn ram_len(&self) -> u64 {
        self.engine.ram_len
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn flush(&mut self) {
        self.engine.flush();
    }

    pub fn step(&mut self) -> Result<bool, RunError> {
        if self.finished {
            return Ok(false);
        }
        match self.engine.step() {
            Ok(true) => {
                self.skip_current_breakpoint = false;
                Ok(true)
            }
            Ok(false) => {
                self.finished = true;
                Ok(false)
            }
            Err(RunError::Exit(0)) => {
                self.finished = true;
                Ok(false)
            }
            Err(err) => Err(err),
        }
    }

    pub fn back(&mut self) -> Result<(), &'static str> {
        self.engine.step_back()?;
        self.finished = false;
        self.skip_current_breakpoint = true;
        Ok(())
    }

    pub fn run_until_stop(&mut self) -> Result<StopReason, RunError> {
        if self.finished {
            return Ok(StopReason::Finished);
        }
        loop {
            let position = self.position();
            if self.breakpoints.contains(&position) && !self.skip_current_breakpoint {
                self.skip_current_breakpoint = true;
                return Ok(StopReason::Breakpoint);
            }
            self.skip_current_breakpoint = false;
            if !self.step()? {
                return Ok(StopReason::Finished);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forth_core::Frontend;

    fn debugger(source: &str) -> Debugger {
        let mut frontend = Frontend::new(true);
        Debugger::new(frontend.compile_source(source, "test.f").unwrap())
    }

    #[test]
    fn stepping_tracks_forth_words_and_source_tokens() {
        let mut dbg = debugger(": twice dup + ; 21 twice");
        let main = dbg.word_id("(main)").unwrap();
        dbg.set_breakpoint(main, 1).unwrap();
        assert_eq!(dbg.run_until_stop(), Ok(StopReason::Breakpoint));
        assert_eq!(dbg.position(), (main, 1));
        assert_eq!(dbg.source_position().unwrap().2, "twice");
        assert_eq!(dbg.data_stack(), &[21]);
        assert_eq!(
            dbg.instruction(),
            Some(Inst::Call(dbg.word_id("twice").unwrap()))
        );
        dbg.step().unwrap();
        assert_eq!(dbg.return_stack().len(), 2);
        dbg.back().unwrap();
        assert_eq!(dbg.position(), (main, 1));
        assert_eq!(dbg.return_stack().len(), 1);
        assert_eq!(dbg.data_stack(), &[21]);
    }

    #[test]
    fn back_restores_stack_control_flow_and_memory() {
        let mut dbg = debugger("8 alloc dup 7 swap !");
        for _ in 0..6 {
            dbg.step().unwrap();
        }
        let addr = forth_core::ir::limits::RAM_INITIAL as usize;
        assert_eq!(&dbg.ram()[addr..addr + 8], &[7, 0, 0, 0, 0, 0, 0, 0]);
        dbg.back().unwrap();
        assert_eq!(&dbg.ram()[addr..addr + 8], &[0; 8]);
        assert_eq!(dbg.data_stack(), &[addr as i64, 7, addr as i64]);
        dbg.back().unwrap();
        assert_eq!(dbg.data_stack(), &[addr as i64, addr as i64, 7]);
        dbg.back().unwrap();
        dbg.back().unwrap();
        dbg.back().unwrap();
        assert_eq!(dbg.data_stack(), &[8]);
        assert_eq!(dbg.ram_len(), forth_core::ir::limits::RAM_INITIAL);
        dbg.back().unwrap();
        assert_eq!(dbg.data_stack(), &[]);
    }

    #[test]
    fn external_io_is_a_rewind_barrier() {
        let mut dbg = debugger("bye");
        dbg.step().unwrap();
        assert_eq!(
            dbg.back(),
            Err("cannot rewind across an external side effect")
        );
    }
}
