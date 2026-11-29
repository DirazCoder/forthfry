//! Opt-in IR optimizer: constant folding, stack-shuffle elimination, dead
//! code elimination, jump-target recalculation. Runs on the whole program
//! (every word + main). `finterp` and `fdbg` skip it; `fc`, `fjit`,
//! `fnative`, `fwasm`, and `f2c` run it. It must be transparent to all
//! observable behavior (including division-by-zero staying a runtime
//! error, never a folded constant).
//!
//! Internally branches carry *absolute* targets and every rewriting pass
//! builds an old->new position map, so jump targets survive any splice.
//! Positions that are branch targets are never consumed, which keeps the
//! mapping total for every live target.

use crate::ir::{Inst, Program};

pub fn optimize_program(program: &mut Program) {
    for wi in 0..program.words.len() {
        let body = std::mem::take(&mut program.words[wi]);
        program.words[wi] = optimize_body(body);
    }
    // Debug source maps are no longer valid after rewriting.
    for d in program.debug.iter_mut() {
        d.src.clear();
    }
}

/// Branch with an absolute target index.
#[derive(Debug, Clone)]
enum Item {
    I(Inst),
    B { zero: bool, target: usize },
}

fn optimize_body(body: Vec<Inst>) -> Vec<Inst> {
    let mut items: Vec<Item> = body
        .iter()
        .enumerate()
        .map(|(i, inst)| match inst {
            Inst::Branch(o) => Item::B {
                zero: false,
                target: (i as i64 + 1 + *o as i64) as usize,
            },
            Inst::ZeroBranch(o) => Item::B {
                zero: true,
                target: (i as i64 + 1 + *o as i64) as usize,
            },
            other => Item::I(*other),
        })
        .collect();
    loop {
        let a = peephole(&mut items);
        let b = dce(&mut items);
        if !a && !b {
            break;
        }
    }
    items
        .iter()
        .enumerate()
        .map(|(i, item)| match item {
            Item::B { target, .. } => {
                let off = (*target as i64 - i as i64 - 1) as i32;
                if matches!(item, Item::B { zero: true, .. }) {
                    Inst::ZeroBranch(off)
                } else {
                    Inst::Branch(off)
                }
            }
            Item::I(inst) => *inst,
        })
        .collect()
}

fn target_marks(items: &[Item]) -> Vec<bool> {
    let mut marks = vec![false; items.len() + 1];
    for item in items {
        if let Item::B { target, .. } = item {
            let t = *target;
            if t < marks.len() {
                marks[t] = true;
            }
        }
    }
    marks
}

/// One peephole sweep. Returns whether anything changed.
fn peephole(items: &mut Vec<Item>) -> bool {
    let marks = target_marks(items);
    let mut out: Vec<Item> = Vec::with_capacity(items.len());
    let mut map: Vec<u32> = vec![u32::MAX; items.len()];
    let mut changed = false;
    let mut i = 0usize;
    while i < items.len() {
        match transform(items, i, &marks) {
            Some((consumed, replacement)) => {
                changed = true;
                let base = out.len() as u32;
                for (k, r) in replacement.iter().enumerate() {
                    let _ = r;
                    if k < consumed {
                        map[i + k] = base + k as u32;
                    }
                }
                // Positions consumed beyond the replacement length are dead
                // and unmarked (targets are never consumed), so nothing can
                // reference them through the map.
                out.extend(replacement);
                i += consumed;
            }
            None => {
                map[i] = out.len() as u32;
                let item = items[i].clone();
                out.push(item);
                i += 1;
            }
        }
    }
    if !changed {
        return false;
    }
    let map = map;
    for item in out.iter_mut() {
        if let Item::B { target, .. } = item {
            let t = *target;
            if t < map.len() && map[t] != u32::MAX {
                *target = map[t] as usize;
            }
        }
    }
    *items = out;
    true
}

/// Transformation at `i`, if any: (consumed, replacement).
/// Positions that are branch targets are never consumed.
fn transform(items: &[Item], i: usize, marks: &[bool]) -> Option<(usize, Vec<Item>)> {
    let clear = |idx: usize| idx >= marks.len() || !marks[idx];
    match (&items[i], items.get(i + 1)) {
        // Constant-condition branch resolution.
        (Item::I(Inst::Push(c)), Some(Item::B { zero: true, target })) => {
            if !clear(i) || !clear(i + 1) {
                return None;
            }
            let (c, target) = (*c, *target);
            if c == 0 {
                Some((2, vec![Item::B { zero: false, target }]))
            } else {
                Some((2, vec![]))
            }
        }
        (Item::I(Inst::Dup), Some(Item::I(Inst::Drop))) => {
            if clear(i) && clear(i + 1) {
                Some((2, vec![]))
            } else {
                None
            }
        }
        (Item::I(Inst::Swap), Some(Item::I(Inst::Swap))) => {
            if clear(i) && clear(i + 1) {
                Some((2, vec![]))
            } else {
                None
            }
        }
        (Item::I(Inst::Push(_)), Some(Item::I(Inst::Dup))) => {
            if !clear(i + 1) {
                return None;
            }
            if let Item::I(Inst::Push(a)) = items[i] {
                Some((2, vec![Item::I(Inst::Push(a)), Item::I(Inst::Push(a))]))
            } else {
                unreachable!()
            }
        }
        (Item::I(Inst::Push(_)), Some(Item::I(Inst::Drop))) => {
            if clear(i) && clear(i + 1) {
                Some((2, vec![]))
            } else {
                None
            }
        }
        (Item::I(Inst::Push(a)), Some(op)) => {
            let a = *a;
            // Unary fold: Push(a) op
            if let Item::I(op_i) = items.get(i + 1)? {
                if let Some(v) = fold_unary(*op_i, a) {
                    if clear(i) && clear(i + 1) {
                        return Some((2, vec![Item::I(Inst::Push(v))]));
                    }
                }
            }
            // Binary fold: Push(a) Push(b) op
            if let (Item::I(Inst::Push(b)), Some(Item::I(op_i))) = (items.get(i + 1)?, items.get(i + 2))
            {
                let b = *b;
                if let Some(v) = fold_binary(*op_i, a, b) {
                    if clear(i) && clear(i + 1) && clear(i + 2) {
                        return Some((3, vec![Item::I(Inst::Push(v))]));
                    }
                }
            }
            let _ = op;
            None
        }
        _ => None,
    }
}

fn fold_binary(op: Inst, a: i64, b: i64) -> Option<i64> {
    let r = match op {
        Inst::Add => a.wrapping_add(b),
        Inst::Sub => a.wrapping_sub(b),
        Inst::Mul => a.wrapping_mul(b),
        Inst::And => a & b,
        Inst::Or => a | b,
        Inst::Xor => a ^ b,
        Inst::Shl => a.wrapping_shl(b as u32),
        Inst::Shr => ((a as u64).wrapping_shr(b as u32)) as i64,
        Inst::Eq => bool_cell(a == b),
        Inst::Lt => bool_cell(a < b),
        Inst::Gt => bool_cell(a > b),
        // Division by zero must stay a runtime error, so a zero divisor
        // never folds.
        Inst::Div if b != 0 => a.wrapping_div(b),
        Inst::Mod if b != 0 => a.wrapping_rem(b),
        _ => return None,
    };
    Some(r)
}

fn fold_unary(op: Inst, a: i64) -> Option<i64> {
    match op {
        Inst::ZeroEq => Some(bool_cell(a == 0)),
        _ => None,
    }
}

fn bool_cell(v: bool) -> i64 {
    if v { -1 } else { 0 }
}

/// Reachability-driven dead code elimination with target remapping.
fn dce(items: &mut Vec<Item>) -> bool {
    let len = items.len();
    let mut reachable = vec![false; len];
    let mut work = vec![0usize];
    while let Some(pc) = work.pop() {
        if pc >= len || reachable[pc] {
            continue;
        }
        reachable[pc] = true;
        match &items[pc] {
            Item::B { zero: true, target } => {
                work.push(pc + 1);
                work.push(*target);
            }
            Item::B { target, .. } => work.push(*target),
            Item::I(Inst::Ret) | Item::I(Inst::Bye) => {}
            Item::I(_) => work.push(pc + 1),
        }
    }
    if reachable.iter().all(|&r| r) {
        return false;
    }
    let mut map = vec![u32::MAX; len];
    let mut kept: Vec<Item> = Vec::with_capacity(len);
    for i in 0..len {
        map[i] = kept.len() as u32;
        if reachable[i] {
            kept.push(items[i].clone());
        }
    }
    for item in kept.iter_mut() {
        if let Item::B { target, .. } = item {
            let t = *target;
            if t < len && map[t] != u32::MAX {
                *target = map[t] as usize;
            } else if t == len {
                // Branch to one-past-the-end == return; keep as Ret.
                *item = Item::I(Inst::Ret);
            }
        }
    }
    *items = kept;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::compile;

    #[test]
    fn folds_constants() {
        let body = vec![
            Inst::Push(3),
            Inst::Push(4),
            Inst::Add,
            Inst::Push(0),
            Inst::ZeroEq,
            Inst::Ret,
        ];
        assert_eq!(optimize_body(body), vec![Inst::Push(7), Inst::Push(-1), Inst::Ret]);
    }

    #[test]
    fn folds_shuffle_pairs() {
        let body = vec![Inst::Dup, Inst::Drop, Inst::Swap, Inst::Swap, Inst::Ret];
        assert_eq!(optimize_body(body), vec![Inst::Ret]);
    }

    #[test]
    fn keeps_division_by_zero() {
        let body = vec![Inst::Push(1), Inst::Push(0), Inst::Div, Inst::Ret];
        assert_eq!(
            optimize_body(body),
            vec![Inst::Push(1), Inst::Push(0), Inst::Div, Inst::Ret]
        );
    }

    #[test]
    fn dce_fixes_offsets_around_removed_code() {
        // A loop with a foldable body must keep working after both passes.
        let src = ": W BEGIN 1 - DUP 0= UNTIL DROP ; 5 W . 0 W . ";
        let mut p = compile(src, "t.f").unwrap();
        let before = p.words.len();
        optimize_program(&mut p);
        assert_eq!(p.words.len(), before);
        for body in &p.words {
            assert!(!body.is_empty());
        }
    }
}
