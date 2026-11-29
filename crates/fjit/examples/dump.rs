//! Compile a tiny program and hex-dump the generated machine code with a
//! label map. Debugging aid for the codegen.

use fjit::codegen::{self, PatchKind};
use forth_core::Frontend;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let src = args.first().map(|s| s.as_str()).unwrap_or("1 2 + DROP");
    let mut fe = Frontend::new(true);
    let program = fe.compile_source(src, "dump.f").expect("compile");

    let target = codegen::Target::host();
    let mut module = codegen::compile_program(&program, target);
    codegen::patch(&mut module, 0);

    println!("entry word = {}", program.entry);
    println!("words: {}", program.words.len());
    for (w, body) in program.words.iter().enumerate() {
        let idxs: Vec<String> = body
            .iter()
            .enumerate()
            .map(|(i, inst)| format!("{}:{:?}", i, inst))
            .collect();
        println!(
            "  word {} ({}): {}",
            w,
            program.names.get(w).map(|s| s.as_str()).unwrap_or("?"),
            idxs.join(", ")
        );
    }
    println!("labels:");
    for (i, l) in module.labels.iter().enumerate() {
        println!("  L{i} = {l:#x}");
    }
    println!("code ({} bytes):", module.code.len());
    let mut off = 0;
    let mut fixups: Vec<(u32, &str)> = module
        .fixups
        .iter()
        .map(|f| {
            (f.pos, match f.kind {
                PatchKind::X86Rel32 => "rel32",
                PatchKind::ArmB { bl } => if bl { "bl" } else { "b" },
                _ => "?",
            })
        })
        .collect();
    fixups.sort();
    let mut fi = 0;
    while off < module.code.len() {
        let mut line = format!("{:06x}:", off);
        let end = (off + 16).min(module.code.len());
        for b in &module.code[off..end] {
            line.push_str(&format!(" {b:02x}"));
        }
        while fi < fixups.len() && fixups[fi].0 < end as u32 {
            line.push_str(&format!("   <- fixup {} at {:#x}", fixups[fi].1, fixups[fi].0));
            fi += 1;
        }
        println!("{line}");
        off = end;
    }
}
