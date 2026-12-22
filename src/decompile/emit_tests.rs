//! Tests of the C-like emitter: the statement tree against the IR trace,
//! the shape of the text on hand-written control flow, and the citation of
//! every instruction.

use super::*;
use crate::decompile::calls::NoCallees;
use crate::decompile::eval::{self, HirError};
use crate::decompile::pipeline::{self, GraphSideInfo, Output};
use crate::decompile::profile;
use crate::decompile::ssa_build::BuildOptions;
use crate::decompile::ssa_build::tests::{absolute, location, read_bits};
use crate::decompile::ssa_build::tests::{
    add, based, block, branch, call, compare, constant, function, instruction, legacy_fixtures,
    load, read, shaped_fixtures, store, straight_line, write,
};
use crate::decompile::tokens::TokenKind;
use crate::ir::{CallConvention, Effect, FunctionIr, IrBlock, LiftStatus, Value};

pub(crate) fn side(format: &str, architecture: &str) -> GraphSideInfo {
    GraphSideInfo {
        format: format.to_owned(),
        architecture: architecture.to_owned(),
        ..GraphSideInfo::default()
    }
}

/// Run the native profile on IR as an image of the given kind.
pub(crate) fn run(ir: &FunctionIr, side: Option<GraphSideInfo>) -> Output {
    run_profile(ir, side, profile::native())
}

pub(crate) fn run_profile(
    ir: &FunctionIr,
    side: Option<GraphSideInfo>,
    profile: &'static profile::SemanticProfile,
) -> Output {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    pipeline::native(ir.clone(), side, profile, &options, &NoCallees)
}

pub(crate) fn text(output: &Output) -> String {
    output.decompilation.text()
}

fn mips_division_output(left: Value, right: Value, signed: bool) -> (FunctionIr, Output) {
    let write = |root, value| Effect::Write {
        destination: location(root, 0, 32),
        value,
        zero_extend_upper: false,
    };
    let divide = |remainder| Value::MipsDivide {
        left: Box::new(left.clone()),
        right: Box::new(right.clone()),
        signed,
        remainder,
    };
    let mut ir = straight_line(vec![
        instruction(
            0,
            LiftStatus::Partial,
            vec![
                write("mips_lo", divide(false)),
                write("mips_hi", divide(true)),
            ],
        ),
        instruction(
            4,
            LiftStatus::Exact,
            vec![write(
                "mips_r2",
                Value::Binary {
                    op: BinaryOp::Add,
                    left: Box::new(read_bits("mips_hi", 32)),
                    right: Box::new(read_bits("mips_r6", 32)),
                    bits: 32,
                },
            )],
        ),
        instruction(
            8,
            LiftStatus::Exact,
            vec![Effect::MipsReturn {
                target: read_bits("mips_r31", 32),
            }],
        ),
    ]);
    ir.schema_version = profile::current().ir_schema;
    let output = run_profile(&ir, Some(side("ps-x-exe", "mipsel")), profile::current());
    (ir, output)
}

#[test]
fn mips_divide_retains_signed_remainder_and_unrelated_state() {
    let divisor = Value::Constant { value: 7, bits: 32 };
    let (ir, output) = mips_division_output(read_bits("mips_r4", 32), divisor, true);
    let listing = text(&output);
    assert!(
        listing.contains("(int32_t)mips_r4 % (int32_t)7"),
        "{listing}"
    );
    assert!(listing.contains("+ mips_r6"), "{listing}");
    assert!(!listing.contains("__unmodeled_mips_"), "{listing}");
    assert_eq!(check_traces("MIPS known divisor", &ir, &output), 6);
}

#[test]
fn mips_divide_text_guards_only_possible_unqualified_inputs() {
    let (ir, output) =
        mips_division_output(read_bits("mips_r4", 32), read_bits("mips_r5", 32), true);
    let listing = text(&output);
    assert!(
        listing.contains("mips_r5 == 0 || (mips_r4 == 0x80000000 && mips_r5 == 0xffffffff)"),
        "{listing}"
    );
    assert!(
        listing.contains("? __unmodeled_mips_remainder"),
        "{listing}"
    );
    assert!(
        listing.contains(": (uint32_t)((int32_t)mips_r4 % (int32_t)mips_r5)"),
        "{listing}"
    );
    assert_eq!(check_traces("MIPS guarded divisor", &ir, &output), 6);
    check_citations("MIPS guarded divisor", &output);

    let word = |value| Value::Constant { value, bits: 32 };
    let (_, output) = mips_division_output(word(0x8000_0000), word(0xffff_ffff), true);
    let listing = text(&output);
    assert!(listing.contains("__unmodeled_mips_remainder"), "{listing}");
    assert!(!listing.contains('%'), "{listing}");
}

/// Compare the emitted tree with the IR on several seeds. Returns how many
/// seeds were compared; a seed is skipped only when the evaluator does not
/// model an effect the function uses.
pub(crate) fn check_traces(name: &str, ir: &FunctionIr, output: &Output) -> usize {
    let emitted = output
        .emitted
        .as_ref()
        .unwrap_or_else(|| panic!("{name}: the emitter fell back: {:?}", output.fallback));
    let function = output.ssa.hir().expect("a native profile keeps its HIR");
    let mut compared = 0;
    for seed in 1..=6 {
        let expected = match eval::run_ir_with_image(ir, seed, 64, &emitted.tree.image) {
            Ok(trace) => trace,
            Err(_) => continue,
        };
        let actual = match eval::run_tree(function, &emitted.tree, &emitted.calls, seed, 200_000) {
            Ok(trace) => trace,
            Err(HirError::Unmodeled(_)) => continue,
            Err(error) => panic!("{name} seed {seed}: {error:?}\n{}", text(output)),
        };
        if let Err(error) = eval::check_refines_tree(&expected, &actual) {
            panic!("{name} seed {seed}: {error}\n{}", text(output));
        }
        compared += 1;
    }
    compared
}

/// Every instruction is cited by a token or has a recorded fate that
/// needs none, checked on the stored document and the stored lines.
pub(crate) fn check_citations(name: &str, output: &Output) {
    let provenance = output
        .provenance
        .as_ref()
        .unwrap_or_else(|| panic!("{name}: no provenance document"));
    if let Some(address) = provenance.uncited(&output.decompilation.lines) {
        panic!(
            "{name}: instruction {address:#x} is neither cited nor recorded\n{}",
            text(output)
        );
    }
    for (number, line) in output.decompilation.lines.iter().enumerate() {
        let mut end = 0;
        for token in &line.tokens {
            let start = token.start as usize;
            assert!(
                start >= end && start + usize::from(token.len) <= line.text.len(),
                "{name} line {number}: token outside the line or overlapping: {:?}",
                line.text
            );
            end = start + usize::from(token.len);
            assert!(
                (token.origin as usize) < provenance.origins.len(),
                "{name} line {number}: token cites an origin set that is not stored"
            );
            // An operator or an intrinsic is always computed by some
            // instruction.
            if matches!(token.kind, TokenKind::Operator | TokenKind::Intrinsic) {
                assert!(
                    !provenance.members(token.origin).is_empty(),
                    "{name} line {number}: an operator cites no instruction: {:?}",
                    line.text
                );
            }
        }
    }
}

#[test]
fn emitted_tree_keeps_the_ir_trace_on_every_fixture() {
    let print = std::env::var("ZWORD_EMIT_PRINT").is_ok();
    let mut compared = 0;
    let mut functions = 0;
    for (name, ir) in legacy_fixtures().iter().chain(&shaped_fixtures()) {
        for image in [
            None,
            Some(side("pe", "x86_64")),
            Some(side("elf", "x86_64")),
        ] {
            let output = run(ir, image);
            if print {
                println!("== {name}\n{}", text(&output));
            }
            functions += 1;
            compared += check_traces(name, ir, &output);
            check_citations(name, &output);
        }
    }
    // 25 legacy and 3 shaped fixtures, three image kinds each.
    assert_eq!(functions, 84);
    // Every fixture the evaluator models is compared on all six seeds; the
    // floor keeps the loop from passing by skipping.
    assert!(compared >= 300, "only {compared} traces were compared");
}

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

fn sub1(root: &str) -> Effect {
    write(root, add(read(root), constant(u64::MAX)))
}

/// Run as a PE x86-64 image, check the trace on six seeds and the
/// citations, and return the text.
fn checked(name: &str, ir: &FunctionIr) -> (Output, String) {
    let output = run(ir, Some(side("pe", "x86_64")));
    assert_eq!(check_traces(name, ir, &output), 6, "{name}");
    check_citations(name, &output);
    let text = text(&output);
    (output, text)
}

/// `if (rcx < 5) rax = 2; else rax = 1; [0x1000] = rax; return rax;`
pub(crate) fn diamond() -> FunctionIr {
    function(vec![
        block(
            0,
            &[0x10, 2],
            vec![compare(read("rcx"), constant(5)), branch(0x10, Some("b"))],
        ),
        block(
            2,
            &[0x20],
            vec![write("rax", constant(1)), branch(0x20, None)],
        ),
        block(
            0x10,
            &[0x20],
            vec![write("rax", constant(2)), branch(0x20, None)],
        ),
        block(0x20, &[], vec![store(absolute(0x1000), read("rax")), ret()]),
    ])
}

#[test]
fn a_two_armed_branch_is_an_if_else_without_goto() {
    let (output, text) = checked("diamond", &diamond());
    // Written out by hand from the instructions: the taken arm of `jb`
    // sets 2, the other 1, and both reach the store.
    assert_eq!(
        text,
        "uint64_t sub_0(uint64_t rcx) {\n\
         \x20   uint64_t v1;\n\
         \x20   if (rcx < 5) {\n\
         \x20       v1 = 2;\n\
         \x20   } else {\n\
         \x20       v1 = 1;\n\
         \x20   }\n\
         \x20   *(uint64_t*)0x1000 = v1;\n\
         \x20   return v1;\n\
         }"
    );
    let stats = output.emitted.as_ref().unwrap().stats.tree;
    assert_eq!((stats.ifs, stats.loops, stats.gotos), (1, 0, 0));
    assert_eq!(output.decompilation.coverage.structured_diamonds, 1);
}

#[test]
fn a_compare_and_branch_is_one_relation_citing_both_instructions() {
    let (output, _) = checked("diamond", &diamond());
    let provenance = output.provenance.as_ref().unwrap();
    let line = output
        .decompilation
        .lines
        .iter()
        .find(|line| line.text == "    if (rcx < 5) {")
        .expect("the condition line");
    let cited = |text: &str| -> Vec<u64> {
        let token = line
            .tokens
            .iter()
            .find(|token| {
                let start = token.start as usize;
                line.text.get(start..start + usize::from(token.len)) == Some(text)
            })
            .unwrap_or_else(|| panic!("no token {text:?}"));
        provenance
            .members(token.origin)
            .iter()
            .map(|&instruction| provenance.instructions[instruction as usize].0)
            .collect()
    };
    // The compare is at address 0 and the conditional jump at 1.
    assert_eq!(cited("<"), [0, 1]);
    assert_eq!(cited("5"), [0]);
    assert_eq!(cited("if"), [1]);
    assert!(cited("rcx").is_empty());
    // The line's source is the lowest address it cites.
    assert_eq!(line.source.as_ref().map(|span| span.address), Some(0));
}

/// `rax = 0; while (rcx != 0) { rax += rcx; rcx -= 1; } return rax;`
pub(crate) fn while_loop() -> FunctionIr {
    function(vec![
        block(0, &[1], vec![write("rax", constant(0))]),
        block(
            1,
            &[0x10, 3],
            vec![compare(read("rcx"), constant(0)), branch(0x10, Some("e"))],
        ),
        block(
            3,
            &[1],
            vec![
                write("rax", add(read("rax"), read("rcx"))),
                sub1("rcx"),
                branch(1, None),
            ],
        ),
        block(0x10, &[], vec![ret()]),
    ])
}

#[test]
fn a_loop_tested_at_its_head_is_a_while_without_goto() {
    let (output, text) = checked("while", &while_loop());
    assert_eq!(
        text,
        "uint64_t sub_0(uint64_t rcx) {\n\
         \x20   uint64_t v1 = 0;\n\
         \x20   uint64_t v2 = rcx;\n\
         \x20   while (v2 != 0) {\n\
         \x20       v1 = v1 + v2;\n\
         \x20       v2 = v2 - 1;\n\
         \x20   }\n\
         \x20   return v1;\n\
         }"
    );
    let stats = output.emitted.as_ref().unwrap().stats.tree;
    assert_eq!((stats.loops, stats.gotos), (1, 0));
    // The jump back to the head has no text of its own: its fate says so.
    let provenance = output.provenance.as_ref().unwrap();
    let back_jump = provenance
        .instructions
        .iter()
        .find(|(address, _, _)| *address == 5)
        .expect("the jump at address 5");
    assert_eq!(back_jump.2, 8, "structured");
}

/// `rax = 0; do { rax += rcx; rcx -= 1; } while (<test>); return rax;`
pub(crate) fn latch_tested_loop(test: Effect, code: &str) -> FunctionIr {
    function(vec![
        block(0, &[1], vec![write("rax", constant(0))]),
        block(
            1,
            &[1, 5],
            vec![
                write("rax", add(read("rax"), read("rcx"))),
                sub1("rcx"),
                test,
                branch(1, Some(code)),
            ],
        ),
        block(5, &[], vec![ret()]),
    ])
}

#[test]
fn a_loop_tested_at_its_latch_is_a_do_while_without_goto() {
    // The loop runs again while the sum is below 100.
    let ir = latch_tested_loop(compare(read("rax"), constant(100)), "b");
    let (output, text) = checked("do-while", &ir);
    assert_eq!(
        text,
        "uint64_t sub_0(uint64_t rcx) {\n\
         \x20   uint64_t v1 = 0;\n\
         \x20   uint64_t v2 = rcx;\n\
         \x20   do {\n\
         \x20       v1 = v1 + v2;\n\
         \x20       v2 = v2 - 1;\n\
         \x20   } while (v1 < 0x64);\n\
         \x20   return v1;\n\
         }"
    );
    assert_eq!(output.emitted.as_ref().unwrap().stats.tree.gotos, 0);
}

#[test]
fn a_latch_test_on_the_value_before_its_update_keeps_the_update_after_the_test() {
    // `rcx -= 1; cmp rcx, 0; jne` is simplified to a test of the old
    // count against 1. The old count is still needed when the new one is
    // computed, so the two cannot share a variable: the test comes first
    // and the update follows it on the way back, with no goto.
    let ir = latch_tested_loop(compare(read("rcx"), constant(0)), "ne");
    let (_, text) = checked("count down", &ir);
    assert_eq!(
        text,
        "uint64_t sub_0(uint64_t rcx) {\n\
         \x20   uint64_t v1 = 0;\n\
         \x20   uint64_t v2 = rcx;\n\
         \x20   while (true) {\n\
         \x20       v1 = v1 + v2;\n\
         \x20       if (v2 == 1) break;\n\
         \x20       v2 = v2 - 1;\n\
         \x20   }\n\
         \x20   return v1;\n\
         }"
    );
}

#[test]
fn an_entry_that_is_a_loop_target_never_prints_a_jump_to_the_entry() {
    // The entry block is its own loop: the builder puts an empty block
    // before it, which the legacy renderer printed as `goto L_entry`.
    let ir = function(vec![
        block(
            0,
            &[0, 3],
            vec![
                sub1("rcx"),
                compare(read("rcx"), constant(0)),
                branch(0, Some("ne")),
            ],
        ),
        block(3, &[], vec![ret()]),
    ]);
    let (_, text) = checked("entry loop", &ir);
    assert!(!text.contains("L_entry"), "{text}");
    assert!(!text.contains("goto"), "{text}");
    assert!(text.contains("while ("), "{text}");
}

#[test]
fn nested_structure_stays_without_goto_and_keeps_its_trace() {
    // if (rcx != 0) { do { rax += rcx; if (rax < 9) rbx = rax; rcx -= 1; }
    // while (rcx != 0); } return rax;
    let ir = function(vec![
        block(
            0,
            &[0x30, 2],
            vec![compare(read("rcx"), constant(0)), branch(0x30, Some("e"))],
        ),
        block(
            2,
            &[0x10, 5],
            vec![
                write("rax", add(read("rax"), read("rcx"))),
                compare(read("rax"), constant(9)),
                branch(0x10, Some("ae")),
            ],
        ),
        block(
            5,
            &[0x10],
            vec![write("rbx", read("rax")), branch(0x10, None)],
        ),
        block(
            0x10,
            &[2, 0x13],
            vec![
                sub1("rcx"),
                compare(read("rcx"), constant(0)),
                branch(2, Some("ne")),
            ],
        ),
        block(0x13, &[0x30], vec![branch(0x30, None)]),
        block(0x30, &[], vec![store(absolute(0x1000), read("rbx")), ret()]),
    ]);
    let (output, text) = checked("nested", &ir);
    assert!(!text.contains("goto"), "{text}");
    assert!(text.contains("while ("), "{text}");
    let stats = output.emitted.as_ref().unwrap().stats.tree;
    assert_eq!(stats.loops, 1);
    assert!(stats.ifs >= 2, "{text}");
}

#[test]
fn a_loop_with_two_entries_falls_back_to_goto_and_keeps_its_trace() {
    // Blocks 2 and 0x20 jump to each other, and the entry reaches both:
    // neither dominates the other, so there is no loop header.
    let ir = function(vec![
        block(
            0,
            &[0x20, 2],
            vec![compare(read("rcx"), constant(0)), branch(0x20, Some("e"))],
        ),
        block(
            2,
            &[0x20],
            vec![
                write("rax", add(read("rax"), constant(1))),
                branch(0x20, None),
            ],
        ),
        block(
            0x20,
            &[2, 0x23],
            vec![
                sub1("rcx"),
                compare(read("rcx"), constant(5)),
                branch(2, Some("ne")),
            ],
        ),
        block(0x23, &[], vec![ret()]),
    ]);
    let (output, text) = checked("irreducible", &ir);
    assert!(text.contains("goto L_"), "{text}");
    let confidence = output.decompilation.confidence.as_ref().unwrap();
    assert!(confidence.unstructured_edges >= 1);
    // Every label a goto names is printed exactly once.
    for line in &output.decompilation.lines {
        if let Some(label) = line.text.trim().strip_prefix("goto ") {
            let label = format!("{}:", label.trim_end_matches(';'));
            let printed = output
                .decompilation
                .lines
                .iter()
                .filter(|line| line.text.trim() == label)
                .count();
            assert_eq!(printed, 1, "{label} in\n{text}");
        }
    }
}

#[test]
fn single_use_values_fold_into_one_statement() {
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write("rax", add(read("rcx"), constant(1))),
            write("rax", add(read("rax"), read("rdx"))),
            store(absolute(0x2000), read("rax")),
            write("rax", constant(0)),
            ret(),
        ],
    )]);
    let (_, text) = checked("fold", &ir);
    assert_eq!(
        text,
        "uint64_t sub_0(uint64_t rcx, uint64_t rdx) {\n\
         \x20   *(uint64_t*)0x2000 = rcx + 1 + rdx;\n\
         \x20   return 0;\n\
         }"
    );
}

#[test]
fn a_load_is_not_folded_past_a_store_or_a_call() {
    // The value loaded from 0x1000 is stored to 0x2000 after 0x1000 is
    // overwritten: the load has to be read into a variable first.
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write("rbx", load(absolute(0x1000))),
            store(absolute(0x1000), constant(5)),
            store(absolute(0x2000), read("rbx")),
            ret(),
        ],
    )]);
    let (_, text) = checked("load before store", &ir);
    assert_eq!(
        text,
        "void sub_0() {\n\
         \x20   uint64_t v1 = *(uint64_t*)0x1000;\n\
         \x20   *(uint64_t*)0x1000 = 5;\n\
         \x20   *(uint64_t*)0x2000 = v1;\n\
         }"
    );
    // The same across a call, which may write any memory. RBX is
    // preserved by the convention, so its value is still the load.
    let mut ir = function(vec![block(
        0,
        &[],
        vec![
            write("rbx", load(absolute(0x1000))),
            call(CallConvention::MicrosoftX64, None),
            store(absolute(0x2000), read("rbx")),
            ret(),
        ],
    )]);
    ir.blocks[0].instructions[1].status = LiftStatus::Partial;
    let (_, text) = checked("load before call", &ir);
    let load_at = text.find("v1 = *(uint64_t*)0x1000;").expect(&text);
    let call_at = text.find("sub_9000();").expect(&text);
    let store_at = text.find("*(uint64_t*)0x2000 = v1;").expect(&text);
    assert!(load_at < call_at && call_at < store_at, "{text}");
    // Without a memory write in between, the load folds into its reader.
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write("rbx", load(absolute(0x1000))),
            store(absolute(0x2000), read("rbx")),
            ret(),
        ],
    )]);
    let (_, text) = checked("load into store", &ir);
    assert!(
        text.contains("*(uint64_t*)0x2000 = *(uint64_t*)0x1000;"),
        "{text}"
    );
}

#[test]
fn a_folded_expression_is_bounded() {
    // Sixty loads summed into one register: far more than one expression
    // may hold.
    let mut effects = vec![write("rax", constant(0))];
    for index in 0..60 {
        effects.push(write(
            "rax",
            add(read("rax"), load(absolute(0x1000 + 8 * index))),
        ));
    }
    effects.push(store(absolute(0x8000), read("rax")));
    effects.push(ret());
    let ir = function(vec![block(0, &[], effects)]);
    let (output, text) = checked("bounded fold", &ir);
    let temporaries = text.matches("uint64_t v").count();
    assert!(temporaries >= 3, "{text}");
    // A load with its address is three tokens and an addition one: a tree
    // of at most 24 nodes cannot print more than 24 of either.
    for line in &output.decompilation.lines {
        assert!(line.text.matches("*(uint64_t*)").count() <= MAX_TREE_NODES as usize);
        assert!(
            line.tokens.len() <= 4 * MAX_TREE_NODES as usize,
            "{}",
            line.text
        );
    }
}

#[test]
fn values_swapped_around_a_loop_are_copied_as_one_parallel_assignment() {
    // rax = 1, rbx = 2; three times: swap them. The stores after the loop
    // see (2, 1): an odd number of swaps.
    let ir = function(vec![
        block(
            0,
            &[3],
            vec![
                write("rax", constant(1)),
                write("rbx", constant(2)),
                write("rcx", constant(3)),
            ],
        ),
        block(
            3,
            &[3, 9],
            vec![
                write("rdx", read("rax")),
                write("rax", read("rbx")),
                write("rbx", read("rdx")),
                sub1("rcx"),
                compare(read("rcx"), constant(0)),
                branch(3, Some("ne")),
            ],
        ),
        block(
            9,
            &[],
            vec![
                store(absolute(0x1000), read("rax")),
                store(absolute(0x1008), read("rbx")),
                ret(),
            ],
        ),
    ]);
    let (output, text) = checked("swap", &ir);
    let emitted = output.emitted.as_ref().unwrap();
    let function = output.ssa.hir().unwrap();
    let trace = eval::run_tree(function, &emitted.tree, &emitted.calls, 1, 10_000).unwrap();
    let stores: Vec<(u64, Option<u128>)> = trace
        .events
        .iter()
        .filter_map(|event| match event {
            eval::Event::Store { address, value, .. } => Some((*address, *value)),
            _ => None,
        })
        .collect();
    assert_eq!(stores, [(0x1000, Some(2)), (0x1008, Some(1))], "{text}");
}

#[test]
fn widths_are_explicit_and_inexact_operators_are_named_intrinsics() {
    use crate::decompile::ssa_build::tests::{location, memory, read_bits};
    use crate::ir::{BinaryOp, Value};

    let binary = |op: BinaryOp, left: Value, right: Value, bits: u16| Value::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits,
    };
    let narrow_store = |address: u64, value: Value, bits: u16| Effect::Write {
        destination: memory(absolute(address), bits),
        value,
        zero_extend_upper: false,
    };
    let ir = function(vec![
        IrBlock {
            start: 0,
            successors: vec![0x40, 9],
            instructions: [
                // An 8-bit sum: C would compute it as `int`.
                narrow_store(
                    0x2000,
                    binary(BinaryOp::Add, read_bits("rcx", 8), read_bits("rdx", 8), 8),
                    8,
                ),
                // A 32-bit sum zero-extended into the register, as every
                // 32-bit register write is.
                Effect::Write {
                    destination: location("rax", 0, 32),
                    value: binary(
                        BinaryOp::Add,
                        read_bits("rcx", 32),
                        read_bits("rdx", 32),
                        32,
                    ),
                    zero_extend_upper: true,
                },
                store(absolute(0x2008), read("rax")),
                // Shifts: by a constant below the width, and by a register.
                store(
                    absolute(0x2010),
                    binary(BinaryOp::X86ShiftLeft, read("rcx"), constant(3), 64),
                ),
                store(
                    absolute(0x2018),
                    binary(BinaryOp::X86ShiftLeft, read("rcx"), read_bits("r8", 8), 64),
                ),
                store(
                    absolute(0x2020),
                    binary(BinaryOp::RotateLeft, read("rcx"), constant(5), 64),
                ),
                // Adding a constant with the top bit set is a subtraction.
                store(absolute(0x2028), add(read("rcx"), constant(-5i64 as u64))),
                // A signed comparison against a negative constant.
                compare(read("rcx"), constant(-5i64 as u64)),
                branch(0x40, Some("l")),
            ]
            .into_iter()
            .enumerate()
            .map(|(index, effect)| instruction(index as u64, LiftStatus::Exact, vec![effect]))
            .collect(),
        },
        block(
            9,
            &[0x40],
            vec![store(absolute(0x2030), constant(1)), branch(0x40, None)],
        ),
        block(
            0x40,
            &[0x50, 0x42],
            vec![compare(read("rcx"), read("rdx")), branch(0x50, Some("g"))],
        ),
        block(
            0x42,
            &[0x50],
            vec![store(absolute(0x2038), constant(2)), branch(0x50, None)],
        ),
        // RAX is overwritten so that the 32-bit sum has one reader.
        block(0x50, &[], vec![write("rax", constant(0)), ret()]),
    ]);
    let (_, text) = checked("widths", &ir);
    for expected in [
        "*(uint8_t*)0x2000 = (uint8_t)((uint8_t)rcx + (uint8_t)rdx);",
        "*(uint64_t*)0x2008 = (uint64_t)((uint32_t)rcx + (uint32_t)rdx);",
        "*(uint64_t*)0x2010 = rcx << 3;",
        // The count is the low byte of R8, zero-extended by the lifter.
        "*(uint64_t*)0x2018 = __x86_shift_left64(rcx, (uint64_t)(uint8_t)r8);",
        "*(uint64_t*)0x2020 = __rotate_left64(rcx, 5);",
        "*(uint64_t*)0x2028 = rcx - 5;",
        // `jl` skips the store, so the store runs when rcx >= -5, signed.
        // A one-statement arm that declares nothing shares the `if` line.
        "if ((int64_t)rcx >= -5) *(uint64_t*)0x2030 = 1;",
        // `jg` skips the store: it runs when rcx <= rdx, signed.
        "if ((int64_t)rcx <= (int64_t)rdx) *(uint64_t*)0x2038 = 2;",
    ] {
        assert!(text.contains(expected), "missing {expected:?} in\n{text}");
    }
}

#[test]
fn an_assumed_call_is_counted_and_only_an_unknown_that_is_read_makes_a_function_partial() {
    use crate::decompile::DecompilationStatus;
    use crate::decompile::confidence::Confidence;

    let with_call = |effects: Vec<Effect>| {
        let mut ir = function(vec![block(0, &[], effects)]);
        ir.status = crate::analysis::AnalysisStatus::Partial;
        for instruction in &mut ir.blocks[0].instructions {
            if matches!(instruction.effects[0], Effect::AbiCall { .. }) {
                instruction.status = LiftStatus::Partial;
            }
        }
        ir
    };
    // No call, nothing unknown: complete without assumptions.
    let (output, _) = checked(
        "leaf",
        &function(vec![block(
            0,
            &[],
            vec![write("rax", add(read("rcx"), constant(1))), ret()],
        )]),
    );
    assert_eq!(output.decompilation.status, DecompilationStatus::Complete);
    let confidence = output.decompilation.confidence.as_ref().unwrap();
    assert_eq!(
        (
            confidence.abi_assumed_calls,
            confidence.alias_assumptions,
            confidence.live_unknown_values,
            confidence.min
        ),
        (0, 0, 0, Confidence::High)
    );

    // A call whose result is used: complete, under one assumption.
    let ir = with_call(vec![
        write("rcx", constant(1)),
        call(CallConvention::MicrosoftX64, None),
        write("rax", add(read("rax"), constant(2))),
        ret(),
    ]);
    let (output, text) = checked("call", &ir);
    assert_eq!(output.decompilation.status, DecompilationStatus::Complete);
    assert!(output.decompilation.unknowns.is_empty());
    let confidence = output.decompilation.confidence.as_ref().unwrap();
    assert_eq!(
        (confidence.abi_assumed_calls, confidence.min),
        (1, Confidence::Medium)
    );
    // The result is read once, by the return right after the call.
    assert!(text.contains("return sub_9000(1) + 2;"), "{text}");
    assert!(
        text.starts_with("// assumes: microsoft_x64 at 1 call"),
        "{text}"
    );

    // RCX is not preserved by the convention: reading it after the call
    // reads an unknown, which is printed and makes the function partial.
    let ir = with_call(vec![
        call(CallConvention::MicrosoftX64, None),
        store(absolute(0x2000), read("rcx")),
        ret(),
    ]);
    let (output, text) = checked("clobbered", &ir);
    assert_eq!(output.decompilation.status, DecompilationStatus::Partial);
    assert!(
        text.contains("*(uint64_t*)0x2000 = unknown_rcx_0;"),
        "{text}"
    );
    let confidence = output.decompilation.confidence.as_ref().unwrap();
    assert_eq!(
        (confidence.live_unknown_values, confidence.min),
        (1, Confidence::Low)
    );
    assert!(
        output
            .decompilation
            .unknowns
            .iter()
            .any(|unknown| unknown.reason == "1 unknown values are read")
    );
}

#[test]
fn a_register_save_nothing_reads_is_hidden_and_counted_as_an_assumption() {
    use crate::decompile::DecompilationStatus;

    // RBX is saved in the home space, used, and restored before the return.
    let saved = |extra: Vec<Effect>| {
        let mut effects = vec![
            store(based("rsp", 8), read("rbx")),
            write("rbx", add(read("rcx"), constant(1))),
            store(absolute(0x2000), read("rbx")),
        ];
        effects.extend(extra);
        effects.push(write("rbx", load(based("rsp", 8))));
        effects.push(ret());
        function(vec![block(0, &[], effects)])
    };
    let (output, text) = checked("hidden save", &saved(Vec::new()));
    assert_eq!(
        text,
        "// assumes: saves of rbx not shown\n\
         void sub_0(uint64_t rcx) {\n\
         \x20   *(uint64_t*)0x2000 = rcx + 1;\n\
         }"
    );
    assert_eq!(output.decompilation.status, DecompilationStatus::Complete);
    let confidence = output.decompilation.confidence.as_ref().unwrap();
    assert_eq!(confidence.alias_assumptions, 1);
    // The save at address 0 and the restore at address 3 are recorded as
    // not observed (fate code 7); neither is cited by a token.
    let provenance = output.provenance.as_ref().unwrap();
    let fates: Vec<(u64, u8)> = provenance
        .instructions
        .iter()
        .map(|&(address, _, fate)| (address, fate))
        .collect();
    assert_eq!(fates, [(0, 7), (1, 0), (2, 0), (3, 7), (4, 0)]);

    // Once something printed reads the slot, the save is a store like any
    // other and is shown.
    let (output, text) = checked(
        "visible save",
        &saved(vec![store(absolute(0x2008), load(based("rsp", 8)))]),
    );
    assert!(text.contains("*(uint64_t*)(rsp + 8) = rbx;"), "{text}");
    assert!(!text.contains("not shown"), "{text}");
    assert_eq!(
        output
            .decompilation
            .confidence
            .as_ref()
            .unwrap()
            .alias_assumptions,
        0
    );
}

#[test]
fn a_shared_bare_return_is_repeated_instead_of_jumped_to() {
    // Two paths leave through the bare return at 0x30 and a third through
    // a return with a store before it, so no block ends every path.
    let ir = function(vec![
        block(
            0,
            &[0x30, 2],
            vec![compare(read("rcx"), constant(0)), branch(0x30, Some("e"))],
        ),
        block(
            2,
            &[0x30, 4],
            vec![compare(read("rdx"), constant(0)), branch(0x30, Some("e"))],
        ),
        block(
            4,
            &[0x20],
            vec![store(absolute(0x2000), read("rcx")), branch(0x20, None)],
        ),
        block(0x20, &[], vec![store(absolute(0x2008), read("rdx")), ret()]),
        block(0x30, &[], vec![ret()]),
    ]);
    let (output, text) = checked("shared return", &ir);
    assert!(!text.contains("goto"), "{text}");
    // The bare return is copied under both early tests, and the two
    // copies print as one `||` condition; the long path returns on its
    // own.
    assert_eq!(
        text,
        "void sub_0(uint64_t rcx, uint64_t rdx) {\n\
         \x20   if (rcx == 0 || rdx == 0) return;\n\
         \x20   *(uint64_t*)0x2000 = rcx;\n\
         \x20   *(uint64_t*)0x2008 = rdx;\n\
         }"
    );
    let stats = output.emitted.as_ref().unwrap().stats.tree;
    // The first test's arm is the return itself; the second's is a copy.
    assert_eq!((stats.gotos, stats.repeated_returns), (0, 1), "{text}");
}

#[test]
fn random_programs_keep_their_trace_through_the_emitter() {
    use crate::decompile::dom::tests::Rng;
    use crate::decompile::ssa_build::tests::Generator;

    let mut generator = Generator {
        rng: Rng(0x0e31_7e57),
    };
    let (mut compared, mut gotos, mut structured) = (0, 0, 0);
    for round in 0..300 {
        let ir = generator.function();
        let name = format!("random program {round}");
        let output = run(&ir, Some(side("elf", "x86_64")));
        compared += check_traces(&name, &ir, &output);
        check_citations(&name, &output);
        let stats = output.emitted.as_ref().unwrap().stats.tree;
        gotos += stats.gotos;
        structured += stats.ifs + stats.loops;
    }
    eprintln!("compared {compared}, gotos {gotos}, ifs and loops {structured}");
    // 300 programs on six seeds each; the evaluator models nearly all.
    assert!(compared >= 1_500, "{compared}");
    assert!(structured > 0);
}

#[test]
fn a_signed_comparison_prints_its_constant_at_a_signed_type() {
    use crate::decompile::emit_text::signed_literal;

    // C gives a hexadecimal literal the first of int, unsigned int, long
    // long and unsigned long long that holds it, and negating an unsigned
    // literal stays unsigned: `-0x80000000` is 2147483648u, and compared
    // with an `int64_t` it is +2147483648. The spellings below are signed
    // at the width of the comparison.
    for (constant, bits, expected) in [
        (0xffff_ffff_ffff_fff8u128, 64u16, "-8"),
        (0xffff_ffff_8000_0001, 64, "-0x7fffffff"),
        (0xffff_ffff_8000_0000, 64, "-(int64_t)0x80000000"),
        (0xffff_ffff_0000_0001, 64, "-(int64_t)0xffffffff"),
        (0xffff_ffff_0000_0000, 64, "-0x100000000"),
        (0x8000_0000_0000_0000, 64, "INT64_MIN"),
        (0x8000_0000_0000_0001, 64, "-0x7fffffffffffffff"),
        (0x7fff_ffff_ffff_ffff, 64, "0x7fffffffffffffff"),
        (0x8000_0000, 64, "0x80000000"),
        (0x8000_0000, 32, "INT32_MIN"),
        (0x8000_0001, 32, "-0x7fffffff"),
        (0xffff_ffff, 32, "-1"),
        (0x7fff_ffff, 32, "0x7fffffff"),
        // Narrower operands are promoted to `int`, which holds these.
        (0x8000, 16, "-0x8000"),
        (0x80, 8, "-0x80"),
        (0xff, 8, "-1"),
    ] {
        assert_eq!(
            signed_literal(constant, bits),
            expected,
            "{constant:#x} at {bits}"
        );
    }
    // In the text: the loop runs again while the sum is below the
    // constant, as a signed comparison.
    for (constant_value, expected) in [
        (
            0xffff_ffff_8000_0000u64,
            "} while ((int64_t)v1 < -(int64_t)0x80000000);",
        ),
        (0x8000_0000_0000_0000, "} while ((int64_t)v1 < INT64_MIN);"),
        (0xffff_ffff_ffff_ff9c, "} while ((int64_t)v1 < -0x64);"),
    ] {
        let ir = latch_tested_loop(compare(read("rax"), constant(constant_value)), "l");
        let (_, text) = checked("signed constant", &ir);
        assert!(text.contains(expected), "{text}");
    }
}

#[test]
fn a_selection_between_two_literals_states_its_width() {
    use crate::ir::{BinaryOp, SelectCondition, Value};

    // `rax = rcx < 5 ? 2 : 1; rax <<= 40`. In C `(c ? 2 : 1)` is an
    // `int`, and shifting an `int` by 40 is not the 64-bit shift the
    // function performs: the selection is cast to its width first.
    let exact = |address, effect| instruction(address, LiftStatus::Exact, vec![effect]);
    let mut ir = straight_line(vec![
        exact(0, compare(read("rcx"), constant(5))),
        exact(
            1,
            write(
                "rax",
                Value::Select {
                    condition: SelectCondition::X86 {
                        code: "b".to_owned(),
                    },
                    when_true: Box::new(constant(2)),
                    when_false: Box::new(constant(1)),
                    bits: 64,
                },
            ),
        ),
        exact(
            2,
            write(
                "rax",
                Value::Binary {
                    op: BinaryOp::ShiftLeft,
                    left: Box::new(read("rax")),
                    right: Box::new(constant(40)),
                    bits: 64,
                },
            ),
        ),
        exact(3, ret()),
    ]);
    ir.status = crate::analysis::AnalysisStatus::Complete;
    let (_, text) = checked("literal selection", &ir);
    assert!(
        text.contains("return (uint64_t)(rcx < 5 ? 2 : 1) << 0x28;"),
        "{text}"
    );
    // An arm that has a type of its own needs no cast: `rcx < 5 ? rdx : 1`
    // is a `uint64_t` by the conversions of the conditional operator.
    let mut ir = straight_line(vec![
        exact(0, compare(read("rcx"), constant(5))),
        exact(
            1,
            write(
                "rax",
                Value::Select {
                    condition: SelectCondition::X86 {
                        code: "b".to_owned(),
                    },
                    when_true: Box::new(read("rdx")),
                    when_false: Box::new(constant(1)),
                    bits: 64,
                },
            ),
        ),
        exact(2, ret()),
    ]);
    ir.status = crate::analysis::AnalysisStatus::Complete;
    let (_, text) = checked("typed selection", &ir);
    assert!(text.contains("return rcx < 5 ? rdx : 1;"), "{text}");
}

#[test]
fn a_variable_named_outside_the_block_that_assigns_it_is_declared_at_the_top() {
    // `do { r = f(); if (r != 0) break; g(1); } while (true); return r;`
    // The result of `f` is assigned inside the loop and returned after
    // it. Declared where it is assigned, the name would be out of scope
    // at the return.
    let ir = function(vec![
        block(
            0,
            &[0x10, 3],
            vec![
                call(CallConvention::MicrosoftX64, None),
                compare(read("rax"), constant(0)),
                branch(0x10, Some("ne")),
            ],
        ),
        block(
            3,
            &[0],
            vec![
                write("rcx", constant(1)),
                call(CallConvention::MicrosoftX64, None),
                branch(0, None),
            ],
        ),
        block(0x10, &[], vec![ret()]),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    check_citations("escaping variable", &output);
    assert!(check_traces("escaping variable", &ir, &output) > 0);
    // No argument register is read. At the top of the loop each one is
    // its entry value on the way in and unknown after the second call,
    // and the first call shows none of them: that join is not a use, so
    // the function has no parameters.
    assert!(
        output.emitted.as_ref().unwrap().summary.params.is_empty(),
        "{:?}",
        output.emitted.as_ref().unwrap().summary.params
    );
    let text = text(&output);
    assert_eq!(
        text,
        "// assumes: microsoft_x64 at 2 calls with inferred arguments\n\
         uint64_t sub_0() {\n\
         \x20   uint64_t v1;\n\
         \x20   while (true) {\n\
         \x20       v1 = sub_9000();\n\
         \x20       if (v1 != 0) break;\n\
         \x20       sub_9000(1);\n\
         \x20   }\n\
         \x20   return v1;\n\
         }"
    );
}

/// Every variable of a printed function is named only inside the block
/// that declares it: a line `<type> vN = ...;` or `<type> vN, ...;`
/// declares, braces open and close blocks.
fn assert_declarations_are_in_scope(name: &str, text: &str) {
    let mut scopes: Vec<Vec<String>> = vec![Vec::new()];
    for line in text
        .lines()
        .skip_while(|line| line.starts_with("//"))
        .skip(1)
    {
        let body = line.trim();
        if body.starts_with('}') {
            // The last line closes the function body itself.
            scopes.pop();
        }
        let words: Vec<&str> = body
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|word| !word.is_empty())
            .collect();
        let is_type = |word: &str| {
            word == "bool"
                || word == "flags_t"
                || (word.starts_with("uint") && word.ends_with("_t"))
        };
        let is_variable = |word: &str| {
            word.len() > 1
                && word.starts_with('v')
                && word[1..].bytes().all(|byte| byte.is_ascii_digit())
        };
        // A declaration starts the line with a type that a variable
        // follows; a cast is followed by a bracket instead.
        let declares = words.len() >= 2
            && is_type(words[0])
            && is_variable(words[1])
            && body.starts_with(words[0])
            && body[words[0].len()..].starts_with(' ');
        if declares {
            let list = !body.contains('=');
            let declared: Vec<String> = if list {
                words[1..]
                    .iter()
                    .filter(|word| is_variable(word))
                    .map(|word| (*word).to_owned())
                    .collect()
            } else {
                vec![words[1].to_owned()]
            };
            scopes.last_mut().unwrap().extend(declared);
        }
        for word in words.iter().filter(|word| is_variable(word)) {
            assert!(
                scopes.iter().flatten().any(|known| known == word),
                "{name}: {word} is named outside the block that declares it in {body:?}\n{text}"
            );
        }
        if body.ends_with('{') {
            scopes.push(Vec::new());
        }
    }
}

#[test]
fn every_variable_is_named_inside_the_block_that_declares_it() {
    use crate::decompile::dom::tests::Rng;
    use crate::decompile::ssa_build::tests::Generator;

    let mut checked = 0;
    for (name, ir) in legacy_fixtures().into_iter().chain(shaped_fixtures()) {
        for (format, architecture) in [("pe", "x86_64"), ("elf", "x86_64")] {
            let output = run(&ir, Some(side(format, architecture)));
            if output.emitted.is_some() {
                assert_declarations_are_in_scope(&name, &text(&output));
                checked += 1;
            }
        }
    }
    let mut generator = Generator {
        rng: Rng(0x5c09_e5ed),
    };
    for round in 0..300 {
        let ir = generator.function();
        let output = run(&ir, Some(side("pe", "x86_64")));
        if output.emitted.is_some() {
            assert_declarations_are_in_scope(&format!("random program {round}"), &text(&output));
            checked += 1;
        }
    }
    assert!(checked > 300, "{checked}");
}

/// `if (rcx == 0 || rdx == 0) return 1; [0x1000] = rcx; return 0;`
fn early_return_or() -> FunctionIr {
    function(vec![
        block(
            0,
            &[0x20, 2],
            vec![compare(read("rcx"), constant(0)), branch(0x20, Some("e"))],
        ),
        block(
            2,
            &[0x20, 4],
            vec![compare(read("rdx"), constant(0)), branch(0x20, Some("e"))],
        ),
        block(
            4,
            &[],
            vec![
                store(absolute(0x1000), read("rcx")),
                write("rax", constant(0)),
                ret(),
            ],
        ),
        block(0x20, &[], vec![write("rax", constant(1)), ret()]),
    ])
}

#[test]
fn two_tests_that_leave_by_one_return_print_as_one_or_condition() {
    let (output, text) = checked("early return or", &early_return_or());
    // Written from the instructions: `je` to the block that returns 1 is
    // taken when RCX is zero and, failing that, when RDX is zero. Every
    // other path stores RCX and returns 0. The return is copied under each
    // test, so no `goto` remains, and the two copies print once.
    assert_eq!(
        text,
        "uint64_t sub_0(uint64_t rcx, uint64_t rdx) {\n\
         \x20   if (rcx == 0 || rdx == 0) return 1;\n\
         \x20   *(uint64_t*)0x1000 = rcx;\n\
         \x20   return 0;\n\
         }"
    );
    assert_eq!(output.emitted.as_ref().unwrap().stats.tree.gotos, 0);
}

/// Nine stores of a register to 0x1000, 0x1008, ... and a return: a block
/// too long to copy, so paths that reach it must meet there.
fn long_end(register: &str) -> Vec<Effect> {
    let mut effects: Vec<Effect> = (0..9u64)
        .map(|slot| store(absolute(0x1000 + slot * 8), read(register)))
        .collect();
    effects.push(ret());
    effects
}

fn assert_long_end(text: &str, value: &str) {
    for slot in 0..9u64 {
        let store = format!("    *(uint64_t*)0x{:x} = {value};\n", 0x1000 + slot * 8);
        assert!(text.contains(&store), "missing {store:?} in\n{text}");
    }
}

#[test]
fn nested_tests_without_else_print_as_one_and_condition() {
    // `if (rcx < 5 && rdx < 7) [0x2000] = 1;` and then the long end:
    // `jae` skips the store unless both are below their bounds.
    let ir = function(vec![
        block(
            0,
            &[0x20, 2],
            vec![compare(read("rcx"), constant(5)), branch(0x20, Some("ae"))],
        ),
        block(
            2,
            &[0x20, 4],
            vec![compare(read("rdx"), constant(7)), branch(0x20, Some("ae"))],
        ),
        block(
            4,
            &[0x20],
            vec![store(absolute(0x2000), constant(1)), branch(0x20, None)],
        ),
        block(0x20, &[], long_end("rcx")),
    ]);
    let (output, text) = checked("and", &ir);
    let expected = "void sub_0(uint64_t rcx, uint64_t rdx) {\n\
         \x20   if (rcx < 5 && rdx < 7) *(uint64_t*)0x2000 = 1;\n";
    assert!(text.starts_with(expected), "{text}");
    assert_long_end(&text, "rcx");
    // The `void` function's last `return;` is its closing brace.
    assert!(text.ends_with("    *(uint64_t*)0x1040 = rcx;\n}"), "{text}");
    assert_eq!(output.emitted.as_ref().unwrap().stats.tree.gotos, 0);
}

#[test]
fn a_shared_arm_of_several_statements_prints_once_under_an_or_condition() {
    // Both tests lead to the same two stores and the return; the other
    // path stores RDX instead. The two stores are copied under the second
    // test and print once.
    let ir = function(vec![
        block(
            0,
            &[0x20, 2],
            vec![compare(read("rcx"), constant(0)), branch(0x20, Some("e"))],
        ),
        block(
            2,
            &[0x20, 4],
            vec![compare(read("rdx"), constant(0)), branch(0x20, Some("e"))],
        ),
        block(
            4,
            &[0x30],
            vec![store(absolute(0x1008), read("rdx")), branch(0x30, None)],
        ),
        block(
            0x20,
            &[0x30],
            vec![
                store(absolute(0x1000), read("rcx")),
                store(absolute(0x1010), read("rcx")),
                branch(0x30, None),
            ],
        ),
        block(0x30, &[], vec![ret()]),
    ]);
    let (output, text) = checked("shared arm", &ir);
    assert_eq!(
        text,
        "void sub_0(uint64_t rcx, uint64_t rdx) {\n\
         \x20   if (rcx == 0 || rdx == 0) {\n\
         \x20       *(uint64_t*)0x1000 = rcx;\n\
         \x20       *(uint64_t*)0x1010 = rcx;\n\
         \x20       return;\n\
         \x20   }\n\
         \x20   *(uint64_t*)0x1008 = rdx;\n\
         }"
    );
    let stats = output.emitted.as_ref().unwrap().stats.tree;
    assert_eq!(stats.gotos, 0);
    assert!(stats.duplicated_tails > 0, "{stats:?}");
}

#[test]
fn a_loop_whose_exits_meet_later_breaks_after_each_exit_block() {
    // `while (true) { if (rcx == 0) { rax = 1; break; } rcx -= 1;
    // if (rcx == 5) { rax = 2; break; } }` and then the long end, which
    // both exits reach by `break`.
    let ir = function(vec![
        block(0, &[0x10], vec![branch(0x10, None)]),
        block(
            0x10,
            &[0x30, 0x12],
            vec![compare(read("rcx"), constant(0)), branch(0x30, Some("e"))],
        ),
        block(
            0x12,
            &[0x10, 0x15],
            vec![
                sub1("rcx"),
                compare(read("rcx"), constant(5)),
                branch(0x10, Some("ne")),
            ],
        ),
        block(
            0x15,
            &[0x40],
            vec![write("rax", constant(2)), branch(0x40, None)],
        ),
        block(
            0x30,
            &[0x40],
            vec![write("rax", constant(1)), branch(0x40, None)],
        ),
        block(0x40, &[], long_end("rax")),
    ]);
    let (output, text) = checked("loop exits", &ir);
    // The decrement and the test of the new count are one comparison of
    // the old count with 6; the decrement follows on the way back.
    let expected = "uint64_t sub_0(uint64_t rcx) {\n\
         \x20   uint64_t v2;\n\
         \x20   uint64_t v1 = rcx;\n\
         \x20   while (true) {\n\
         \x20       if (v1 == 0) {\n\
         \x20           v2 = 1;\n\
         \x20           break;\n\
         \x20       }\n\
         \x20       if (v1 == 6) {\n\
         \x20           v2 = 2;\n\
         \x20           break;\n\
         \x20       }\n\
         \x20       v1 = v1 - 1;\n\
         \x20   }\n";
    assert!(text.starts_with(expected), "{text}");
    assert_long_end(&text, "v2");
    assert!(text.ends_with("    return v2;\n}"), "{text}");
    let stats = output.emitted.as_ref().unwrap().stats.tree;
    assert_eq!((stats.loops, stats.gotos, stats.breaks), (1, 0, 2));
}

#[test]
fn copies_of_tails_and_regions_keep_the_ir_trace_on_random_programs() {
    use crate::decompile::dom::tests::Rng;
    use crate::decompile::ssa_build::tests::Generator;

    let mut generator = Generator {
        rng: Rng(0x7a11_c0de),
    };
    let (mut compared, mut copied) = (0, 0);
    for round in 0..400 {
        let ir = generator.function();
        let output = run(&ir, Some(side("pe", "x86_64")));
        if output.emitted.is_none() {
            continue;
        }
        let name = format!("random program {round}");
        compared += check_traces(&name, &ir, &output);
        check_citations(&name, &output);
        let stats = output.emitted.as_ref().unwrap().stats.tree;
        copied += stats.duplicated_tails + stats.duplicated_blocks + stats.repeated_returns;
    }
    // The floors keep the loop from passing by skipping everything.
    assert!(compared > 1_000, "only {compared} traces were compared");
    assert!(copied > 20, "only {copied} copies were made");
}

/// Fail when a line of `text` follows a statement that never falls
/// through, at the same depth, and is not a label, the end of the block,
/// or a loop that a jump enters through a label right inside it: such a
/// line can never run where it is printed.
fn assert_nothing_follows_a_jump(name: &str, text: &str) {
    let lines: Vec<&str> = text.lines().collect();
    let indent = |line: &str| line.len() - line.trim_start().len();
    for (index, pair) in lines.windows(2).enumerate() {
        let (jump, next) = (pair[0].trim(), pair[1].trim());
        let leaves = jump.starts_with("return")
            || jump.starts_with("goto ")
            || jump == "break;"
            || jump == "continue;"
            || jump.starts_with("__trap(");
        if !leaves || indent(pair[0]) != indent(pair[1]) {
            continue;
        }
        if next.starts_with('}') || (next.starts_with("L_") && next.ends_with(':')) {
            continue;
        }
        let entered = (next.starts_with("while") || next.starts_with("do"))
            && lines
                .get(index + 2)
                .is_some_and(|line| line.trim().starts_with("L_"));
        assert!(
            entered,
            "{name}: {next:?} never runs after {jump:?}:\n{text}"
        );
    }
}

#[test]
fn no_statement_is_printed_where_control_never_reaches_it() {
    use crate::decompile::dom::tests::Rng;
    use crate::decompile::ssa_build::tests::Generator;

    let mut checked = 0;
    for (name, ir) in legacy_fixtures().into_iter().chain(shaped_fixtures()) {
        let output = run(&ir, Some(side("pe", "x86_64")));
        if output.emitted.is_some() {
            assert_nothing_follows_a_jump(&name, &text(&output));
            checked += 1;
        }
    }
    for seed in [0x7a11_c0de, 0x5c09_e5ed, 0xdead_10cc] {
        let mut generator = Generator { rng: Rng(seed) };
        for round in 0..400 {
            let ir = generator.function();
            let output = run(&ir, Some(side("pe", "x86_64")));
            if output.emitted.is_some() {
                let name = format!("random program {seed:#x}/{round}");
                assert_nothing_follows_a_jump(&name, &text(&output));
                checked += 1;
            }
        }
    }
    assert!(checked > 1_000, "{checked}");
}

#[test]
fn a_join_that_both_arms_copied_is_not_laid_out_again_after_them() {
    // A loop left for X when RCX is zero and for P when the decremented
    // count is 5; both reach the long end E. X tests RDX and runs T1 or T2,
    // each of which goes on to J (five stores, too long to repeat as a
    // short block) and then to E:
    //   0x00 jmp H; H: cmp rcx, 0; je X; L: dec rcx; cmp rcx, 5; jne H;
    //   P: rax = 2; jmp E; X: cmp rdx, 0; je T1; T2: [0x3000] = 1; jmp J;
    //   T1: [0x3008] = 2; jmp J; J: five stores, rax = 1; jmp E; E: ...
    // Laid out where the loop leaves for X, each arm of X's test carries
    // its own copy of J and a `break`. J must run once on each path, so it
    // is printed twice, and nothing may follow the two arms: a third copy
    // there could never run.
    let mut j: Vec<Effect> = (0..5u64)
        .map(|slot| store(absolute(0x3100 + slot * 8), read("rdx")))
        .collect();
    j.push(write("rax", constant(1)));
    j.push(branch(0x40, None));
    let ir = function(vec![
        block(0, &[0x10], vec![branch(0x10, None)]),
        block(
            0x10,
            &[0x30, 0x12],
            vec![compare(read("rcx"), constant(0)), branch(0x30, Some("e"))],
        ),
        block(
            0x12,
            &[0x10, 0x15],
            vec![
                sub1("rcx"),
                compare(read("rcx"), constant(5)),
                branch(0x10, Some("ne")),
            ],
        ),
        block(
            0x15,
            &[0x40],
            vec![write("rax", constant(2)), branch(0x40, None)],
        ),
        block(
            0x30,
            &[0x34, 0x32],
            vec![compare(read("rdx"), constant(0)), branch(0x34, Some("e"))],
        ),
        block(
            0x32,
            &[0x38],
            vec![store(absolute(0x3000), constant(1)), branch(0x38, None)],
        ),
        block(
            0x34,
            &[0x38],
            vec![store(absolute(0x3008), constant(2)), branch(0x38, None)],
        ),
        block(0x38, &[0x40], j),
        block(0x40, &[], long_end("rax")),
    ]);
    let (output, text) = checked("copied join", &ir);
    assert_nothing_follows_a_jump("copied join", &text);
    for slot in 0..5u64 {
        let store = format!("*(uint64_t*)0x{:x} = rdx;", 0x3100 + slot * 8);
        assert_eq!(
            text.matches(&store).count(),
            2,
            "{store:?} in
{text}"
        );
    }
    assert_long_end(&text, "v2");
    assert_eq!(
        output.emitted.as_ref().unwrap().stats.tree.gotos,
        0,
        "{text}"
    );
}

#[test]
fn aapcs64_d8_prologue_save_is_hidden_only_when_cleanups_enabled_and_restored() {
    use crate::ir::Effect;
    let d8_extract = || Value::Read {
        location: Box::new(location("v8", 0, 64)),
    };
    let ret = || Effect::Return { stack_pop_bytes: 0 };
    // Restored save at sp - 0x10 before normal return (even when simplify drops dead restore).
    let restored_ir = function(vec![block(
        0,
        &[],
        vec![
            store(based("sp", -0x10), d8_extract()),
            store(absolute(0x2000), constant(42)),
            Effect::Write {
                destination: location("v8", 0, 64),
                value: load(based("sp", -0x10)),
                zero_extend_upper: false,
            },
            ret(),
        ],
    )]);
    let legacy = run(&restored_ir, Some(side("elf", "aarch64")));
    let legacy_text = text(&legacy);
    assert!(legacy_text.contains("v8"), "{legacy_text}");

    let cleaned = run_profile(
        &restored_ir,
        Some(side("elf", "aarch64")),
        profile::with_native_cleanups(profile::native()),
    );
    let cleaned_text = text(&cleaned);
    assert!(cleaned_text.contains("saves of d8"), "{cleaned_text}");
    assert!(
        cleaned_text
            .lines()
            .filter(|l| !l.starts_with("//"))
            .all(|l| !l.contains("local_10") && !l.contains("v8")),
        "{cleaned_text}"
    );

    // Unrestored save at sp - 0x10 must stay visible.
    let unrestored_ir = function(vec![block(
        0,
        &[],
        vec![
            store(based("sp", -0x10), d8_extract()),
            store(absolute(0x2000), constant(42)),
            ret(),
        ],
    )]);
    let unrestored = run_profile(
        &unrestored_ir,
        Some(side("elf", "aarch64")),
        profile::with_native_cleanups(profile::native()),
    );
    let unrestored_text = text(&unrestored);
    assert!(!unrestored_text.contains("saves of d8"), "{unrestored_text}");
    assert!(unrestored_text.contains("v8"), "{unrestored_text}");

    // Real AArch64 IR restores `ldr d8, ...` via zero-extending `Value::Extend` into 128-bit `v8`.
    let zero_extended_restore = function(vec![block(
        0,
        &[],
        vec![
            store(based("sp", -0x10), d8_extract()),
            store(absolute(0x2000), constant(42)),
            Effect::Write {
                destination: location("v8", 0, 128),
                value: Value::Extend {
                    value: Box::new(load(based("sp", -0x10))),
                    bits: 128,
                    signed: false,
                },
                zero_extend_upper: false,
            },
            ret(),
        ],
    )]);
    let ext_legacy = text(&run(&zero_extended_restore, Some(side("elf", "aarch64"))));
    assert!(ext_legacy.contains("v8"), "{ext_legacy}");
    let ext_cleaned = text(&run_profile(
        &zero_extended_restore,
        Some(side("elf", "aarch64")),
        profile::with_native_cleanups(profile::native()),
    ));
    assert!(ext_cleaned.contains("saves of d8"), "{ext_cleaned}");
    assert!(
        ext_cleaned
            .lines()
            .filter(|l| !l.starts_with("//"))
            .all(|l| !l.contains("local_10") && !l.contains("v8")),
        "{ext_cleaned}"
    );
}
