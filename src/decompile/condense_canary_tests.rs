//! Tests of the stack canary pass on hand-written x86-64 System V code.

use crate::decompile::emit::tests::{check_citations, check_traces, run, run_profile, side, text};
use crate::decompile::profile;
use crate::decompile::ssa_build::tests::{
    absolute, add, based, block, branch, compare, constant, function, load, read, store, write,
};
use crate::decompile::structure_check::{self, TextCheck};
use crate::ir::{
    Aarch64Condition, Aarch64SystemOp, BinaryOp, Effect, EffectiveAddress,
    EffectiveAddressParts, FlagRule, FunctionIr, RegisterSlice, Value,
};

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

/// `fs:[0x28]`, the System V x86-64 stack guard.
fn guard() -> EffectiveAddress {
    EffectiveAddress::from(EffectiveAddressParts {
        segment: Some("fs".to_owned()),
        absolute: None,
        displacement: 0x28,
        ..absolute(0).into_parts()
    })
}

/// A protected function: the prologue copies the guard to `rsp - 0x10`,
/// the body stores `rdi` to `0x2000`, the epilogue compares the copy with
/// the guard and goes to a block that stores 1 to `0x3000` when they
/// differ (where `__stack_chk_fail` would be called).
fn protected(check: Effect) -> FunctionIr {
    function(vec![
        block(
            0,
            &[0x20, 6],
            vec![
                write("rax", load(guard())),
                store(based("rsp", -0x10), read("rax")),
                store(absolute(0x2000), read("rdi")),
                write("rdx", load(based("rsp", -0x10))),
                check,
                branch(0x20, Some("ne")),
            ],
        ),
        block(6, &[], vec![write("rax", constant(5)), ret()]),
        block(
            0x20,
            &[],
            vec![
                store(absolute(0x3000), constant(1)),
                write("rax", constant(0)),
                ret(),
            ],
        ),
    ])
}

#[test]
fn an_intact_canary_check_is_folded_and_its_copy_is_not_printed() {
    let ir = protected(compare(read("rdx"), load(guard())));
    let output = run(&ir, Some(side("elf", "x86_64")));
    check_citations("canary", &output);
    // The IR's own run keeps the canary intact: the tree matches it.
    assert!(check_traces("canary", &ir, &output) > 0);
    match structure_check::check(&ir, &output, 1..9) {
        TextCheck::Passed { compared } => assert!(compared > 0),
        other => panic!("{other:?}\n{}", text(&output)),
    }
    let printed = text(&output);
    assert_eq!(
        printed,
        "// assumes: the stack canary at fs:0x28 is intact: its copy in the frame and its checks are not shown\n\
         uint64_t sub_0(uint64_t rdi) {\n\
         \x20   *(uint64_t*)0x2000 = rdi;\n\
         \x20   return 5;\n\
         }"
    );
    // The block reached when the canary differs is gone from the HIR; the
    // IR keeps it, and the check, whole.
    let function = output.ssa.hir().unwrap();
    assert_eq!(output.ir.blocks.len(), 3);
    assert!(
        function.blocks.iter().all(|block| block.start != 0x20),
        "{:?}",
        function
            .blocks
            .iter()
            .map(|block| block.start)
            .collect::<Vec<_>>()
    );
}

#[test]
fn a_canary_slot_read_elsewhere_keeps_every_check() {
    // The copy is also stored to 0x2008: the reload has another reader,
    // so nothing is folded and the text shows the check.
    let mut ir = protected(compare(read("rdx"), load(guard())));
    ir.blocks[1] = block(
        6,
        &[],
        vec![
            store(absolute(0x2008), read("rdx")),
            write("rax", constant(5)),
            ret(),
        ],
    );
    let output = run(&ir, Some(side("elf", "x86_64")));
    assert!(check_traces("canary read", &ir, &output) > 0);
    let printed = text(&output);
    assert!(printed.contains("fs_base + 0x28"), "{printed}");
    assert!(!printed.contains("stack canary"), "{printed}");
}

#[test]
fn a_comparison_with_another_slot_is_not_a_canary_check() {
    // The reload comes from `rsp - 0x18`, which the guard was not copied
    // to.
    let ir = function(vec![
        block(
            0,
            &[0x20, 6],
            vec![
                write("rax", load(guard())),
                store(based("rsp", -0x10), read("rax")),
                store(based("rsp", -0x18), read("rdi")),
                write("rdx", load(based("rsp", -0x18))),
                compare(read("rdx"), load(guard())),
                branch(0x20, Some("ne")),
            ],
        ),
        block(6, &[], vec![write("rax", constant(5)), ret()]),
        block(0x20, &[], vec![write("rax", constant(0)), ret()]),
    ]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    assert!(check_traces("other slot", &ir, &output) > 0);
    let printed = text(&output);
    assert!(printed.contains("fs_base + 0x28"), "{printed}");
}

#[test]
fn more_guard_copies_than_a_protected_frame_makes_fold_nothing() {
    // Five copies of the guard into five slots (a protected frame makes
    // one): the pass leaves the function alone and the check is printed.
    let mut prologue: Vec<Effect> = Vec::new();
    for index in 0..5i64 {
        prologue.push(write("rax", load(guard())));
        prologue.push(store(based("rsp", -0x10 - 8 * index), read("rax")));
    }
    prologue.extend([
        write("rdx", load(based("rsp", -0x10))),
        compare(read("rdx"), load(guard())),
        branch(0x20, Some("ne")),
    ]);
    let ir = function(vec![
        block(0, &[0x20, 0x10], prologue),
        block(0x10, &[], vec![write("rax", constant(5)), ret()]),
        block(0x20, &[], vec![write("rax", constant(0)), ret()]),
    ]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    assert!(check_traces("five copies", &ir, &output) > 0);
    let printed = text(&output);
    assert!(printed.contains("fs_base + 0x28"), "{printed}");
    assert!(!printed.contains("stack canary"), "{printed}");
}

fn read_tpidr_el0(dst: &str) -> Effect {
    Effect::Aarch64System {
        op: Aarch64SystemOp::ReadRegister,
        name: "tpidr_el0".to_owned(),
        immediate: None,
        source: None,
        destination: Some(RegisterSlice {
            root: dst.into(),
            low_bit: 0,
            bits: 64,
        }),
    }
}

fn aarch64_cmp(left: Value, right: Value) -> Effect {
    Effect::Flags {
        op: BinaryOp::Subtract,
        rule: FlagRule::Aarch64Subtract,
        left,
        right,
        bits: 64,
    }
}

fn aarch64_bne(target: u64) -> Effect {
    Effect::Aarch64Branch {
        target,
        condition: Aarch64Condition::Nzcv { code: 1 },
    }
}

fn tpidr_slot(reg: &str, disp: i64) -> Value {
    load(based(reg, disp))
}

fn aarch64_tls_protected(disp: i64) -> FunctionIr {
    let normal = vec![
        store(absolute(0x2000), read("x0")),
        write("x9", load(based("sp", -0x10))),
        read_tpidr_el0("x10"),
        write("x10", tpidr_slot("x10", disp)),
        aarch64_cmp(read("x9"), read("x10")),
        aarch64_bne(0x20),
    ];
    let ok_addr = 0x10 + normal.len() as u64;
    function(vec![
        block(
            0,
            &[0x10],
            vec![
                read_tpidr_el0("x8"),
                write("x8", tpidr_slot("x8", disp)),
                store(based("sp", -0x10), read("x8")),
            ],
        ),
        block(0x10, &[0x20, ok_addr], normal),
        block(ok_addr, &[], vec![write("x0", constant(5)), ret()]),
        block(
            0x20,
            &[],
            vec![
                store(absolute(0x3000), constant(1)),
                write("x0", constant(0)),
                ret(),
            ],
        ),
    ])
}

#[test]
fn aarch64_tpidr_canary_folds_and_quiets_mrs_under_native_cleanups() {
    let ir = aarch64_tls_protected(0x28);
    let legacy = run(&ir, Some(side("elf", "aarch64")));
    let legacy_text = text(&legacy);
    assert!(legacy_text.contains("__mrs_tpidr_el0"), "{legacy_text}");

    let cleaned = run_profile(
        &ir,
        Some(side("elf", "aarch64")),
        profile::with_native_cleanups(profile::native()),
    );
    check_citations("aarch64_tls_canary", &cleaned);
    let printed = text(&cleaned);
    assert!(
        printed.contains("the stack canary at tpidr_el0+0x28 is intact"),
        "{printed}"
    );
    assert!(!printed.contains("tpidr_el0()"), "{printed}");
    assert!(!printed.contains("0x3000"), "{printed}");
    let hir = cleaned.ssa.hir().unwrap();
    assert!(hir.blocks.iter().all(|block| block.start != 0x20));
}

#[test]
fn aarch64_tpidr_non_canary_tls_keeps_mrs_and_non_guard_offset_does_not_fold() {
    // Non-canary offset (0x10 != 0x28) must NOT fold.
    let wrong_off = aarch64_tls_protected(0x10);
    let wrong_out = run_profile(
        &wrong_off,
        Some(side("elf", "aarch64")),
        profile::with_native_cleanups(profile::native()),
    );
    let wrong_text = text(&wrong_out);
    assert!(wrong_text.contains("__mrs_tpidr_el0"), "{wrong_text}");
    assert!(!wrong_text.contains("tpidr_el0+0x28"), "{wrong_text}");

    // Canary at 0x28 PLUS live read at tpidr_el0+0x10: mrs stays live!
    let check_block = vec![
        write("x9", load(based("sp", -0x10))),
        read_tpidr_el0("x10"),
        write("x10", tpidr_slot("x10", 0x28)),
        aarch64_cmp(read("x9"), read("x10")),
        aarch64_bne(0x20),
    ];
    let ok_addr = 0x10 + check_block.len() as u64;
    let live_ir = function(vec![
        block(
            0,
            &[0x10],
            vec![
                read_tpidr_el0("x8"),
                write("x1", add(read("x8"), constant(0x10))),
                write("x2", load(based("x1", 0))),
                store(absolute(0x2008), read("x2")),
                write("x8", tpidr_slot("x8", 0x28)),
                store(based("sp", -0x10), read("x8")),
            ],
        ),
        block(0x10, &[0x20, ok_addr], check_block),
        block(ok_addr, &[], vec![write("x0", constant(5)), ret()]),
        block(
            0x20,
            &[],
            vec![write("x0", constant(0)), ret()],
        ),
    ]);
    let live_out = run_profile(
        &live_ir,
        Some(side("elf", "aarch64")),
        profile::with_native_cleanups(profile::native()),
    );
    let live_text = text(&live_out);
    assert!(live_text.contains("tpidr_el0+0x28"), "{live_text}");
    assert!(live_text.contains("__mrs_tpidr_el0"), "{live_text}");
    assert!(live_text.contains("0x2008"), "{live_text}");
}

#[test]
fn aarch64_tpidr_canary_quiets_var_mrs_across_call_while_keeping_live_tls() {
    use crate::ir::{CallConvention, ControlTarget};
    let helper_call = Effect::AbiCall {
        target: ControlTarget::Direct { address: 0x5000 },
        convention: CallConvention::Aapcs64,
        link_address: Some(0x8),
        go_evidence: None,
    };
    let make_ir = |extra_live_tls: bool| {
        let mut entry = vec![
            store(based("sp", -0x18), read("x24")),
            read_tpidr_el0("x24"),
            write("x8", tpidr_slot("x24", 0x28)),
            store(based("sp", -0x10), read("x8")),
        ];
        if extra_live_tls {
            entry.push(store(
                absolute(0x2010),
                load(based("x24", 0x10)),
            ));
        }
        entry.push(helper_call.clone());
        let check = vec![
            write("x9", load(based("sp", -0x10))),
            write("x10", tpidr_slot("x24", 0x28)),
            aarch64_cmp(read("x9"), read("x10")),
            aarch64_bne(0x20),
        ];
        let ok_addr = 0x10 + check.len() as u64;
        function(vec![
            block(0, &[0x10], entry),
            block(0x10, &[0x20, ok_addr], check),
            block(
                ok_addr,
                &[],
                vec![
                    write("x24", load(based("sp", -0x18))),
                    write("x0", constant(5)),
                    ret(),
                ],
            ),
            block(
                0x20,
                &[],
                vec![
                    write("x24", load(based("sp", -0x18))),
                    write("x0", constant(0)),
                    ret(),
                ],
            ),
        ])
    };

    let quiet_out = run_profile(
        &make_ir(false),
        Some(side("elf", "aarch64")),
        profile::with_native_cleanups(profile::current()),
    );
    let quiet_txt = text(&quiet_out);
    assert!(quiet_txt.contains("tpidr_el0+0x28"), "{quiet_txt}");
    assert!(
        !quiet_txt.contains("__mrs_tpidr_el0"),
        "dead var __mrs_tpidr_el0 must be quieted:\n{quiet_txt}"
    );

    let live_out = run_profile(
        &make_ir(true),
        Some(side("elf", "aarch64")),
        profile::with_native_cleanups(profile::native()),
    );
    let live_txt = text(&live_out);
    assert!(live_txt.contains("__mrs_tpidr_el0"), "{live_txt}");
    assert!(live_txt.contains("0x2010"), "{live_txt}");
}
