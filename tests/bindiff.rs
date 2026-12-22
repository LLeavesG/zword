//! `zword diff` on two synthetic builds made from one function list with
//! known edits: one function changed, one removed, one added, and every
//! address moved. The expected classification follows from the edits, not
//! from the tool's output.

mod common;

use std::{path::Path, process::Command};

use common::{Scratch, corpus};
use serde_json::Value;

const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;

/// One function: `mov edi, a; [call next]; add eax, b; ret`, so `a` is
/// the argument of the call, padded to 16
/// bytes with `int3`.
fn function(a: u32, b: u32, call: bool) -> Vec<u8> {
    let mut code = vec![0xbf];
    code.extend(a.to_le_bytes());
    if call {
        // Patched once the layout is known.
        code.extend([0xe8, 0, 0, 0, 0]);
    }
    code.push(0x05);
    code.extend(b.to_le_bytes());
    code.push(0xc3);
    code
}

/// Lay out `(name, body, calls the next named function)` and return the
/// code and the symbols.
fn build(functions: &[(&str, Vec<u8>, Option<&str>)]) -> Vec<u8> {
    let mut code = Vec::new();
    let mut offsets = Vec::new();
    for (_, body, _) in functions {
        offsets.push(code.len() as u64);
        code.extend(body);
        while code.len() % 16 != 0 {
            code.push(0xcc);
        }
    }
    for (at, (_, body, callee)) in functions.iter().enumerate() {
        if let Some(callee) = callee {
            let target = functions
                .iter()
                .position(|(name, _, _)| name == callee)
                .unwrap();
            let call = body.iter().position(|byte| *byte == 0xe8).unwrap();
            let end = offsets[at] + call as u64 + 5;
            let relative = (offsets[target] as i64 - end as i64) as i32;
            let at = offsets[at] as usize + call + 1;
            code[at..at + 4].copy_from_slice(&relative.to_le_bytes());
        }
    }
    let symbols: Vec<(String, u64, u64)> = functions
        .iter()
        .zip(&offsets)
        .map(|((name, body, _), offset)| ((*name).to_owned(), *offset, body.len() as u64))
        .collect();
    corpus::elf64(EM_X86_64, &code, &symbols, Vec::new(), false).bytes
}

fn names() -> Vec<String> {
    (0..10).map(|i| format!("f{i}")).collect()
}

fn old_build() -> Vec<u8> {
    let names = names();
    let mut functions: Vec<(&str, Vec<u8>, Option<&str>)> = Vec::new();
    for i in 0..10 {
        let next = (i < 9).then(|| names[i + 1].as_str());
        functions.push((
            &names[i],
            function(0x1000 + 0x111 * i as u32, 0x2000 + i as u32, next.is_some()),
            next,
        ));
        if i == 5 {
            // gone: xor eax, eax; inc eax; imul eax, eax, 0x5555; ret
            functions.push((
                "gone",
                vec![0x31, 0xc0, 0xff, 0xc0, 0x69, 0xc0, 0x55, 0x55, 0, 0, 0xc3],
                None,
            ));
        }
    }
    build(&functions)
}

fn new_build() -> Vec<u8> {
    let names = names();
    // fresh: push rbx; mov ebx, 0x7777; shl ebx, 3; pop rbx; ret
    let mut functions: Vec<(&str, Vec<u8>, Option<&str>)> = vec![(
        "fresh",
        vec![0x53, 0xbb, 0x77, 0x77, 0, 0, 0xc1, 0xe3, 3, 0x5b, 0xc3],
        None,
    )];
    for i in 0..10 {
        let next = (i < 9).then(|| names[i + 1].as_str());
        let a = if i == 3 {
            0x9999
        } else {
            0x1000 + 0x111 * i as u32
        };
        functions.push((
            &names[i],
            function(a, 0x2000 + i as u32, next.is_some()),
            next,
        ));
    }
    build(&functions)
}

fn zword(store: &Path, args: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_zword"))
        .args(args)
        .arg("--store")
        .arg(store)
        .output()
        .expect("running zword");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{args:?} failed: {stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_str(stdout.trim()).unwrap_or_else(|error| panic!("{error}: {stdout}"))
}

fn names_of(rows: &Value, side: &str) -> Vec<String> {
    rows.as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let row = if side.is_empty() { row } else { &row[side] };
            row["name"].as_str().unwrap_or("?").to_owned()
        })
        .collect()
}

#[test]
fn a_synthetic_pair_is_classified_as_built() {
    let scratch = std::env::temp_dir().join(format!("zword-bindiff-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).unwrap();
    let (old, new) = (scratch.join("old.elf"), scratch.join("new.elf"));
    std::fs::write(&old, old_build()).unwrap();
    std::fs::write(&new, new_build()).unwrap();
    let store = scratch.join("store");
    let (old, new) = (old.to_str().unwrap(), new.to_str().unwrap());
    let budget = ["--budget-ms", "600000"];

    let summary = zword(&store, &[&["diff", old, new][..], &budget].concat());
    // The fixture's function index reports undecoded bytes, so the diff
    // says partial and lists that cause.
    assert!(
        matches!(summary["status"].as_str(), Some("complete" | "partial")),
        "{summary}"
    );
    let counts = &summary["counts"];
    assert_eq!(counts["matched"], 10, "{summary}");
    assert_eq!(counts["identical"], 9, "{summary}");
    assert_eq!(counts["changed"], 1, "{summary}");
    assert_eq!(counts["added"], 1, "{summary}");
    assert_eq!(counts["removed"], 1, "{summary}");
    assert_eq!(counts["by_basis"]["name"], 10, "{summary}");
    assert_eq!(names_of(&summary["most_changed"], "old"), ["f3"]);
    let changes = &summary["most_changed"][0]["changes"];
    assert!(
        changes.as_array().unwrap().contains(&"instructions".into())
            && changes.as_array().unwrap().contains(&"constants".into()),
        "{changes}"
    );
    let added = zword(
        &store,
        &[&["diff", old, new, "--view", "added"][..], &budget].concat(),
    );
    assert_eq!(names_of(&added["rows"], ""), ["fresh"]);
    let removed = zword(
        &store,
        &[&["diff", old, new, "--view", "removed"][..], &budget].concat(),
    );
    assert_eq!(names_of(&removed["rows"], ""), ["gone"]);
    // Paging over identical pairs.
    let page = zword(
        &store,
        &[
            &[
                "diff",
                old,
                new,
                "--view",
                "identical",
                "--limit",
                "4",
                "--offset",
                "8",
            ][..],
            &budget,
        ]
        .concat(),
    );
    assert_eq!(page["total"], 9);
    assert_eq!(page["rows"].as_array().unwrap().len(), 1);
    assert_eq!(page["next_offset"], Value::Null);

    // Without names the same pairs are found from code and structure.
    let blind = zword(
        &store,
        &[
            &["diff", old, new, "--no-names", "--view", "changed"][..],
            &budget,
        ]
        .concat(),
    );
    assert_eq!(blind["counts"]["matched"], 10, "{blind}");
    assert_eq!(blind["counts"]["added"], 1, "{blind}");
    assert_eq!(blind["counts"]["removed"], 1, "{blind}");
    assert_eq!(blind["counts"]["by_basis"].get("name"), None, "{blind}");
    let row = &blind["rows"][0];
    assert_eq!(
        (row["old"]["name"].as_str(), row["new"]["name"].as_str()),
        (Some("f3"), Some("f3"))
    );
    assert_eq!(row["basis"], "structure", "{row}");
    assert_ne!(blind["diff_id"], summary["diff_id"]);

    // The detail of the changed pair.
    let pair = zword(
        &store,
        &[
            &["diff", old, new, "--view", "pair", "--function", "f3"][..],
            &budget,
        ]
        .concat(),
    );
    assert_eq!(pair["pair"]["old"]["name"], "f3", "{pair}");
    let constants = &pair["code"]["constants"];
    assert_eq!(constants["added"]["items"][0], "0x9999", "{pair}");
    assert_eq!(constants["removed"]["items"][0], "0x1333", "{pair}");
    assert_eq!(pair["code"]["calls"]["added"]["total"], 0, "{pair}");
    assert_eq!(pair["code"]["blocks"]["changed_total"], 1, "{pair}");
    let lines = &pair["pseudocode_diff"];
    assert_eq!(lines["equal"], false, "{pair}");
    assert!(lines["lines_added"].as_u64().unwrap() >= 1, "{pair}");
    // Calls read as the pair's name, not an address.
    let text: Vec<&str> = lines["hunk_lines"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|line| line["text"].as_str())
        .collect();
    assert!(text.iter().all(|line| !line.contains("sub_")), "{text:?}");
    // An identical pair diffs to no lines.
    let same = zword(
        &store,
        &[
            &["diff", old, new, "--view", "pair", "--function", "f5"][..],
            &budget,
        ]
        .concat(),
    );
    assert_eq!(same["pseudocode_diff"]["equal"], true, "{same}");
    // A removed function is not paired.
    let gone = zword(
        &store,
        &[
            &["diff", old, new, "--view", "pair", "--function", "gone"][..],
            &budget,
        ]
        .concat(),
    );
    assert_eq!(gone["status"], "not_found");
    assert_eq!(gone["where"], "removed");

    // Another architecture is unsupported.
    let other = scratch.join("a64.elf");
    std::fs::write(
        &other,
        corpus::elf64(EM_AARCH64, &corpus::AARCH64_CODE, &[], Vec::new(), false).bytes,
    )
    .unwrap();
    let mixed = zword(
        &store,
        &[&["diff", old, other.to_str().unwrap()][..], &budget].concat(),
    );
    assert_eq!(mixed["status"], "unsupported", "{mixed}");
    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn an_address_gap_does_not_pair_unrelated_aarch64_functions() {
    // The former routine loops over its input. Its replacement occupies the
    // same gap between two shared symbols, but computes a different result
    // with straight-line arithmetic.
    let retired = [
        0x72001008, 0x540001e0, 0x52800009, 0x52800020, 0x5282a96a, 0x52872b4b, 0x0b00080c,
        0x4a09018c, 0x7200001f, 0x1a8a016d, 0x0b0d000d, 0x0b0d0180, 0x11000529, 0x6b09011f,
        0x54ffff01, 0xd65f03c0, 0x52800020, 0xd65f03c0,
    ];
    let introduced = [
        0x52852028, 0x0b080008, 0x0b081d09, 0x4a080128, 0x52832029, 0x4ac84d28, 0x4a400409,
        0x528468aa, 0x1b0a2128, 0x528b4d49, 0x5290c52a, 0x5284e92b, 0x6b09011f, 0x1a8a8169,
        0x0b080120, 0xd65f03c0,
    ];
    let build_gap = |middle_name: &str, middle: &[u32], mov: u32| {
        let changed = [
            0x531d7008, mov, 0x4b000108, 0x0b090108, 0x4a400d00, 0xd65f03c0,
        ];
        let anchor = [
            0x531c6c08, 0x4a400d08, 0x52905289, 0x72a008c9, 0x4a090100, 0xd65f03c0,
        ];
        let mut code = Vec::new();
        let mut symbols = Vec::new();
        for (name, body) in [
            ("changed", changed.as_slice()),
            (middle_name, middle),
            ("after_anchor", anchor.as_slice()),
        ] {
            symbols.push((name.to_owned(), code.len() as u64, (body.len() * 4) as u64));
            code.extend(
                body.iter()
                    .flat_map(|instruction| instruction.to_le_bytes()),
            );
        }
        corpus::elf64(EM_AARCH64, &code, &symbols, Vec::new(), false).bytes
    };
    let scratch = Scratch::new("diff-aarch64-gap");
    let old = scratch.file("old.elf", &build_gap("retired", &retired, 0x528a4569));
    let new = scratch.file("new.elf", &build_gap("introduced", &introduced, 0x529626e9));
    let store = scratch.path().join("store");
    let listing = |view| {
        zword(
            &store,
            &[
                "diff",
                old.to_str().unwrap(),
                new.to_str().unwrap(),
                "--view",
                view,
                "--budget-ms",
                "600000",
            ],
        )
    };
    let changed = listing("changed");
    assert_eq!(names_of(&changed["rows"], "old"), ["changed"], "{changed}");
    assert_eq!(names_of(&changed["rows"], "new"), ["changed"], "{changed}");
    assert_eq!(names_of(&listing("removed")["rows"], ""), ["retired"]);
    assert_eq!(names_of(&listing("added")["rows"], ""), ["introduced"]);
}

#[test]
fn concurrent_first_calls_publish_one_diff() {
    let scratch = std::env::temp_dir().join(format!("zword-bindiff-race-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).unwrap();
    let (old, new) = (scratch.join("old.elf"), scratch.join("new.elf"));
    std::fs::write(&old, old_build()).unwrap();
    std::fs::write(&new, new_build()).unwrap();
    let store = scratch.join("store");
    let children: Vec<_> = (0..4)
        .map(|_| {
            Command::new(env!("CARGO_BIN_EXE_zword"))
                .args(["diff", old.to_str().unwrap(), new.to_str().unwrap()])
                .args(["--budget-ms", "600000", "--store"])
                .arg(&store)
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    let answers: Vec<Value> = children
        .into_iter()
        .map(|child| {
            let output = child.wait_with_output().unwrap();
            serde_json::from_slice(&output.stdout).unwrap_or(Value::Null)
        })
        .collect();
    // A racing import may lose; every answer that ran agrees.
    let finished: Vec<&Value> = answers
        .iter()
        .filter(|a| matches!(a["status"].as_str(), Some("complete" | "partial")))
        .collect();
    assert!(!finished.is_empty(), "{answers:?}");
    for answer in &finished {
        assert_eq!(answer["diff_id"], finished[0]["diff_id"]);
        assert_eq!(answer["counts"], finished[0]["counts"]);
    }
    // A later call reads the published diff.
    let again = zword(
        &store,
        &[
            "diff",
            old.to_str().unwrap(),
            new.to_str().unwrap(),
            "--budget-ms",
            "600000",
        ],
    );
    assert_eq!(again["diff_id"], finished[0]["diff_id"]);
    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn large_unequal_gap_peels_and_matches_identicals() {
    let body_a = [
        0x5280_0008_u32, // mov w8, #0
        0x1100_0508,     // add w8, w8, #1
        0x2a08_03e0,     // mov w0, w8
        0xd65f_03c0,     // ret
    ];
    let body_b = [
        0x5280_0028_u32, // mov w8, #1
        0x1100_0908,     // add w8, w8, #2
        0x2a08_03e0,     // mov w0, w8
        0xd65f_03c0,     // ret
    ];
    let anchor_top = [
        0x5280_1108_u32,
        0x0b00_0100,
        0x1100_0c00,
        0xd65f_03c0,
    ];
    let anchor_bot = [
        0x5280_2208_u32,
        0x4b00_0100,
        0x5100_0c00,
        0xd65f_03c0,
    ];
    let inserted = [
        0x5280_3308_u32,
        0x1100_1108,
        0x0b08_0100,
        0xd65f_03c0,
    ];
    let build_side = |with_insertions: bool| -> Vec<u8> {
        let mut code = Vec::new();
        let mut symbols = Vec::new();
        let mut push_fn = |name: Option<String>, insns: &[u32]| {
            let off = code.len() as u64;
            for w in insns {
                code.extend_from_slice(&w.to_le_bytes());
            }
            if let Some(n) = name {
                symbols.push((n, off, (insns.len() * 4) as u64));
            }
        };
        push_fn(Some("anchor_top".into()), &anchor_top);
        // 40 functions split across 2 duplicate code templates so Stage 2 (unique strict_hash)
        // skips them, and > MAX_NEIGHBOUR_LIST (32) functions lie in the gap.
        for i in 0..40 {
            let nm = Some(format!("gap_{i:02}"));
            if i % 2 == 0 {
                push_fn(nm, &body_a);
            } else {
                push_fn(nm, &body_b);
            }
            if with_insertions && i == 19 {
                for j in 0..3 {
                    let mut uniq = inserted;
                    uniq[1] += j << 10;
                    push_fn(Some(format!("inserted_{j}")), &uniq);
                }
            }
        }
        push_fn(Some("anchor_bot".into()), &anchor_bot);
        corpus::elf64(EM_AARCH64, &code, &symbols, Vec::new(), false).bytes
    };
    let scratch = Scratch::new("diff-large-unequal-gap");
    let old = scratch.file("old.elf", &build_side(false));
    let new = scratch.file("new.elf", &build_side(true));
    let store = scratch.path().join("store");
    let summary = zword(
        &store,
        &[
            "diff",
            old.to_str().unwrap(),
            new.to_str().unwrap(),
            "--no-names",
            "--budget-ms",
            "600000",
        ],
    );
    let matched = summary["counts"]["matched"].as_u64().unwrap_or(0);
    let added = summary["counts"]["added"].as_u64().unwrap_or(0);
    assert!(
        matched >= 40 && added <= 5,
        "expected >=40 matched across large unequal gap with --no-names, got {summary}"
    );
}

#[test]
fn arm32_and_i386_sectionless_elf_builds_are_diffed() {
    let scratch = Scratch::new("diff-arm32-i386");
    let store = scratch.path().join("store");

    // ARM32 ELF32 sectionless build: identical function + changed immediate.
    let mut arm_old_code = corpus::ARM_CODE.to_vec();
    arm_old_code.extend_from_slice(&0xe3a0_0007_u32.to_le_bytes()); // mov r0, #7
    arm_old_code.extend_from_slice(&0xe12f_ff1e_u32.to_le_bytes()); // bx lr
    let mut arm_new_code = corpus::ARM_CODE.to_vec();
    arm_new_code.extend_from_slice(&0xe3a0_0009_u32.to_le_bytes()); // mov r0, #9
    arm_new_code.extend_from_slice(&0xe12f_ff1e_u32.to_le_bytes()); // bx lr
    let arm_old = scratch.file("arm_old.so", &corpus::elf_sectionless(false, false, 40, &arm_old_code));
    let arm_new = scratch.file("arm_new.so", &corpus::elf_sectionless(false, false, 40, &arm_new_code));
    for (path, code) in [(&arm_old, &arm_old_code), (&arm_new, &arm_new_code)] {
        let mut raw = std::fs::read(path).unwrap();
        raw[0x100..0x100 + code.len()].copy_from_slice(code);
        std::fs::write(path, raw).unwrap();
    }
    let arm_batch = scratch.path().join("arm_batch.json");
    let arm_diff = zword(
        &store,
        &[
            "bindiff-batch",
            "--old",
            arm_old.to_str().unwrap(),
            "--new",
            arm_new.to_str().unwrap(),
            "--max-decomp",
            "4",
            "--out",
            arm_batch.to_str().unwrap(),
        ],
    );
    assert!(
        matches!(arm_diff["status"].as_str(), Some("complete" | "partial")),
        "{arm_diff}"
    );
    let arm_payload: Value = serde_json::from_str(&std::fs::read_to_string(&arm_batch).unwrap()).unwrap();
    assert_eq!(arm_payload["architecture"], "arm", "{arm_payload}");
    assert_eq!(arm_payload["summary"]["matched_count"], 2, "{arm_payload}");
    assert_eq!(arm_payload["summary"]["identical_count"], 1, "{arm_payload}");
    assert_eq!(arm_payload["summary"]["changed_count"], 1, "{arm_payload}");

    // i386 ELF32 sectionless build.
    let mut i386_code_old = corpus::I386_CODE[..12].to_vec();
    i386_code_old.extend_from_slice(&[0xb8, 0x37, 0x13, 0x00, 0x00, 0xc3]); // mov eax, 0x1337; ret
    let mut i386_code_new = corpus::I386_CODE[..12].to_vec();
    i386_code_new.extend_from_slice(&[0xb8, 0x42, 0x42, 0x00, 0x00, 0xc3]); // mov eax, 0x4242; ret
    let i386_old = scratch.file("x86_old.so", &corpus::elf_sectionless(false, false, 3, &i386_code_old));
    let i386_new = scratch.file("x86_new.so", &corpus::elf_sectionless(false, false, 3, &i386_code_new));
    for (path, code) in [(&i386_old, &i386_code_old), (&i386_new, &i386_code_new)] {
        let mut raw = std::fs::read(path).unwrap();
        raw[0x100..0x100 + code.len()].copy_from_slice(code);
        std::fs::write(path, raw).unwrap();
    }
    let x86_batch = scratch.path().join("x86_batch.json");
    let x86_diff = zword(
        &store,
        &[
            "bindiff-batch",
            "--old",
            i386_old.to_str().unwrap(),
            "--new",
            i386_new.to_str().unwrap(),
            "--max-decomp",
            "4",
            "--out",
            x86_batch.to_str().unwrap(),
        ],
    );
    assert!(
        matches!(x86_diff["status"].as_str(), Some("complete" | "partial")),
        "{x86_diff}"
    );
    let x86_payload: Value = serde_json::from_str(&std::fs::read_to_string(&x86_batch).unwrap()).unwrap();
    assert_eq!(x86_payload["architecture"], "i386", "{x86_payload}");
    assert_eq!(x86_payload["summary"]["matched_count"], 2, "{x86_payload}");
    assert_eq!(x86_payload["summary"]["identical_count"], 1, "{x86_payload}");
    assert_eq!(x86_payload["summary"]["changed_count"], 1, "{x86_payload}");
}

#[test]
fn macho_x86_64_diffs_and_encrypted_macho_is_unsupported() {
    let scratch = Scratch::new("diff-macho-multiarch");
    let store = scratch.path().join("store");

    // Note: corpus::macho defines _main at +0 and _leaf at +16 (padding between functions).
    let mut old_code = vec![0x55, 0x48, 0x89, 0xe5, 0xe8, 0x07, 0x00, 0x00, 0x00, 0x5d, 0xc3];
    old_code.resize(16, 0x90);
    old_code.extend_from_slice(&[0xb8, 0x37, 0x13, 0x00, 0x00, 0xc3]); // _leaf: mov eax, 0x1337; ret

    let mut new_code = vec![0x55, 0x48, 0x89, 0xe5, 0xe8, 0x07, 0x00, 0x00, 0x00, 0x5d, 0xc3];
    new_code.resize(16, 0x90);
    new_code.extend_from_slice(&[0xb8, 0x42, 0x42, 0x00, 0x00, 0xc3]); // _leaf: mov eax, 0x4242; ret

    let old_macho = scratch.file(
        "old_x64.macho",
        &corpus::macho(corpus::CPU_X86_64, 3, &old_code, None).bytes,
    );
    let new_macho = scratch.file(
        "new_x64.macho",
        &corpus::macho(corpus::CPU_X86_64, 3, &new_code, None).bytes,
    );
    let batch_out = scratch.path().join("batch.json");
    let summary = zword(
        &store,
        &[
            "bindiff-batch",
            "--old",
            old_macho.to_str().unwrap(),
            "--new",
            new_macho.to_str().unwrap(),
            "--max-decomp",
            "4",
            "--out",
            batch_out.to_str().unwrap(),
        ],
    );
    assert!(
        matches!(summary["status"].as_str(), Some("complete" | "partial")),
        "{summary}"
    );
    let payload: Value = serde_json::from_str(&std::fs::read_to_string(&batch_out).unwrap()).unwrap();
    assert_eq!(payload["format"], "macho", "{payload}");
    assert_eq!(payload["architecture"], "x86_64", "{payload}");
    assert_eq!(payload["summary"]["changed_count"], 1, "{payload}");

    // FairPlay encrypted Mach-O (cryptid = 1) must fail explicitly as unsupported.
    let enc_macho = scratch.file(
        "enc_arm64.macho",
        &corpus::macho(corpus::CPU_ARM64, 0, &corpus::AARCH64_CODE, Some(1)).bytes,
    );
    let plain_arm64 = scratch.file(
        "plain_arm64.macho",
        &corpus::macho(corpus::CPU_ARM64, 0, &corpus::AARCH64_CODE, None).bytes,
    );
    let enc_reply = zword(
        &store,
        &["diff", enc_macho.to_str().unwrap(), plain_arm64.to_str().unwrap(), "--budget-ms", "600000"],
    );
    assert_eq!(enc_reply["status"], "unsupported", "{enc_reply}");
    assert!(
        enc_reply["message"].as_str().unwrap_or("").contains("encryption"),
        "{enc_reply}"
    );
}
