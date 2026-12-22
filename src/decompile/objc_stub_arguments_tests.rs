//! Regression tests for `PassSet::OBJC_STUB_ARGUMENTS`:
//! - Cut #1: recover contiguous `Held::Set` register arguments past the skipped
//!   `x1` / `rsi` selector register on verified `objc_msgSend$<sel>` stubs
//!   without altering C positional parameters (`native-replay` compatible) or
//!   emitting malformed/nested comments.
//! - Cut #2: resolve 64-bit loads from read-only `__DATA_CONST,__const` pointer
//!   slots bound by unauthenticated rebase fixups to verified `__cfstring`
//!   entries as `CFSTR(...)`.

use std::collections::HashMap;

use super::calls::{CalleeSource, Prototype};
use super::literals::LiteralSource;
use super::names::AddressName;
use super::pipeline::{self, Context};
use super::profile;
use crate::analysis::{AnalysisStatus, Block, FunctionGraph, InstructionRecord};

#[derive(Default)]
struct StubImage {
    functions: Vec<(u64, &'static str)>,
    selectors: Vec<(u64, &'static str)>,
    addresses: Vec<(u64, AddressName)>,
    const_cf_string_slots: HashMap<u64, (u64, Vec<u8>)>,
}

impl CalleeSource for StubImage {
    fn name(&self, address: u64) -> Option<String> {
        self.functions
            .iter()
            .find(|(start, _)| *start == address)
            .map(|(_, name)| (*name).to_owned())
    }

    fn objc_selector(&self, slot: u64) -> Option<String> {
        self.selectors
            .iter()
            .find(|(at, _)| *at == slot)
            .map(|(_, sel)| (*sel).to_owned())
    }

    fn prototype(&self, callee: &super::calls::Callee<'_>) -> Option<Prototype> {
        let super::calls::Callee::Address(address) = *callee else {
            return None;
        };
        if self.name(address).as_deref() == Some("helper") {
            return Some(Prototype {
                parameters: 0,
                variadic: false,
                row: 1,
            });
        }
        None
    }

    fn constant_literals(&self) -> Option<&dyn LiteralSource> {
        Some(self)
    }

    fn address_name(&self, address: u64) -> Option<AddressName> {
        self.addresses
            .iter()
            .find(|(at, _)| *at == address)
            .map(|(_, name)| name.clone())
    }
}

impl LiteralSource for StubImage {
    fn string_window(&self, _address: u64, _max: usize) -> Option<super::literals::StringWindow> {
        None
    }

    fn data_symbol(&self, _address: u64) -> Option<(u64, String)> {
        None
    }

    fn const_cf_string_slot(&self, slot: u64) -> Option<(u64, &[u8])> {
        self.const_cf_string_slots
            .get(&slot)
            .map(|(target, chars)| (*target, chars.as_slice()))
    }
}

fn record(address: u64, bytes: &str, flow: &str, successors: &[u64]) -> InstructionRecord {
    InstructionRecord {
        address,
        size: (bytes.len() / 2) as u32,
        bytes: crate::analysis::RecordBytes::from_hex(bytes).unwrap(),
        text: String::new(),
        flow: flow.to_owned().into(),
        successors: successors.into(),
        thumb_it: None,
        jump_table: None,
        go_call: None,
        pe_import: None,
        xbe_kernel_import: None,
    }
}

fn graph(
    format: &str,
    architecture: &str,
    entry: u64,
    code: &[(&str, &str)],
    call_targets: &[u64],
) -> FunctionGraph {
    let mut graph = crate::decompile::macho_cleanup::tests::fixture();
    graph.format = format.to_owned();
    graph.architecture = architecture.to_owned();
    graph.entry = entry;
    graph.status = AnalysisStatus::Complete;
    graph.exception_cleanup = None;
    graph.warnings = Vec::new();
    let mut address = entry;
    let mut instructions = Vec::new();
    for (index, &(bytes, flow)) in code.iter().enumerate() {
        let next = address + (bytes.len() / 2) as u64;
        let successors: Vec<u64> = if index + 1 < code.len() {
            vec![next]
        } else {
            Vec::new()
        };
        instructions.push(record(address, bytes, flow, &successors));
        address = next;
    }
    graph.instruction_count = instructions.len();
    graph.limits.max_instructions = 64;
    graph.call_targets = call_targets.to_vec();
    graph.blocks = vec![Block {
        start: entry,
        instructions,
        successors: smallvec::SmallVec::new(),
    }];
    graph
}

fn text(
    graph: &FunctionGraph,
    source: &dyn CalleeSource,
    prof: &'static profile::SemanticProfile,
) -> String {
    pipeline::run_with(graph, &Context::for_profile(prof), source)
        .decompilation
        .text()
}

/// Assert no outer block comment opens a nested `/*` before closing.
fn assert_no_nested_block_comments(code: &str) {
    for line in code.lines() {
        let mut depth = 0usize;
        let bytes = line.as_bytes();
        let mut i = 0;
        while i + 1 < bytes.len() {
            if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                assert_eq!(depth, 0, "nested /* inside line: {line}");
                depth += 1;
                i += 2;
            } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                assert_eq!(depth, 1, "unmatched */ inside line: {line}");
                depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
        }
        assert_eq!(depth, 0, "unclosed /* inside line: {line}");
    }
}

#[test]
fn arm64_objc_stub_recovers_x2_past_clobbered_x1_without_breaking_c_args() {
    let g = graph(
        "macho",
        "aarch64",
        0x1000,
        &[
            ("fd7bbfa9", "next"), // stp x29, x30, [sp, #-16]!
            ("ff030094", "call"), // bl 0x2000 (helper; clobbers x1, returns x0)
            ("020000d0", "next"), // adrp x2, 0x3000
            ("42400091", "next"), // add x2, x2, #0x10 -> 0x3010
            ("3c040094", "call"), // bl 0x2100 (objc_msgSend$isEqualToString_)
            ("fd7bc1a8", "next"), // ldp x29, x30, [sp], #16
            ("c0035fd6", "return"),
        ],
        &[0x2000, 0x2100],
    );
    let image = StubImage {
        functions: vec![
            (0x2000, "helper"),
            (0x2100, "objc_msgSend_isEqualToString_"),
        ],
        selectors: vec![(0x2100, "isEqualToString:")],
        addresses: vec![(0x3010, AddressName::CfString(b"iPhone19,4".to_vec()))],
        ..StubImage::default()
    };

    let before = text(&g, &image, profile::before_objc_stub_arguments());
    assert!(
        before.contains("/* ... argument count unknown */"),
        "{before}"
    );
    assert!(!before.contains("iPhone19,4"), "{before}");

    let after = text(&g, &image, profile::current());
    assert!(
        after.contains("objc_msgSend_isEqualToString_(v1 /* inferred receiver */ /* args: x2=CFSTR(\"iPhone19,4\"), ... argument count unknown */)"),
        "{after}"
    );
    assert_no_nested_block_comments(&after);
}

#[test]
fn arm64_objc_stub_sanitizes_comment_closing_sequence_inside_string_literal() {
    let g = graph(
        "macho",
        "aarch64",
        0x1000,
        &[
            ("fd7bbfa9", "next"),
            ("ff030094", "call"),
            ("020000d0", "next"),
            ("42400091", "next"),
            ("3c040094", "call"),
            ("fd7bc1a8", "next"),
            ("c0035fd6", "return"),
        ],
        &[0x2000, 0x2100],
    );
    let image = StubImage {
        functions: vec![
            (0x2000, "helper"),
            (0x2100, "objc_msgSend_isEqualToString_"),
        ],
        selectors: vec![(0x2100, "isEqualToString:")],
        addresses: vec![(0x3010, AddressName::CfString(b"evil */ /* lit".to_vec()))],
        ..StubImage::default()
    };

    let printed = text(&g, &image, profile::current());
    assert!(printed.contains("args: x2=CFSTR("), "{printed}");
    assert_no_nested_block_comments(&printed);
}

#[test]
fn arm64_zero_colon_stub_does_not_collect_stale_x2_or_leak_x1() {
    let g = graph(
        "macho",
        "aarch64",
        0x1000,
        &[
            ("fd7bbfa9", "next"), // stp x29, x30, [sp, #-16]!
            ("420880d2", "next"), // mov x2, #0x42
            ("7e040094", "call"), // bl 0x2200
            ("fd7bc1a8", "next"), // ldp x29, x30, [sp], #16
            ("c0035fd6", "return"),
        ],
        &[0x2200],
    );

    // 1. 0-colon selector: stale x2=0x42 must NOT be collected, nor x1 leaked.
    let zero_colon = StubImage {
        functions: vec![(0x2200, "objc_msgSend_description")],
        selectors: vec![(0x2200, "description")],
        ..StubImage::default()
    };
    let printed_zero = text(&g, &zero_colon, profile::current());
    assert!(!printed_zero.contains("x2="), "{printed_zero}");
    assert!(!printed_zero.contains("x1"), "{printed_zero}");

    // 2. 1-colon FP selector with NO prior call (x1 is LiveIn _cmd, x2 is Held::Set here;
    //    test LiveIn(x2) separately by not writing x2). Specifically verify x1 is never leaked!
    let one_colon = StubImage {
        functions: vec![(0x2200, "objc_msgSend_setTag_")],
        selectors: vec![(0x2200, "setTag:")],
        ..StubImage::default()
    };
    let printed_one = text(&g, &one_colon, profile::current());
    assert!(!printed_one.contains("x1="), "{printed_one}");
    assert!(!printed_one.contains("uint64_t x1"), "{printed_one}");
    assert!(printed_one.contains("x2=0x42"), "{printed_one}");
}

#[test]
fn arm64_fp_selector_does_not_absorb_live_in_x2_or_leak_x1() {
    let g = graph(
        "macho",
        "aarch64",
        0x1000,
        &[
            ("fd7bbfa9", "next"), // stp x29, x30, [sp, #-16]!
            ("7f040094", "call"), // bl 0x2200 (no x2 write -> Held::Entry!)
            ("fd7bc1a8", "next"), // ldp x29, x30, [sp], #16
            ("c0035fd6", "return"),
        ],
        &[0x2200],
    );
    let image = StubImage {
        functions: vec![(0x2200, "objc_msgSend_setAlpha_")],
        selectors: vec![(0x2200, "setAlpha:")],
        ..StubImage::default()
    };
    let printed = text(&g, &image, profile::current());
    assert!(!printed.contains("x2="), "{printed}");
    assert!(!printed.contains("uint64_t x2"), "{printed}");
    assert!(!printed.contains("x1"), "{printed}");
}

#[test]
fn non_stub_objc_symbol_is_not_treated_as_selector_stub() {
    let g = graph(
        "macho",
        "aarch64",
        0x1000,
        &[
            ("fd7bbfa9", "next"), // stp x29, x30, [sp, #-16]!
            ("420880d2", "next"), // mov x2, #0x42
            ("7e040094", "call"), // bl 0x2200
            ("fd7bc1a8", "next"),
            ("c0035fd6", "return"),
        ],
        &[0x2200],
    );
    // selectors is EMPTY -> objc_selector(0x2200) is None
    let image = StubImage {
        functions: vec![(0x2200, "objc_msgSend_debug")],
        ..StubImage::default()
    };
    let printed = text(&g, &image, profile::current());
    assert!(!printed.contains("args: x2="), "{printed}");
    assert!(!printed.contains("inferred receiver"), "{printed}");
}

#[test]
fn x86_64_objc_stub_skips_rsi_and_recovers_rdx() {
    let g = graph(
        "macho",
        "x86_64",
        0x1000,
        &[
            ("4883ec08", "next"),       // sub rsp, 8
            ("e8f70f0000", "call"),     // call 0x2000 (helper; clobbers rsi)
            ("4889c7", "next"),         // mov rdi, rax
            ("488d15fd1f0000", "next"), // lea rdx, [rip+0x1ffd] -> 0x3010
            ("e8e8100000", "call"),     // call 0x2100
            ("4883c408", "next"),       // add rsp, 8
            ("c3", "return"),
        ],
        &[0x2000, 0x2100],
    );
    let image = StubImage {
        functions: vec![
            (0x2000, "helper"),
            (0x2100, "objc_msgSend_isEqualToString_"),
        ],
        selectors: vec![(0x2100, "isEqualToString:")],
        addresses: vec![(0x3010, AddressName::CfString(b"iPhone19,4".to_vec()))],
        ..StubImage::default()
    };
    let printed = text(&g, &image, profile::current());
    assert!(
        printed.contains("args: rdx=CFSTR(\"iPhone19,4\")"),
        "{printed}"
    );
    assert_no_nested_block_comments(&printed);
}

#[test]
fn data_const_cfstring_slot_resolves_only_under_new_layer_and_not_when_dereferenced() {
    let g_call = graph(
        "macho",
        "aarch64",
        0x1000,
        &[
            ("fd7bbfa9", "next"),
            ("ff030094", "call"),
            ("020000f0", "next"), // adrp x2, 0x4000
            ("421040f9", "next"), // ldr x2, [x2, #0x20] -> slot 0x4020
            ("3c040094", "call"), // bl 0x2100
            ("fd7bc1a8", "next"),
            ("c0035fd6", "return"),
        ],
        &[0x2000, 0x2100],
    );
    let mut image = StubImage {
        functions: vec![
            (0x2000, "helper"),
            (0x2100, "objc_msgSend_isEqualToString_"),
        ],
        selectors: vec![(0x2100, "isEqualToString:")],
        ..StubImage::default()
    };
    image
        .const_cf_string_slots
        .insert(0x4020, (0x8020, b"extOpenAppToLogin".to_vec()));

    let before = text(&g_call, &image, profile::before_objc_stub_arguments());
    assert!(!before.contains("extOpenAppToLogin"), "{before}");

    let after = text(&g_call, &image, profile::current());
    assert!(after.contains("CFSTR(\"extOpenAppToLogin\")"), "{after}");
    assert!(after.contains("args: x2="), "{after}");
    assert_no_nested_block_comments(&after);

    // Return value usage emits `(uint64_t)CFSTR(...) /* 0x8020 */`.
    let g_ret = graph(
        "macho",
        "aarch64",
        0x1000,
        &[
            ("ff4300d1", "next"),
            ("000000f0", "next"),
            ("001040f9", "next"),
            ("ff430091", "next"),
            ("c0035fd6", "return"),
        ],
        &[],
    );
    let ret_printed = text(&g_ret, &image, profile::current());
    assert!(
        ret_printed.contains("CFSTR(\"extOpenAppToLogin\") /* 0x8020 */"),
        "{ret_printed}"
    );

    // Dereference (`uses.address == true`) must NOT be replaced by `CFSTR(...)`.
    let g_deref = graph(
        "macho",
        "aarch64",
        0x1000,
        &[
            ("ff4300d1", "next"),
            ("000000f0", "next"),
            ("001040f9", "next"),
            ("000040b9", "next"), // ldr w0, [x0]
            ("ff430091", "next"),
            ("c0035fd6", "return"),
        ],
        &[],
    );
    let deref_printed = text(&g_deref, &image, profile::current());
    assert!(!deref_printed.contains("CFSTR("), "{deref_printed}");
}
