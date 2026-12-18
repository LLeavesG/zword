//! Frame and stack recovery under the use-types layer (`PassSet::USE_TYPES`,
//! profile bit 37): each case is an ELF or PE x86-64 function given by its
//! instruction bytes, printed under the dispatcher before the layer and
//! under `current()`. The expected text is worked out from the listing
//! beside the case.

use super::DecompilationStatus;
use super::calls::{Callee, CalleeSource, Prototype};
use super::pipeline::{GraphSideInfo, Output, native};
use super::profile::{self, SemanticProfile};
use super::protos;
use super::ssa_build::BuildOptions;
use crate::analysis::{AnalysisStatus, Block, FunctionGraph};
use crate::ir::lift_function_for_schema;

const ENTRY: u64 = 0x1000;
/// The address of the callee a call placeholder `[0xe8, k]` names: the
/// k-th name of the case.
const CALLEES: u64 = 0x9000;

/// Callees by address: `CALLEES + 0x10 * k` takes the case's k-th name,
/// and its prototype is the embedded database's row for the format.
pub(super) struct Named {
    pub(super) format: &'static str,
    pub(super) names: &'static [&'static str],
}

impl Named {
    fn named(&self, address: u64) -> Option<&'static str> {
        let index = address.checked_sub(CALLEES)? / 0x10;
        (address % 0x10 == 0)
            .then(|| self.names.get(index as usize).copied())
            .flatten()
    }
}

impl CalleeSource for Named {
    fn name(&self, address: u64) -> Option<String> {
        self.named(address).map(str::to_owned)
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        let Callee::Address(address) = *callee else {
            return None;
        };
        let family = protos::Family::for_format(self.format)?;
        let found = protos::lookup(family, None, self.named(address)?)?;
        super::callees::convert(found.prototype, self.format, "x86_64")
    }
}

/// One block of instruction bytes from `ENTRY`. A placeholder `[0xe8, k]`
/// is a `call rel32` to the case's k-th callee.
pub(super) fn block(format: &str, instructions: &[&[u8]]) -> FunctionGraph {
    let mut graph = super::macho_cleanup::tests::fixture();
    graph.architecture = "x86_64".to_owned();
    graph.format = format.to_owned();
    graph.exception_cleanup = None;
    graph.status = AnalysisStatus::Complete;
    graph.entry = ENTRY;
    graph.warnings.clear();
    graph.call_targets.clear();
    let template = graph.blocks[0].instructions[0].clone();
    let mut records = Vec::new();
    let mut address = ENTRY;
    for bytes in instructions {
        let call = match bytes {
            [0xe8, index] => {
                let target = CALLEES + 0x10 * u64::from(*index);
                graph.call_targets.push(target);
                let rel = (target as i64 - (address as i64 + 5)) as i32;
                let mut call = vec![0xe8];
                call.extend_from_slice(&rel.to_le_bytes());
                Some(call)
            }
            _ => None,
        };
        let bytes = call.as_deref().unwrap_or(bytes);
        let mut record = template.clone();
        record.address = address;
        record.size = bytes.len() as u32;
        record.bytes = crate::analysis::RecordBytes::new(&bytes);
        record.flow = if call.is_some() { "call" } else { "next" }.into();
        record.text = String::new();
        record.successors.clear();
        address += bytes.len() as u64;
        records.push(record);
    }
    graph.instruction_count = records.len();
    graph.blocks = vec![Block {
        start: ENTRY,
        instructions: records,
        successors: smallvec::SmallVec::new(),
    }];
    graph.limits.max_instructions = 4096;
    graph.limits.max_blocks = 256;
    graph
}

pub(super) fn run_with(
    graph: &FunctionGraph,
    dispatcher: &'static SemanticProfile,
    source: &Named,
) -> Output {
    let selected = profile::for_graph(dispatcher, graph);
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let ir = lift_function_for_schema(graph, selected.ir_schema);
    let side = GraphSideInfo::for_semantics(graph, selected, source);
    native(ir, side, selected, &options, source)
}

/// The text before the layer and with it.
fn texts(
    format: &'static str,
    names: &'static [&'static str],
    instructions: &[&[u8]],
) -> (String, String) {
    texts_under(profile::current(), format, names, instructions)
}

/// The text before the layer, and with it under a later dispatcher.
fn texts_under(
    dispatcher: &'static SemanticProfile,
    format: &'static str,
    names: &'static [&'static str],
    instructions: &[&[u8]],
) -> (String, String) {
    let graph = block(format, instructions);
    let source = Named { format, names };
    let before = run_with(&graph, profile::before_use_types(), &source);
    let after = run_with(&graph, dispatcher, &source);
    assert!(after.profile.has_use_types());
    assert!(!before.profile.has_use_types());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    (before.decompilation.text(), after.decompilation.text())
}

fn signature(text: &str) -> &str {
    text.lines()
        .find(|line| line.contains("sub_1000("))
        .unwrap_or_else(|| panic!("no signature in:\n{text}"))
}

pub(super) fn has(text: &str, line: &str) {
    assert!(
        text.lines().any(|candidate| candidate.trim() == line),
        "missing `{line}` in:\n{text}"
    );
}

#[test]
fn an_epilogue_that_only_restores_registers_reads_no_stack_parameter() {
    // A fragment that ends a function whose frame its caller set up:
    //   mov eax, 1; add rsp, 0x18; pop rbx; pop rbp; ret
    // The pops read entry rsp + 0x18 and + 0x20 only to restore rbx and
    // rbp for the caller of the whole function; nothing printed reads
    // them, so they are no parameters, and no register is padded in
    // front of them.
    let (before, after) = texts(
        "elf",
        &[],
        &[
            &[0xb8, 0x01, 0x00, 0x00, 0x00],
            &[0x48, 0x83, 0xc4, 0x18],
            &[0x5b],
            &[0x5d],
            &[0xc3],
        ],
    );
    assert!(signature(&before).contains("stack_20"), "{before}");
    assert!(signature(&after).contains("sub_1000()"), "{after}");
}

#[test]
fn a_stack_parameter_the_body_reads_is_kept() {
    // mov rax, [rsp + 0x10]; add rax, [rsp + 8]; ret: both slots are read.
    let (before, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x8b, 0x44, 0x24, 0x10],
            &[0x48, 0x03, 0x44, 0x24, 0x08],
            &[0xc3],
        ],
    );
    assert_eq!(signature(&before), signature(&after), "{after}");
    assert!(signature(&after).contains("stack_10"), "{after}");
}

/// A Microsoft x64 frame with a stack cookie around a call of `MoveWindow`,
/// whose fifth and sixth arguments are stored at `rsp + 0x20` and
/// `rsp + 0x28`; `extra` comes after the cookie store and `tail` after the
/// call (by default `xor eax, eax`).
fn cookie_frame(extra: &[&'static [u8]], tail: &[&'static [u8]]) -> (String, String) {
    let mut code: Vec<&[u8]> = vec![
        // sub rsp, 0x48
        &[0x48, 0x83, 0xec, 0x48],
        // mov rax, [rip + 0x2000]: the cookie
        &[0x48, 0x8b, 0x05, 0x00, 0x20, 0x00, 0x00],
        // xor rax, rsp
        &[0x48, 0x31, 0xe0],
        // mov [rsp + 0x38], rax
        &[0x48, 0x89, 0x44, 0x24, 0x38],
    ];
    code.extend_from_slice(extra);
    code.extend_from_slice(&[
        // mov dword [rsp + 0x28], 1
        &[0xc7, 0x44, 0x24, 0x28, 0x01, 0x00, 0x00, 0x00],
        // mov dword [rsp + 0x20], 5
        &[0xc7, 0x44, 0x24, 0x20, 0x05, 0x00, 0x00, 0x00],
        // mov ecx, 1; mov edx, 2; mov r8d, 3; mov r9d, 4
        &[0xb9, 0x01, 0x00, 0x00, 0x00],
        &[0xba, 0x02, 0x00, 0x00, 0x00],
        &[0x41, 0xb8, 0x03, 0x00, 0x00, 0x00],
        &[0x41, 0xb9, 0x04, 0x00, 0x00, 0x00],
        // call MoveWindow
        &[0xe8, 0],
    ]);
    // xor eax, eax: the call is a statement of its own
    code.extend_from_slice(if tail.is_empty() {
        &[&[0x31, 0xc0]]
    } else {
        tail
    });
    code.extend_from_slice(&[
        // mov rcx, [rsp + 0x38]; xor rcx, rsp; call __security_check_cookie
        &[0x48, 0x8b, 0x4c, 0x24, 0x38],
        &[0x48, 0x31, 0xe1],
        &[0xe8, 1],
        // add rsp, 0x48; ret
        &[0x48, 0x83, 0xc4, 0x48],
        &[0xc3],
    ]);
    texts("pe", &["MoveWindow", "__security_check_cookie"], &code)
}

#[test]
fn a_stack_cookie_lets_no_callee_reach_the_stack_arguments() {
    // The cookie is the stack pointer used as a number: it does not make
    // the bytes below the frame's objects reachable, so the stores of
    // the fifth and sixth arguments are shown by the call alone.
    let (before, after) = cookie_frame(&[], &[]);
    has(&before, "*(uint32_t*)(rsp - 0x20) = 1;");
    assert!(!after.contains("(rsp - 0x2"), "{after}");
    assert!(after.contains("MoveWindow(1, 2, 3, 4, 5, 1)"), "{after}");
    assert!(
        after.contains("2 stores of stack arguments shown only as the arguments of their calls"),
        "{after}"
    );
}

#[test]
fn a_frame_object_below_the_stack_arguments_keeps_their_stores() {
    // lea rdx, [rsp + 0x18]; mov [rip + 0x3000], rdx: the address of a
    // frame object below the argument slots is stored where any callee
    // can read it. The argument stores stay in the text.
    let (_, after) = cookie_frame(
        &[
            &[0x48, 0x8d, 0x54, 0x24, 0x18],
            &[0x48, 0x89, 0x15, 0x00, 0x30, 0x00, 0x00],
        ],
        &[],
    );
    has(&after, "*(uint32_t*)(rsp - 0x20) = 1;");
}

#[test]
fn a_stack_cookie_leaves_the_frame_slots_nameable() {
    // inc rcx; mov [rsp + 0x30], rcx before the call and mov rax, [rsp + 0x30]
    // after it: a slot no frame address reaches, at entry offset -0x18.
    // The cookie's exclusive-or with the stack pointer no longer leaves
    // the whole frame memory; the cookie's own slot stays unnamed.
    let (before, after) = cookie_frame(
        &[&[0x48, 0xff, 0xc1], &[0x48, 0x89, 0x4c, 0x24, 0x30]],
        &[&[0x48, 0x8b, 0x44, 0x24, 0x30]],
    );
    has(&before, "*(uint64_t*)(rsp - 0x18) = rcx + 1;");
    has(&after, "local_18 = rcx + 1;");
    has(&after, "return local_18;");
    assert!(!after.contains("local_10"), "{after}");
}

#[test]
fn a_slot_passed_as_an_lpdword_is_declared_dword() {
    // sub rsp, 0x48; mov dword [rsp + 0x30], 0; mov qword [rsp + 0x20], 0;
    // lea r9, [rsp + 0x30]; mov r8d, 0x400; call ReadFile;
    // mov eax, [rsp + 0x30]; add rsp, 0x48; ret. The slot at entry offset
    // -0x18 is ReadFile's lpNumberOfBytesRead, an LPDWORD: the 32-bit
    // object is a DWORD.
    let (before, after) = texts(
        "pe",
        &["ReadFile"],
        &[
            &[0x48, 0x83, 0xec, 0x48],
            &[0xc7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00],
            &[0x48, 0xc7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00],
            &[0x4c, 0x8d, 0x4c, 0x24, 0x30],
            &[0x41, 0xb8, 0x00, 0x04, 0x00, 0x00],
            &[0xe8, 0],
            &[0x8b, 0x44, 0x24, 0x30],
            &[0x48, 0x83, 0xc4, 0x48],
            &[0xc3],
        ],
    );
    has(&before, "uint32_t local_18;");
    has(&after, "DWORD local_18;");
    assert!(after.contains("&local_18"), "{after}");
    assert!(!after.contains("uint32_t local_18"), "{after}");
}

#[test]
fn a_home_space_slot_is_a_local_of_the_function() {
    // Microsoft x64: sub rsp, 0x38; inc rcx; mov [rsp + 0x40], rcx; call
    // GetLastError; mov rax, [rsp + 0x40]; add rsp, 0x38; ret. The slot at
    // entry offset 8 is the home space the caller reserved for this
    // function: no caller object lives there.
    let (before, after) = texts(
        "pe",
        &["GetLastError"],
        &[
            &[0x48, 0x83, 0xec, 0x38],
            &[0x48, 0xff, 0xc1],
            &[0x48, 0x89, 0x4c, 0x24, 0x40],
            &[0xe8, 0],
            &[0x48, 0x8b, 0x44, 0x24, 0x40],
            &[0x48, 0x83, 0xc4, 0x38],
            &[0xc3],
        ],
    );
    has(&before, "*(uint64_t*)(rsp + 8) = rcx + 1;");
    has(&after, "local_res8 = rcx + 1;");
    has(&after, "return local_res8;");
}

#[test]
fn a_home_space_slot_whose_address_is_passed_is_taken() {
    // sub rsp, 0x38; lea rdx, [rsp + 0x48]; call GetExitCodeProcess;
    // mov eax, [rsp + 0x48]; add rsp, 0x38; ret. The callee is given the
    // address of the DWORD its prototype names (LPDWORD) at entry offset
    // 0x10, in the home space.
    let (_, after) = texts(
        "pe",
        &["GetExitCodeProcess"],
        &[
            &[0x48, 0x83, 0xec, 0x38],
            &[0x48, 0x8d, 0x54, 0x24, 0x48],
            &[0xe8, 0],
            &[0x8b, 0x44, 0x24, 0x48],
            &[0x48, 0x83, 0xc4, 0x38],
            &[0xc3],
        ],
    );
    assert!(
        after.contains("GetExitCodeProcess(rcx, &local_res10)"),
        "{after}"
    );
    has(&after, "DWORD local_res10;");
}

#[test]
fn an_untyped_home_space_object_reaches_to_the_end_of_the_home_space() {
    // sub rsp, 0x38; lea rcx, [rsp + 0x40]; call sub_9000; mov rax,
    // [rsp + 0x40]; add rsp, 0x38; ret. Nothing sizes the object at entry
    // offset 8: the callee may fill the home space up to 0x28, so the slot
    // stays memory.
    let (_, after) = texts(
        "pe",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x38],
            &[0x48, 0x8d, 0x4c, 0x24, 0x40],
            &[0xe8, 0],
            &[0x48, 0x8b, 0x44, 0x24, 0x40],
            &[0x48, 0x83, 0xc4, 0x38],
            &[0xc3],
        ],
    );
    assert!(!after.contains("local_res"), "{after}");
}

#[test]
fn a_slot_above_the_home_space_stays_memory() {
    // sub rsp, 0x38; mov [rsp + 0x60], rcx; mov rax, [rsp + 0x60]; add rsp,
    // 0x38; ret: entry offset 0x28 is the caller's fifth argument, not
    // home space.
    let (_, after) = texts(
        "pe",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x38],
            &[0x48, 0x89, 0x4c, 0x24, 0x60],
            &[0x48, 0x8b, 0x44, 0x24, 0x60],
            &[0x48, 0x83, 0xc4, 0x38],
            &[0xc3],
        ],
    );
    assert!(!after.contains("local_res"), "{after}");
}

#[test]
fn a_home_space_slot_the_text_only_stores_to_stays_memory() {
    // mov [rsp + 8], rcx; mov eax, 1; ret: the spill is read, if at all,
    // by code outside the text, so it stays a store to memory.
    let (_, after) = texts(
        "pe",
        &[],
        &[
            &[0x48, 0x89, 0x4c, 0x24, 0x08],
            &[0xb8, 0x01, 0x00, 0x00, 0x00],
            &[0xc3],
        ],
    );
    assert!(!after.contains("local_res"), "{after}");
}

#[test]
fn a_spill_a_thunk_reloads_for_its_jump_stays_memory() {
    // mov [rsp + 8], rcx; sub rsp, 0x28; call GetLastError; add rsp, 0x28;
    // mov rcx, [rsp + 8]; jmp rax. The reload only hands rcx to the jump's
    // target, which the text does not show: the slot stays memory.
    //
    // The use-types layer also makes the jump a tail call (the resolver
    // rule of `structure_tail.rs`: rcx holds its entry value again), so the
    // status goes from partial to complete; both are stated exactly here.
    let graph = block(
        "pe",
        &[
            &[0x48, 0x89, 0x4c, 0x24, 0x08],
            &[0x48, 0x83, 0xec, 0x28],
            &[0xe8, 0],
            &[0x48, 0x83, 0xc4, 0x28],
            &[0x48, 0x8b, 0x4c, 0x24, 0x08],
            &[0xff, 0xe0],
        ],
    );
    let source = Named {
        format: "pe",
        names: &["GetLastError"],
    };
    let before = run_with(&graph, profile::before_use_types(), &source);
    let after = run_with(&graph, profile::current(), &source);
    assert!(after.profile.has_use_types());
    assert!(!before.profile.has_use_types());
    assert_eq!(before.decompilation.status, DecompilationStatus::Partial);
    assert_eq!(after.decompilation.status, DecompilationStatus::Complete);
    let after = after.decompilation.text();
    assert!(after.contains("/* tail call */"), "{after}");
    assert!(!after.contains("local_res"), "{after}");
}

#[test]
fn a_frame_address_compared_with_a_pointer_lets_nothing_reach_the_frame() {
    // sub rsp, 0x18; inc rdi; mov [rsp + 8], rdi; call getpid; lea rax, [rsp + 0x10];
    // cmp rax, rsi; sete cl; mov rax, [rsp + 8]; movzx rcx, cl;
    // add rax, rcx; add rsp, 0x18; ret. The comparison reads the frame
    // address as a number: the spill at entry offset -0x10 is a local.
    let (before, after) = texts(
        "elf",
        &["getpid"],
        &[
            &[0x48, 0x83, 0xec, 0x18],
            &[0x48, 0xff, 0xc7],
            &[0x48, 0x89, 0x7c, 0x24, 0x08],
            &[0xe8, 0],
            &[0x48, 0x8d, 0x44, 0x24, 0x10],
            &[0x48, 0x39, 0xf0],
            &[0x0f, 0x94, 0xc1],
            &[0x48, 0x8b, 0x44, 0x24, 0x08],
            &[0x48, 0x0f, 0xb6, 0xc9],
            &[0x48, 0x01, 0xc8],
            &[0x48, 0x83, 0xc4, 0x18],
            &[0xc3],
        ],
    );
    has(&before, "*(uint64_t*)(rsp - 0x10) = rdi + 1;");
    has(&after, "local_10 = rdi + 1;");
}

#[test]
fn a_char_pointer_argument_does_not_size_a_frame_object() {
    // sub rsp, 0x118; mov byte [rsp + 0x10], 0; lea rdi, [rsp + 0x10];
    // call strlen; add rsp, 0x118; ret. `const char *` points at a
    // string: the callee may read past the first byte, so the byte at
    // entry offset -0x108 is not a one-byte local whose address is taken.
    let (before, after) = texts(
        "elf",
        &["strlen"],
        &[
            &[0x48, 0x81, 0xec, 0x18, 0x01, 0x00, 0x00],
            &[0xc6, 0x44, 0x24, 0x10, 0x00],
            &[0x48, 0x8d, 0x7c, 0x24, 0x10],
            &[0xe8, 0],
            &[0x48, 0x81, 0xc4, 0x18, 0x01, 0x00, 0x00],
            &[0xc3],
        ],
    );
    has(&before, "uint8_t local_108;");
    assert!(!after.contains("uint8_t local_"), "{after}");
}

#[test]
fn a_narrow_reload_of_a_wide_spill_reads_its_low_bits() {
    // sub rsp, 0x18; mov [rsp + 8], rdi; call getpid; mov eax, [rsp + 8];
    // add rsp, 0x18; ret. The slot at entry offset -0x10 is stored only
    // at 64 bits; the 32-bit load reads the low half of what was stored
    // (little-endian).
    let (before, after) = texts(
        "elf",
        &["getpid"],
        &[
            &[0x48, 0x83, 0xec, 0x18],
            &[0x48, 0x89, 0x7c, 0x24, 0x08],
            &[0xe8, 0],
            &[0x8b, 0x44, 0x24, 0x08],
            &[0x48, 0x83, 0xc4, 0x18],
            &[0xc3],
        ],
    );
    has(&before, "*(uint64_t*)(rsp - 0x10) = rdi;");
    has(&after, "local_10 = rdi;");
    assert!(after.contains("(uint32_t)local_10"), "{after}");
    assert!(!after.contains("(rsp"), "{after}");
}

#[test]
fn a_slot_stored_at_two_widths_is_not_one_object() {
    // sub rsp, 0x18; mov [rsp + 8], rdi; mov [rsp + 8], esi; call getpid;
    // mov eax, [rsp + 8]; add rsp, 0x18; ret: a 32-bit store over the
    // 64-bit one leaves the upper half of the old value in place, which
    // no single variable holds.
    let (_, after) = texts(
        "elf",
        &["getpid"],
        &[
            &[0x48, 0x83, 0xec, 0x18],
            &[0x48, 0x89, 0x7c, 0x24, 0x08],
            &[0x89, 0x74, 0x24, 0x08],
            &[0xe8, 0],
            &[0x8b, 0x44, 0x24, 0x08],
            &[0x48, 0x83, 0xc4, 0x18],
            &[0xc3],
        ],
    );
    assert!(!after.contains("(uint32_t)local_10"), "{after}");
}

#[test]
fn a_reload_of_a_spilled_entry_value_is_the_entry_value() {
    // sub rsp, 0x18; mov [rsp + 8], rdx; call getpid; mov rax, [rsp + 8];
    // add rsp, 0x18; ret. The slot's one store spills rdx's entry value,
    // which never changes, and no callee reaches the slot: the reload is
    // rdx and the spill prints nothing.
    let (before, after) = texts(
        "elf",
        &["getpid"],
        &[
            &[0x48, 0x83, 0xec, 0x18],
            &[0x48, 0x89, 0x54, 0x24, 0x08],
            &[0xe8, 0],
            &[0x48, 0x8b, 0x44, 0x24, 0x08],
            &[0x48, 0x83, 0xc4, 0x18],
            &[0xc3],
        ],
    );
    has(&before, "local_10 = rdx;");
    has(&after, "return rdx;");
    assert!(!after.contains("local_10"), "{after}");
}

#[test]
fn a_slot_stored_twice_is_not_forwarded() {
    // As above, with mov [rsp + 8], rsi after the call: the reload reads
    // the second store, so the slot stays a local.
    let (_, after) = texts(
        "elf",
        &["getpid"],
        &[
            &[0x48, 0x83, 0xec, 0x18],
            &[0x48, 0x89, 0x54, 0x24, 0x08],
            &[0xe8, 0],
            &[0x48, 0x89, 0x74, 0x24, 0x08],
            &[0x48, 0x8b, 0x44, 0x24, 0x08],
            &[0x48, 0x83, 0xc4, 0x18],
            &[0xc3],
        ],
    );
    assert!(!after.contains("return rdx;"), "{after}");
}

#[test]
fn a_frame_object_of_two_fields_is_one_structure() {
    // sub rsp, 0x48; mov dword [rsp + 0x20], 1; mov [rsp + 0x28], rsi;
    // lea rdi, [rsp + 0x20]; call sub_9000; mov eax, [rsp + 0x20];
    // add rax, [rsp + 0x28]; add rsp, 0x48; ret. The callee is given the
    // address at entry offset -0x28, the only one the function lets go of:
    // the object there reaches the entry stack pointer, 0x28 bytes, and
    // the function accesses it as 32 bits at 0 and 64 bits at 8.
    let (before, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x48],
            &[0xc7, 0x44, 0x24, 0x20, 0x01, 0x00, 0x00, 0x00],
            &[0x48, 0x89, 0x74, 0x24, 0x28],
            &[0x48, 0x8d, 0x7c, 0x24, 0x20],
            &[0xe8, 0],
            &[0x8b, 0x44, 0x24, 0x20],
            &[0x48, 0x03, 0x44, 0x24, 0x28],
            &[0x48, 0x83, 0xc4, 0x48],
            &[0xc3],
        ],
    );
    has(&before, "*(uint32_t*)(rsp - 0x28) = 1;");
    assert!(!before.contains("local_28"), "{before}");
    let definition = [
        "struct s_1000_1 {",
        "    uint32_t field_0;",
        "    uint8_t pad_4[4];",
        "    uint64_t field_8;",
        "    uint8_t pad_10[0x18];",
        "};",
    ]
    .join("\n");
    assert!(after.starts_with(&definition), "{after}");
    has(&after, "struct s_1000_1 local_28;");
    has(&after, "local_28.field_0 = 1;");
    has(&after, "local_28.field_8 = rsi;");
    assert!(after.contains("sub_9000(&local_28)"), "{after}");
    has(&after, "return local_28.field_0 + local_28.field_8;");
    assert!(!after.contains("rsp - "), "{after}");
    assert!(
        after.contains("a callee given a frame address touches only the object there"),
        "{after}"
    );
}

#[test]
fn a_frame_object_with_unaligned_fields_is_a_packed_structure() {
    // The shape of an `os_log` argument buffer: sub rsp, 0x48;
    // mov dword [rsp + 0x20], 0x4000202; mov [rsp + 0x24], rsi;
    // mov word [rsp + 0x2c], 0x820; mov [rsp + 0x2e], rdx;
    // lea rdi, [rsp + 0x20]; call sub_9000; add rsp, 0x48; ret. The
    // 64-bit fields at 4 and 0xe are at no multiple of 8: every field is
    // packed, so each sits at its offset and the callee reads the bytes
    // the code wrote.
    let (_, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x48],
            &[0xc7, 0x44, 0x24, 0x20, 0x02, 0x02, 0x00, 0x04],
            &[0x48, 0x89, 0x74, 0x24, 0x24],
            &[0x66, 0xc7, 0x44, 0x24, 0x2c, 0x20, 0x08],
            &[0x48, 0x89, 0x54, 0x24, 0x2e],
            &[0x48, 0x8d, 0x7c, 0x24, 0x20],
            &[0xe8, 0],
            &[0x48, 0x83, 0xc4, 0x48],
            &[0xc3],
        ],
    );
    let definition = [
        "struct s_1000_1 {",
        "    uint32_t field_0 __attribute__((packed));",
        "    uint64_t field_4 __attribute__((packed));",
        "    uint16_t field_c __attribute__((packed));",
        "    uint64_t field_e __attribute__((packed));",
        "    uint8_t pad_16[0x12];",
        "};",
    ]
    .join("\n");
    assert!(after.starts_with(&definition), "{after}");
    has(&after, "struct s_1000_1 local_28;");
    has(&after, "local_28.field_0 = 0x4000202;");
    has(&after, "local_28.field_4 = rsi;");
    has(&after, "local_28.field_c = 0x820;");
    has(&after, "local_28.field_e = rdx;");
    assert!(after.contains("sub_9000(&local_28)"), "{after}");
}

#[test]
fn a_taken_slot_read_at_its_low_bits_is_one_object() {
    // sub rsp, 0x28; mov [rsp + 0x10], rdi; lea rdi, [rsp + 0x10];
    // lea rsi, [rsp + 0x18]; call sub_9000; mov eax, [rsp + 0x10];
    // add rax, [rsp + 0x10]; add rsp, 0x28; ret. The object at entry
    // offset -0x18 ends at the next address let go, -0x10: 8 bytes, every
    // store of which is 64 bits wide. The 32-bit load reads its low bits.
    let (before, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x28],
            &[0x48, 0x89, 0x7c, 0x24, 0x10],
            &[0x48, 0x8d, 0x7c, 0x24, 0x10],
            &[0x48, 0x8d, 0x74, 0x24, 0x18],
            &[0xe8, 0],
            &[0x8b, 0x44, 0x24, 0x10],
            &[0x48, 0x03, 0x44, 0x24, 0x10],
            &[0x48, 0x83, 0xc4, 0x28],
            &[0xc3],
        ],
    );
    assert!(before.contains("*(uint32_t*)(rsp - 0x18)"), "{before}");
    has(&after, "uint64_t local_18;");
    has(&after, "local_18 = rdi;");
    assert!(after.contains("sub_9000(&local_18, rsp - 0x10)"), "{after}");
    assert!(after.contains("(uint32_t)local_18 + local_18"), "{after}");
    assert!(!after.contains("rsp - 0x18"), "{after}");
}

#[test]
fn a_store_across_two_frame_objects_leaves_both_memory() {
    // sub rsp, 0x28; mov [rsp + 0x10], rdi; mov [rsp + 0x14], rsi;
    // lea rdi, [rsp + 0x10]; lea rsi, [rsp + 0x18]; call sub_9000;
    // mov rax, [rsp + 0x10]; add rax, [rsp + 0x18]; add rsp, 0x28; ret.
    // The objects at entry offsets -0x18 and -0x10 meet at -0x10, and the
    // 64-bit store at -0x14 writes four bytes of each: it is a field of
    // neither, so both stay memory.
    let (_, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x28],
            &[0x48, 0x89, 0x7c, 0x24, 0x10],
            &[0x48, 0x89, 0x74, 0x24, 0x14],
            &[0x48, 0x8d, 0x7c, 0x24, 0x10],
            &[0x48, 0x8d, 0x74, 0x24, 0x18],
            &[0xe8, 0],
            &[0x48, 0x8b, 0x44, 0x24, 0x10],
            &[0x48, 0x03, 0x44, 0x24, 0x18],
            &[0x48, 0x83, 0xc4, 0x28],
            &[0xc3],
        ],
    );
    assert!(!after.contains("local_"), "{after}");
    assert!(!after.contains("struct "), "{after}");
    has(&after, "*(uint64_t*)(rsp - 0x14) = rsi;");
    assert!(
        after.contains("sub_9000(rsp - 0x18, rsp - 0x10)"),
        "{after}"
    );
}

#[test]
fn a_narrow_store_into_a_wider_field_leaves_the_object_memory() {
    // sub rsp, 0x48; mov [rsp + 0x20], rsi; mov dword [rsp + 0x20], 1;
    // mov [rsp + 0x28], rdx; lea rdi, [rsp + 0x20]; call sub_9000;
    // mov rax, [rsp + 0x20]; add rax, [rsp + 0x28]; add rsp, 0x48; ret.
    // The 32-bit store at entry offset -0x28 writes half of the 64 bits
    // the code reads there: no one field has both widths.
    let (_, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x48],
            &[0x48, 0x89, 0x74, 0x24, 0x20],
            &[0xc7, 0x44, 0x24, 0x20, 0x01, 0x00, 0x00, 0x00],
            &[0x48, 0x89, 0x54, 0x24, 0x28],
            &[0x48, 0x8d, 0x7c, 0x24, 0x20],
            &[0xe8, 0],
            &[0x48, 0x8b, 0x44, 0x24, 0x20],
            &[0x48, 0x03, 0x44, 0x24, 0x28],
            &[0x48, 0x83, 0xc4, 0x48],
            &[0xc3],
        ],
    );
    assert!(!after.contains("local_"), "{after}");
    assert!(!after.contains("struct "), "{after}");
    has(&after, "*(uint32_t*)(rsp - 0x28) = 1;");
}

#[test]
fn overlapping_accesses_leave_a_frame_object_memory() {
    // sub rsp, 0x48; mov [rsp + 0x20], rsi; mov dword [rsp + 0x24], 1;
    // lea rdi, [rsp + 0x20]; call sub_9000; mov rax, [rsp + 0x20];
    // mov ecx, [rsp + 0x24]; add rax, rcx; add rsp, 0x48; ret. The 32
    // bits at entry offset -0x24 lie inside the 64 at -0x28.
    let (_, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x48],
            &[0x48, 0x89, 0x74, 0x24, 0x20],
            &[0xc7, 0x44, 0x24, 0x24, 0x01, 0x00, 0x00, 0x00],
            &[0x48, 0x8d, 0x7c, 0x24, 0x20],
            &[0xe8, 0],
            &[0x48, 0x8b, 0x44, 0x24, 0x20],
            &[0x8b, 0x4c, 0x24, 0x24],
            &[0x48, 0x01, 0xc8],
            &[0x48, 0x83, 0xc4, 0x48],
            &[0xc3],
        ],
    );
    assert!(!after.contains("local_"), "{after}");
    assert!(!after.contains("struct "), "{after}");
    has(&after, "*(uint32_t*)(rsp - 0x24) = 1;");
}

#[test]
fn a_compared_address_of_a_frame_object_is_the_objects_address() {
    // As the two-field object, then lea rcx, [rsp + 0x20]; cmp rax, rcx;
    // sete al; movzx eax, al; add eax, [rsp + 0x20]; add rax, [rsp + 0x28].
    // The address compared with the call's result is the address the
    // callee was given: the object's, not a place in the entry frame.
    let (_, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x48],
            &[0xc7, 0x44, 0x24, 0x20, 0x01, 0x00, 0x00, 0x00],
            &[0x48, 0x89, 0x74, 0x24, 0x28],
            &[0x48, 0x8d, 0x7c, 0x24, 0x20],
            &[0xe8, 0],
            &[0x48, 0x8d, 0x4c, 0x24, 0x20],
            &[0x48, 0x39, 0xc8],
            &[0x0f, 0x94, 0xc0],
            &[0x0f, 0xb6, 0xc0],
            &[0x03, 0x44, 0x24, 0x20],
            &[0x48, 0x03, 0x44, 0x24, 0x28],
            &[0x48, 0x83, 0xc4, 0x48],
            &[0xc3],
        ],
    );
    has(&after, "struct s_1000_1 local_28;");
    assert!(after.contains("sub_9000(&local_28)"), "{after}");
    assert!(after.contains("== (uint64_t)&local_28"), "{after}");
    assert!(!after.contains("rsp - "), "{after}");
}

#[test]
fn a_pointer_loaded_from_a_frame_object_is_converted_from_its_field() {
    // sub rsp, 0x48; mov [rsp + 0x20], rsi; mov dword [rsp + 0x28], 1;
    // lea rdi, [rsp + 0x20]; call sub_9000; mov rax, [rsp + 0x20];
    // mov ecx, [rax]; add ecx, [rax + 4]; mov eax, ecx;
    // add eax, [rsp + 0x28]; add rsp, 0x48; ret. The 64 bits loaded from
    // the object are kept in a pointer to a structure of two 32-bit
    // fields: the object's field is an integer, converted where it is
    // read.
    let (_, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x48],
            &[0x48, 0x89, 0x74, 0x24, 0x20],
            &[0xc7, 0x44, 0x24, 0x28, 0x01, 0x00, 0x00, 0x00],
            &[0x48, 0x8d, 0x7c, 0x24, 0x20],
            &[0xe8, 0],
            &[0x48, 0x8b, 0x44, 0x24, 0x20],
            &[0x8b, 0x08],
            &[0x03, 0x48, 0x04],
            &[0x89, 0xc8],
            &[0x03, 0x44, 0x24, 0x28],
            &[0x48, 0x83, 0xc4, 0x48],
            &[0xc3],
        ],
    );
    has(&after, "struct s_1000_2 local_28;");
    has(
        &after,
        "struct s_1000_1 *v1 = (struct s_1000_1 *)local_28.field_0;",
    );
    has(
        &after,
        "return v1->field_0 + v1->field_4 + local_28.field_8;",
    );
    assert!(!after.contains("rsp - "), "{after}");
}

#[test]
fn a_typed_pointer_loaded_from_a_frame_object_is_converted_from_its_field() {
    // As above, but the pointer is read and written at one offset only:
    // mov ecx, [rax]; inc ecx; mov [rax], ecx; mov eax, ecx. It is a
    // `uint32_t *`, and the load that gives it its value is the field
    // under that cast, where memory printed `*(uint32_t **)(rsp - 0x28)`.
    let (before, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x48],
            &[0x48, 0x89, 0x74, 0x24, 0x20],
            &[0xc7, 0x44, 0x24, 0x28, 0x01, 0x00, 0x00, 0x00],
            &[0x48, 0x8d, 0x7c, 0x24, 0x20],
            &[0xe8, 0],
            &[0x48, 0x8b, 0x44, 0x24, 0x20],
            &[0x8b, 0x08],
            &[0xff, 0xc1],
            &[0x89, 0x08],
            &[0x89, 0xc8],
            &[0x03, 0x44, 0x24, 0x28],
            &[0x48, 0x83, 0xc4, 0x48],
            &[0xc3],
        ],
    );
    has(&before, "uint32_t *v1 = *(uint32_t **)(rsp - 0x28);");
    has(&after, "struct s_1000_1 local_28;");
    has(&after, "uint32_t *v1 = (uint32_t *)local_28.field_0;");
    assert!(!after.contains("rsp - "), "{after}");
}

#[test]
fn a_pointer_reloaded_after_a_call_reads_the_same_local_that_was_stored() {
    // Make an integer from rsi before the spill. This prevents forwarding
    // the incoming register, and the slot itself has no pointer type.
    let graph = block(
        "elf",
        &[
            &[0x48, 0x83, 0xec, 0x48],       // sub rsp, 0x48
            &[0x48, 0x83, 0xc6, 0x08],       // add rsi, 8
            &[0x48, 0x89, 0x74, 0x24, 0x20], // mov [rsp+0x20], rsi
            &[0xe8, 0],
            &[0x48, 0x8b, 0x44, 0x24, 0x20], // mov rax, [rsp+0x20]
            &[0x8b, 0x08],                   // mov ecx, [rax]
            &[0xff, 0xc1],                   // inc ecx
            &[0x89, 0x08],                   // mov [rax], ecx
            &[0x89, 0xc8],                   // mov eax, ecx
            &[0x48, 0x83, 0xc4, 0x48],
            &[0xc3],
        ],
    );
    let source = Named {
        format: "elf",
        names: &[],
    };
    let before = run_with(&graph, profile::before_frame_pointer_loads(), &source)
        .decompilation
        .text();
    let after = run_with(&graph, profile::current(), &source)
        .decompilation
        .text();
    for text in [&before, &after] {
        assert!(text.contains("local_28 = "), "{text}");
    }
    assert!(before.contains("*(uint32_t **)(rsp - 0x28)"), "{before}");
    assert!(after.contains(" = (uint32_t *)local_28;"), "{after}");
    assert!(!after.contains("rsp - 0x28"), "{after}");
}

#[test]
fn a_frame_object_in_the_home_space_ends_with_it() {
    // Microsoft x64: sub rsp, 0x38; mov dword [rsp + 0x40], 1;
    // mov [rsp + 0x48], rdx; lea rcx, [rsp + 0x40]; call sub_9000;
    // mov eax, [rsp + 0x40]; add rax, [rsp + 0x48]; add rsp, 0x38; ret.
    // The object at entry offset 8 reaches the end of the home space,
    // 0x28: 0x20 bytes the caller reserved for this function.
    let (_, after) = texts(
        "pe",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x38],
            &[0xc7, 0x44, 0x24, 0x40, 0x01, 0x00, 0x00, 0x00],
            &[0x48, 0x89, 0x54, 0x24, 0x48],
            &[0x48, 0x8d, 0x4c, 0x24, 0x40],
            &[0xe8, 0],
            &[0x8b, 0x44, 0x24, 0x40],
            &[0x48, 0x03, 0x44, 0x24, 0x48],
            &[0x48, 0x83, 0xc4, 0x38],
            &[0xc3],
        ],
    );
    let definition = [
        "struct s_1000_1 {",
        "    uint32_t field_0;",
        "    uint8_t pad_4[4];",
        "    uint64_t field_8;",
        "    uint8_t pad_10[0x10];",
        "};",
    ]
    .join("\n");
    assert!(after.starts_with(&definition), "{after}");
    has(&after, "struct s_1000_1 local_res8;");
    has(&after, "local_res8.field_8 = rdx;");
    assert!(after.contains("sub_9000(&local_res8)"), "{after}");
    assert!(!after.contains("rsp + "), "{after}");
}

#[test]
fn a_hidden_register_save_inside_a_frame_object_is_padding() {
    // push rbx; sub rsp, 0x40; mov rbx, rsi; the two-field object at entry
    // offset -0x28; add rax, rbx; add rsp, 0x40; pop rbx; ret. The save of
    // rbx at entry offset -8 lies inside the object, which reaches the
    // entry stack pointer; the text shows neither the save nor its
    // restore, so the definition has no field there.
    let (_, after) = texts(
        "elf",
        &[],
        &[
            &[0x53],
            &[0x48, 0x83, 0xec, 0x40],
            &[0x48, 0x89, 0xf3],
            &[0xc7, 0x44, 0x24, 0x20, 0x01, 0x00, 0x00, 0x00],
            &[0x48, 0x89, 0x74, 0x24, 0x28],
            &[0x48, 0x8d, 0x7c, 0x24, 0x20],
            &[0xe8, 0],
            &[0x8b, 0x44, 0x24, 0x20],
            &[0x48, 0x03, 0x44, 0x24, 0x28],
            &[0x48, 0x01, 0xd8],
            &[0x48, 0x83, 0xc4, 0x40],
            &[0x5b],
            &[0xc3],
        ],
    );
    let definition = [
        "struct s_1000_1 {",
        "    uint32_t field_0;",
        "    uint8_t pad_4[4];",
        "    uint64_t field_8;",
        "    uint8_t pad_10[0x18];",
        "};",
    ]
    .join("\n");
    assert!(after.starts_with(&definition), "{after}");
    has(&after, "struct s_1000_1 local_28;");
    assert!(after.contains("saves of rbx not shown"), "{after}");
}

#[test]
fn a_store_of_zero_across_two_taken_slots_is_a_store_to_each() {
    // sub rsp, 0x28; mov qword [rsp + 0x10], 0; lea rdi, [rsp + 0x10];
    // lea rsi, [rsp + 0x14]; lea rdx, [rsp + 0x18]; call sub_9000;
    // mov eax, [rsp + 0x10]; add eax, [rsp + 0x14]; add rsp, 0x28; ret.
    // The objects at entry offsets -0x18 and -0x14 are four bytes each,
    // and one 64-bit store of 0 initializes both: it writes 0 to each.
    let (before, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x28],
            &[0x48, 0xc7, 0x44, 0x24, 0x10, 0x00, 0x00, 0x00, 0x00],
            &[0x48, 0x8d, 0x7c, 0x24, 0x10],
            &[0x48, 0x8d, 0x74, 0x24, 0x14],
            &[0x48, 0x8d, 0x54, 0x24, 0x18],
            &[0xe8, 0],
            &[0x8b, 0x44, 0x24, 0x10],
            &[0x03, 0x44, 0x24, 0x14],
            &[0x48, 0x83, 0xc4, 0x28],
            &[0xc3],
        ],
    );
    has(&before, "*(uint64_t*)(rsp - 0x18) = 0;");
    has(&after, "uint32_t local_18, local_14;");
    has(&after, "local_18 = local_14 = 0;");
    assert!(
        after.contains("sub_9000(&local_18, &local_14, rsp - 0x10)"),
        "{after}"
    );
    has(&after, "return local_18 + local_14;");
}

#[test]
fn stores_of_zero_across_fields_are_stores_to_each_field() {
    // sub rsp, 0x48; mov qword [rsp + 0x20], 0; mov qword [rsp + 0x28], 0;
    // lea rdi, [rsp + 0x20]; call sub_9000; mov eax, [rsp + 0x28];
    // sub eax, [rsp + 0x20]; add rsp, 0x48; ret. The code reads 32 bits
    // at offsets 0 and 8 of the object and zeroes its first 16 bytes with
    // two 64-bit stores: each writes a field the code reads and the four
    // bytes after it, a field of its own.
    let (_, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x48],
            &[0x48, 0xc7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00],
            &[0x48, 0xc7, 0x44, 0x24, 0x28, 0x00, 0x00, 0x00, 0x00],
            &[0x48, 0x8d, 0x7c, 0x24, 0x20],
            &[0xe8, 0],
            &[0x8b, 0x44, 0x24, 0x28],
            &[0x2b, 0x44, 0x24, 0x20],
            &[0x48, 0x83, 0xc4, 0x48],
            &[0xc3],
        ],
    );
    let definition = [
        "struct s_1000_1 {",
        "    uint32_t field_0;",
        "    uint32_t field_4;",
        "    uint32_t field_8;",
        "    uint32_t field_c;",
        "    uint8_t pad_10[0x18];",
        "};",
    ]
    .join("\n");
    assert!(after.starts_with(&definition), "{after}");
    has(
        &after,
        "local_28.field_0 = local_28.field_4 = local_28.field_8 = local_28.field_c = 0;",
    );
    has(&after, "return local_28.field_8 - local_28.field_0;");
    assert!(!after.contains("rsp - "), "{after}");
}

#[test]
fn a_store_of_zero_that_leaves_the_objects_is_not_split() {
    // sub rsp, 0x28; mov qword [rsp + 0xc], 0; mov [rsp + 0x10], rsi;
    // lea rdi, [rsp + 0x10]; lea rsi, [rsp + 0x18]; call sub_9000;
    // mov rax, [rsp + 0x10]; add rax, [rsp + 0x10]; add rsp, 0x28; ret.
    // The store of 0 at entry offset -0x1c writes four bytes below the
    // object at -0x18, which belong to no object: it stays one store to
    // memory, and so does the object it reaches into.
    let (_, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x28],
            &[0x48, 0xc7, 0x44, 0x24, 0x0c, 0x00, 0x00, 0x00, 0x00],
            &[0x48, 0x89, 0x74, 0x24, 0x10],
            &[0x48, 0x8d, 0x7c, 0x24, 0x10],
            &[0x48, 0x8d, 0x74, 0x24, 0x18],
            &[0xe8, 0],
            &[0x48, 0x8b, 0x44, 0x24, 0x10],
            &[0x48, 0x03, 0x44, 0x24, 0x10],
            &[0x48, 0x83, 0xc4, 0x28],
            &[0xc3],
        ],
    );
    has(&after, "*(uint64_t*)(rsp - 0x1c) = 0;");
    assert!(!after.contains("local_"), "{after}");
}

#[test]
fn a_store_of_zero_with_a_piece_that_is_no_field_leaves_all_it_writes_memory() {
    // sub rsp, 0x28; mov qword [rsp + 0x10], 0; mov [rsp + 0x14], si;
    // lea rdi, [rsp + 0x10]; lea rsi, [rsp + 0x14]; lea rdx, [rsp + 0x18];
    // call sub_9000; mov eax, [rsp + 0x10]; add eax, [rsp + 0x14];
    // add rsp, 0x28; ret. The object at -0x14 is stored at 16 bits and
    // loaded at 32, so it stays memory, and the store of 0 that writes it
    // with the object at -0x18 cannot be printed in pieces: that object
    // stays memory too, though alone it is one 32-bit slot.
    let (_, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x28],
            &[0x48, 0xc7, 0x44, 0x24, 0x10, 0x00, 0x00, 0x00, 0x00],
            &[0x66, 0x89, 0x74, 0x24, 0x14],
            &[0x48, 0x8d, 0x7c, 0x24, 0x10],
            &[0x48, 0x8d, 0x74, 0x24, 0x14],
            &[0x48, 0x8d, 0x54, 0x24, 0x18],
            &[0xe8, 0],
            &[0x8b, 0x44, 0x24, 0x10],
            &[0x03, 0x44, 0x24, 0x14],
            &[0x48, 0x83, 0xc4, 0x28],
            &[0xc3],
        ],
    );
    has(&after, "*(uint64_t*)(rsp - 0x18) = 0;");
    assert!(!after.contains("local_"), "{after}");
    assert!(
        after.contains("sub_9000(rsp - 0x18, rsp - 0x14, rsp - 0x10)"),
        "{after}"
    );
}

#[test]
fn a_frame_object_is_reported_as_inferred() {
    // The two-field object: the reply's metadata lists the local with its
    // structure, labelled inferred from use, never observed.
    let graph = block(
        "elf",
        &[
            &[0x48, 0x83, 0xec, 0x48],
            &[0xc7, 0x44, 0x24, 0x20, 0x01, 0x00, 0x00, 0x00],
            &[0x48, 0x89, 0x74, 0x24, 0x28],
            &[0x48, 0x8d, 0x7c, 0x24, 0x20],
            &[0xe8, 0],
            &[0x8b, 0x44, 0x24, 0x20],
            &[0x48, 0x03, 0x44, 0x24, 0x28],
            &[0x48, 0x83, 0xc4, 0x48],
            &[0xc3],
        ],
    );
    let source = Named {
        format: "elf",
        names: &[],
    };
    let output = run_with(&graph, profile::current(), &source);
    let types = output
        .decompilation
        .library_types
        .as_ref()
        .expect("the frame object is reported");
    let row = types
        .inferred
        .iter()
        .find(|row| row.name == "local_28")
        .expect("a row for the object");
    assert_eq!(row.ty, "struct s_1000_1");
    assert_eq!(row.kind, "local");
    assert_eq!(row.source, "inferred_from_use");
    assert!(row.role.contains("0x28 bytes"), "{}", row.role);
}

#[test]
fn a_prototype_sizes_a_frame_object_and_an_address_inside_it_is_a_field() {
    // Microsoft x64: sub rsp, 0x48; mov qword [rsp + 0x20], 0;
    // mov qword [rsp + 0x28], 0; lea rdx, [rsp + 0x20];
    // call GetClientRect; lea rcx, [rsp + 0x28]; call sub_9010;
    // mov eax, [rsp + 0x28]; sub eax, [rsp + 0x20]; add rsp, 0x48; ret.
    // GetClientRect's second parameter is an LPRECT, and a RECT is 16
    // bytes: the object at entry offset -0x28 does not end at the next
    // address let go of, -0x20, which is the address of the field at
    // offset 8 of the same object. Beyond the RECT it reaches, as an
    // object no prototype sizes, the next address let go of: here none,
    // so the entry stack pointer.
    let code: &[&[u8]] = &[
        &[0x48, 0x83, 0xec, 0x48],
        &[0x48, 0xc7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00],
        &[0x48, 0xc7, 0x44, 0x24, 0x28, 0x00, 0x00, 0x00, 0x00],
        &[0x48, 0x8d, 0x54, 0x24, 0x20],
        &[0xe8, 0],
        &[0x48, 0x8d, 0x4c, 0x24, 0x28],
        &[0xe8, 1],
        &[0x8b, 0x44, 0x24, 0x28],
        &[0x2b, 0x44, 0x24, 0x20],
        &[0x48, 0x83, 0xc4, 0x48],
        &[0xc3],
    ];
    let names = &["GetClientRect"];
    let (before, after) = texts_under(profile::before_named_objects(), "pe", names, code);
    assert!(
        before.contains("GetClientRect(rcx, rsp - 0x28)"),
        "{before}"
    );
    let definition = [
        "struct s_1000_1 {",
        "    uint32_t field_0;",
        "    uint32_t field_4;",
        "    uint32_t field_8;",
        "    uint32_t field_c;",
        "    uint8_t pad_10[0x18];",
        "};",
    ]
    .join("\n");
    assert!(after.starts_with(&definition), "{after}");
    has(&after, "struct s_1000_1 local_28;");
    has(
        &after,
        "local_28.field_0 = local_28.field_4 = local_28.field_8 = local_28.field_c = 0;",
    );
    assert!(after.contains("GetClientRect(rcx, &local_28)"), "{after}");
    assert!(after.contains("sub_9010(&local_28.field_8)"), "{after}");
    has(&after, "return local_28.field_8 - local_28.field_0;");
    assert!(!after.contains("rsp - "), "{after}");
    // Semantic bit 115: the object is the RECT itself.
    let (_, named) = texts("pe", names, code);
    has(&named, "RECT local_28;");
    has(
        &named,
        "local_28.left = local_28.top = local_28.right = local_28.bottom = 0;",
    );
    assert!(named.contains("sub_9010(&local_28.right)"), "{named}");
    assert!(!named.contains("rsp - "), "{named}");
}

#[test]
fn a_spilled_vector_register_is_a_128_bit_local() {
    // push rbx; sub rsp, 0x20; mov rbx, rsi; movups xmm0, [rdi];
    // movaps [rsp], xmm0; call sub_9000; movaps xmm0, [rsp];
    // movups [rbx], xmm0; add rsp, 0x20; pop rbx; ret. The 16 bytes at
    // entry offset -0x28 are stored and loaded whole, and no frame
    // address is let go of: a `uint128_t` local, by the rules of the
    // narrower slots.
    let (before, after) = texts(
        "elf",
        &[],
        &[
            &[0x53],
            &[0x48, 0x83, 0xec, 0x20],
            &[0x48, 0x89, 0xf3],
            &[0x0f, 0x10, 0x07],
            &[0x0f, 0x29, 0x04, 0x24],
            &[0xe8, 0],
            &[0x0f, 0x28, 0x04, 0x24],
            &[0x0f, 0x11, 0x03],
            &[0x48, 0x83, 0xc4, 0x20],
            &[0x5b],
            &[0xc3],
        ],
    );
    assert!(before.contains("*(uint128_t*)(rsp - 0x28)"), "{before}");
    has(&after, "uint128_t local_28;");
    assert!(!after.contains("rsp - "), "{after}");
}

#[test]
fn a_prototype_structure_is_the_least_a_frame_object_holds() {
    // sub rsp, 0x38; mov [rsp + 0x10], rdx; mov [rsp + 0x20], rcx;
    // lea rsi, [rsp + 0x10]; call clock_gettime; mov rax, [rsp + 0x20];
    // add rax, [rsp + 0x10]; add rsp, 0x38; ret. The prototype's
    // `struct timespec *` says the object at entry offset -0x28 holds 16
    // bytes at least; a parameter of that type may also be the first of
    // an array (`times[2]`), so the object still reaches the next address
    // let go of, here the entry stack pointer, and the 64 bits at -0x18
    // are a field of it, not a local of their own that no callee sees.
    let code: &[&[u8]] = &[
        &[0x48, 0x83, 0xec, 0x38],
        &[0x48, 0x89, 0x54, 0x24, 0x10],
        &[0x48, 0x89, 0x4c, 0x24, 0x20],
        &[0x48, 0x8d, 0x74, 0x24, 0x10],
        &[0xe8, 0],
        &[0x48, 0x8b, 0x44, 0x24, 0x20],
        &[0x48, 0x03, 0x44, 0x24, 0x10],
        &[0x48, 0x83, 0xc4, 0x38],
        &[0xc3],
    ];
    let names = &["clock_gettime"];
    let (_, after) = texts_under(profile::before_named_objects(), "elf", names, code);
    has(&after, "struct s_1000_1 local_28;");
    has(&after, "local_28.field_0 = rdx;");
    has(&after, "local_28.field_10 = rcx;");
    assert!(after.contains("clock_gettime(rdi, &local_28)"), "{after}");
    assert!(!after.contains("local_18"), "{after}");
    assert!(after.contains("    uint8_t pad_18[0x10];"), "{after}");
    // Semantic bit 115: `clock_gettime` fills one `struct timespec`, not an
    // array, so the object ends there.
    let (_, named) = texts("elf", names, code);
    has(&named, "struct timespec local_28;");
    has(&named, "local_28.tv_sec = rdx;");
    // The 64 bits at -0x18 are a spill of rcx, which the callee is taken
    // not to reach.
    has(&named, "return rcx + (uint64_t)local_28.tv_sec;");
    let assumed = "a callee given a frame address touches only the object there";
    assert!(named.contains(assumed), "{named}");
}

fn store_table_bytes(count: usize) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let frame_bytes = (count * 8) as u32;
    let mut sub = vec![0x48, 0x81, 0xec];
    sub.extend_from_slice(&frame_bytes.to_le_bytes());
    out.push(sub);
    for i in 0..count {
        let disp = (i * 8) as u32;
        let mut st = vec![0x48, 0x89, 0xb4, 0x24];
        st.extend_from_slice(&disp.to_le_bytes());
        out.push(st);
    }
    // lea rdi, [rsp]
    out.push(vec![0x48, 0x8d, 0x3c, 0x24]);
    // call sub_9000
    out.push(vec![0xe8, 0]);
    // mov rax, [rsp]
    out.push(vec![0x48, 0x8b, 0x04, 0x24]);
    // add rax, [rsp + (count - 1) * 8]
    let last_disp = ((count - 1) * 8) as u32;
    let mut add = vec![0x48, 0x03, 0x84, 0x24];
    add.extend_from_slice(&last_disp.to_le_bytes());
    out.push(add);
    let mut ep = vec![0x48, 0x81, 0xc4];
    ep.extend_from_slice(&frame_bytes.to_le_bytes());
    out.push(ep);
    out.push(vec![0xc3]);
    out
}

#[test]
fn homogeneous_64_element_table_is_frame_array_and_keeps_archived_parity() {
    let raw = store_table_bytes(64);
    let slices: Vec<&[u8]> = raw.iter().map(Vec::as_slice).collect();
    let (_, before_arrays) = texts_under(profile::before_frame_arrays(), "elf", &[], &slices);
    has(&before_arrays, "struct s_1000_1 local_200;");
    assert!(
        before_arrays.contains("sub_9000(&local_200)"),
        "{before_arrays}"
    );

    let (_, after) = texts("elf", &[], &slices);
    has(&after, "uint64_t local_200[64];");
    assert!(after.contains("local_200[0] = "), "{after}");
    assert!(after.contains("local_200[63] = "), "{after}");
    assert!(after.contains("sub_9000(local_200)"), "{after}");
    has(&after, "return local_200[0] + local_200[63];");
    assert!(!after.contains("struct s_"), "{after}");
    assert!(!after.contains("&local_200"), "{after}");
    assert!(!after.contains("rsp - "), "{after}");

    let g = block("elf", &slices);
    let output = run_with(
        &g,
        profile::current(),
        &Named {
            format: "elf",
            names: &[],
        },
    );
    let types = output.decompilation.library_types.as_ref().unwrap();
    let row = types
        .inferred
        .iter()
        .find(|row| row.name == "local_200")
        .expect("metadata row for local_200");
    assert_eq!(row.ty, "uint64_t[64]");
    assert_eq!(row.c_type, "uint64_t[64]");
}

#[test]
fn homogeneous_80_element_table_bypasses_max_fields_and_max_structs() {
    let raw = store_table_bytes(80);
    let slices: Vec<&[u8]> = raw.iter().map(Vec::as_slice).collect();
    let (_, before_arrays) = texts_under(profile::before_frame_arrays(), "elf", &[], &slices);
    // Before FRAME_ARRAYS, >64 fields hits MAX_FIELDS and collapses to raw memory.
    assert!(
        before_arrays.contains("*(uint64_t*)(rsp - 0x280)"),
        "{before_arrays}"
    );
    assert!(!before_arrays.contains("local_280"), "{before_arrays}");

    let (_, after) = texts("elf", &[], &slices);
    has(&after, "uint64_t local_280[80];");
    assert!(after.contains("local_280[0] = "), "{after}");
    assert!(after.contains("local_280[79] = "), "{after}");
    assert!(after.contains("sub_9000(local_280)"), "{after}");
    has(&after, "return local_280[0] + local_280[79];");
    assert!(!after.contains("struct s_"), "{after}");
    assert!(!after.contains("rsp - "), "{after}");
}

#[test]
fn canary_adjacent_table_stops_before_canary_and_callee_saves() {
    let mut g = super::macho_cleanup::tests::fixture();
    g.architecture = "x86_64".to_owned();
    g.format = "elf".to_owned();
    g.exception_cleanup = None;
    g.status = AnalysisStatus::Complete;
    g.entry = ENTRY;
    g.warnings.clear();
    g.call_targets.clear();
    let template = g.blocks[0].instructions[0].clone();

    // push rbx; sub rsp, 0x208 (rbx at -8, canary at -0x10, 64*u64 table at -0x210..-0x10)
    // mov rax, fs:[0x28]; mov [rsp + 0x200], rax
    let mut b0_bytes: Vec<(&str, Vec<u8>)> = vec![
        ("next", vec![0x53]),
        ("next", vec![0x48, 0x81, 0xec, 0x08, 0x02, 0x00, 0x00]),
        (
            "next",
            vec![0x64, 0x48, 0x8b, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00],
        ),
        ("next", vec![0x48, 0x89, 0x84, 0x24, 0x00, 0x02, 0x00, 0x00]),
    ];
    for i in 0..64u32 {
        let disp = i * 8;
        let mut st = vec![0x48, 0x89, 0xb4, 0x24];
        st.extend_from_slice(&disp.to_le_bytes());
        b0_bytes.push(("next", st));
    }
    // lea rdi, [rsp]; call sub_9000
    b0_bytes.push(("next", vec![0x48, 0x8d, 0x3c, 0x24]));
    b0_bytes.push(("call", vec![0xe8, 0]));
    // mov rcx, [rsp + 0x200]; xor rcx, fs:[0x28]; je ok (after 5-byte fail call)
    b0_bytes.push(("next", vec![0x48, 0x8b, 0x8c, 0x24, 0x00, 0x02, 0x00, 0x00]));
    b0_bytes.push((
        "next",
        vec![0x64, 0x48, 0x33, 0x0c, 0x25, 0x28, 0x00, 0x00, 0x00],
    ));
    b0_bytes.push(("cond_branch", vec![0x0f, 0x84, 5, 0, 0, 0]));

    let mut addr = ENTRY;
    let mut b0_records = Vec::new();
    for (flow, raw) in &b0_bytes {
        let bytes = if *flow == "call" {
            let target = CALLEES + 0x10 * u64::from(raw[1]);
            g.call_targets.push(target);
            let rel = (target as i64 - (addr as i64 + 5)) as i32;
            let mut c = vec![0xe8];
            c.extend_from_slice(&rel.to_le_bytes());
            c
        } else {
            raw.clone()
        };
        let mut rec = template.clone();
        rec.address = addr;
        rec.size = bytes.len() as u32;
        rec.bytes = crate::analysis::RecordBytes::new(&bytes);
        rec.flow = (*flow).into();
        rec.text = String::new();
        rec.successors.clear();
        addr += bytes.len() as u64;
        b0_records.push(rec);
    }
    let fail_addr = addr;
    let ok_addr = fail_addr + 5;
    b0_records.last_mut().unwrap().successors = smallvec::smallvec![ok_addr, fail_addr];

    let fail_target = CALLEES + 0x20;
    g.call_targets.push(fail_target);
    let fail_rel = (fail_target as i64 - (fail_addr as i64 + 5)) as i32;
    let mut fail_bytes = vec![0xe8];
    fail_bytes.extend_from_slice(&fail_rel.to_le_bytes());
    let mut fail_rec = template.clone();
    fail_rec.address = fail_addr;
    fail_rec.size = 5;
    fail_rec.bytes = crate::analysis::RecordBytes::new(&fail_bytes);
    fail_rec.flow = "call".into();
    fail_rec.text = String::new();
    fail_rec.successors.clear();

    let ok_raw: [&[u8]; 4] = [
        &[0x48, 0x8b, 0x04, 0x24],
        &[0x48, 0x81, 0xc4, 0x08, 0x02, 0x00, 0x00],
        &[0x5b],
        &[0xc3],
    ];
    let mut ok_addr_cur = ok_addr;
    let mut ok_records = Vec::new();
    for (idx, bytes) in ok_raw.iter().enumerate() {
        let mut rec = template.clone();
        rec.address = ok_addr_cur;
        rec.size = bytes.len() as u32;
        rec.bytes = crate::analysis::RecordBytes::new(bytes);
        rec.flow = if idx + 1 == ok_raw.len() {
            "return"
        } else {
            "next"
        }
        .into();
        rec.text = String::new();
        rec.successors.clear();
        ok_addr_cur += bytes.len() as u64;
        ok_records.push(rec);
    }

    g.instruction_count = b0_records.len() + 1 + ok_records.len();
    g.blocks = vec![
        Block {
            start: ENTRY,
            instructions: b0_records,
            successors: smallvec::smallvec![ok_addr, fail_addr],
        },
        Block {
            start: fail_addr,
            instructions: vec![fail_rec],
            successors: smallvec::SmallVec::new(),
        },
        Block {
            start: ok_addr,
            instructions: ok_records,
            successors: smallvec::SmallVec::new(),
        },
    ];
    g.limits.max_instructions = 4096;
    g.limits.max_blocks = 256;

    let source = Named {
        format: "elf",
        names: &["consume", "consume_inner", "__stack_chk_fail"],
    };
    let after = run_with(&g, profile::current(), &source)
        .decompilation
        .text();
    has(&after, "uint64_t local_210[64];");
    assert!(after.contains("consume(local_210)"), "{after}");
    assert!(!after.contains("struct s_"), "{after}");
    assert!(!after.contains("pad_"), "{after}");
    assert!(!after.contains("rsp - "), "{after}");
}

#[test]
fn small_or_sparse_structs_remain_structs_under_frame_arrays() {
    // 2 heterogeneous fields at offsets 0 (32-bit) and 8 (64-bit): stays struct s_1000_1.
    let (_, after) = texts(
        "elf",
        &[],
        &[
            &[0x48, 0x83, 0xec, 0x48],
            &[0xc7, 0x44, 0x24, 0x20, 0x01, 0x00, 0x00, 0x00],
            &[0x48, 0x89, 0x74, 0x24, 0x28],
            &[0x48, 0x8d, 0x7c, 0x24, 0x20],
            &[0xe8, 0],
            &[0x8b, 0x44, 0x24, 0x20],
            &[0x48, 0x03, 0x44, 0x24, 0x28],
            &[0x48, 0x83, 0xc4, 0x48],
            &[0xc3],
        ],
    );
    has(&after, "struct s_1000_1 local_28;");
    assert!(!after.contains("local_28["), "{after}");
}
