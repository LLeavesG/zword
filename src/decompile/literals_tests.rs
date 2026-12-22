//! Constant addresses printed as strings and data names (`literals`).
//!
//! The image fixtures are real machine code (Mach-O arm64 `adrp`+`add`,
//! ELF and PE x86-64 RIP-relative `lea`) lifted through the whole pipeline,
//! with a synthetic image: the strings, sections and symbols are given by
//! hand, as a symbol table and the string sections of a real image would.

use super::*;
use crate::analysis::{AnalysisStatus, Block, FunctionGraph, InstructionRecord};
use crate::decompile::callees::literal_fixture;
use crate::decompile::calls::{CalleeSource, NoCallees};
use crate::decompile::pipeline::{self, Context};
use crate::decompile::profile;
use crate::decompile::tokens::{EntityRef, TokenKind};

/// A string section: start, bytes, holds strings only.
struct Section {
    start: u64,
    bytes: Vec<u8>,
    pure: bool,
}

/// An image's strings and names, as `callees::CalleeNames` would read them.
struct Image {
    sections: Vec<Section>,
    wide: bool,
    /// (start, size, name); a size of zero names only the start.
    data: Vec<(u64, u64, &'static str)>,
    functions: Vec<(u64, &'static str)>,
}

impl CalleeSource for Image {
    fn name(&self, address: u64) -> Option<String> {
        self.functions
            .iter()
            .find(|(start, _)| *start == address)
            .map(|(_, name)| (*name).to_owned())
    }

    fn function_start(&self, address: u64) -> Option<(String, bool)> {
        self.name(address).map(|name| (name, false))
    }

    fn constant_literals(&self) -> Option<&dyn LiteralSource> {
        Some(self)
    }
}

impl LiteralSource for Image {
    fn string_window(&self, address: u64, max: usize) -> Option<StringWindow> {
        let section = self.sections.iter().find(|section| {
            (section.start..section.start + section.bytes.len() as u64).contains(&address)
        })?;
        let at = (address - section.start) as usize;
        Some(StringWindow {
            bytes: section.bytes[at..section.bytes.len().min(at + max)].to_vec(),
            previous: at.checked_sub(1).map(|before| section.bytes[before]),
            pure: section.pure,
            wide: self.wide,
        })
    }

    fn data_symbol(&self, address: u64) -> Option<(u64, String)> {
        self.data
            .iter()
            .find(|&&(start, size, _)| {
                address == start || (start < address && address < start + size)
            })
            .map(|&(start, _, name)| (start, name.to_owned()))
    }
}

/// The same image without its strings and names: the answers a replay of
/// recorded callee answers has.
struct Names<'a>(&'a Image);

impl CalleeSource for Names<'_> {
    fn name(&self, address: u64) -> Option<String> {
        self.0.name(address)
    }
}

fn record(address: u64, bytes: &str, flow: &str, successors: &[u64]) -> InstructionRecord {
    InstructionRecord {
        address,
        size: (bytes.len() / 2) as u32,
        bytes: crate::analysis::RecordBytes::from_hex(&bytes.to_owned()).unwrap(),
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

/// One block of straight-line code: `(bytes, flow)` from `entry` on, the
/// last instruction a return.
fn graph(format: &str, architecture: &str, entry: u64, code: &[(&str, &str)]) -> FunctionGraph {
    let mut graph = crate::decompile::macho_cleanup::tests::fixture();
    graph.format = format.to_owned();
    graph.architecture = architecture.to_owned();
    graph.entry = entry;
    graph.status = AnalysisStatus::Complete;
    graph.exception_cleanup = None;
    graph.warnings = Vec::new();
    let mut address = entry;
    let mut instructions = Vec::new();
    let mut targets = Vec::new();
    for (index, &(bytes, flow)) in code.iter().enumerate() {
        let next = address + (bytes.len() / 2) as u64;
        let successors: Vec<u64> = if index + 1 < code.len() {
            vec![next]
        } else {
            Vec::new()
        };
        if flow == "call" {
            targets.push(call_target(architecture, address, bytes));
        }
        instructions.push(record(address, bytes, flow, &successors));
        address = next;
    }
    graph.instruction_count = instructions.len();
    graph.limits.max_instructions = 64;
    graph.call_targets = targets;
    graph.blocks = vec![Block {
        start: entry,
        instructions,
        successors: smallvec::SmallVec::new(),
    }];
    graph
}

/// The target of a direct call: `bl` or `call rel32`.
fn call_target(architecture: &str, address: u64, bytes: &str) -> u64 {
    let raw: Vec<u8> = (0..bytes.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&bytes[at..at + 2], 16).unwrap())
        .collect();
    if architecture == "aarch64" {
        let word = u32::from_le_bytes(raw[..4].try_into().unwrap());
        let offset = ((word & 0x03ff_ffff) << 6) as i32 >> 4;
        address.wrapping_add(offset as i64 as u64)
    } else {
        let rel = i32::from_le_bytes(raw[1..5].try_into().unwrap());
        (address + 5).wrapping_add(rel as i64 as u64)
    }
}

fn run(graph: &FunctionGraph, source: &dyn CalleeSource) -> pipeline::Output {
    pipeline::run_with(graph, &Context::for_profile(profile::current()), source)
}

fn text(output: &pipeline::Output) -> String {
    output.decompilation.text()
}

/// The token whose text is `wanted`.
fn token<'a>(output: &'a pipeline::Output, wanted: &str) -> &'a crate::decompile::tokens::Token {
    output
        .decompilation
        .lines
        .iter()
        .find_map(|line| {
            line.tokens.iter().find(|token| {
                line.text
                    .get(token.start as usize..token.start as usize + token.len as usize)
                    == Some(wanted)
            })
        })
        .unwrap_or_else(|| panic!("no token {wanted:?} in\n{}", text(output)))
}

/// Mach-O arm64: `__cstring` at 0x3000 and a 0x20-byte object `_gTable` at
/// 0x4000 (writable `__data`: its name prints, its bytes never would).
fn macho_image() -> Image {
    let mut cstring = b"unused\0".to_vec();
    cstring.resize(0x10, 0);
    cstring.extend_from_slice(b"Max depth exceeded\n\0");
    Image {
        sections: vec![Section {
            start: 0x3000,
            bytes: cstring,
            pure: true,
        }],
        wide: false,
        data: vec![(0x4000, 0x20, "_gTable")],
        functions: vec![(0x2000, "BIO_printf")],
    }
}

#[test]
fn macho_arm64_adrp_add_pairs_print_a_string_and_an_interior_name() {
    let graph = graph(
        "macho",
        "aarch64",
        0x1000,
        &[
            ("fd7bbfa9", "next"), // stp x29, x30, [sp, #-16]!
            ("000000d0", "next"), // adrp x0, 0x3000
            ("00400091", "next"), // add x0, x0, #0x10
            ("010000f0", "next"), // adrp x1, 0x4000
            ("21200091", "next"), // add x1, x1, #8
            ("fb030094", "call"), // bl 0x2000
            ("fd7bc1a8", "next"), // ldp x29, x30, [sp], #16
            ("c0035fd6", "return"),
        ],
    );
    let image = macho_image();
    let output = run(&graph, &image);
    let printed = text(&output);
    assert!(
        printed.contains("BIO_printf(\"Max depth exceeded\\n\" /* 0x3010 */, ((uint64_t)&_gTable + 0x8) /* 0x4008 */"),
        "{printed}"
    );
    // One token per constant: the string or name, naming the constant's
    // address, assumed (the pointer reading is inferred).
    let string = token(&output, "\"Max depth exceeded\\n\"");
    assert_eq!(string.kind, TokenKind::String);
    assert_eq!(string.basis, crate::decompile::origin::Basis::Assumed);
    assert_eq!(string.entity, Some(EntityRef::Address { address: 0x3010 }));
    let name = token(&output, "((uint64_t)&_gTable + 0x8)");
    assert_eq!(name.kind, TokenKind::Global);
    assert_eq!(name.entity, Some(EntityRef::Address { address: 0x4008 }));
    let constants = &output.emitted.as_ref().unwrap().calls.constants;
    assert_eq!((constants.stats.strings, constants.stats.names), (1, 1));

    // The profile before keeps the addresses, and the derived documents a
    // replay checks are the same with or without the strings and names.
    let before = pipeline::run_with(
        &graph,
        &Context::for_profile(profile::before_constant_literals()),
        &image,
    );
    let printed = text(&before);
    assert!(
        printed.contains("0x3010") && !printed.contains('"'),
        "{printed}"
    );
    let replayed = run(&graph, &Names(&image));
    assert!(!text(&replayed).contains('"'));
    assert_eq!(replayed.provenance, output.provenance);
    // Without a source of strings the profile prints addresses too.
    assert!(!text(&run(&graph, &NoCallees)).contains('"'));
}

#[test]
fn distinct_code_addresses_do_not_depend_on_unique_or_declared_symbol_names() {
    let image = literal_fixture(
        &[
            (0x2000, "consume_pair"),
            (0x5000, "callback"),
            (0x6000, "callback"),
        ],
        &[],
    );
    let graph = graph(
        "elf",
        "x86_64",
        0x1000,
        &[
            ("488d3df93f0000", "next"), // lea rdi, [rip + 0x3ff9] -> 0x5000
            ("488d35f24f0000", "next"), // lea rsi, [rip + 0x4ff2] -> 0x6000
            ("e8ed0f0000", "call"),
            ("488d05e63f0000", "next"), // lea rax, [rip + 0x3fe6] -> 0x5000
            ("c3", "return"),
        ],
    );
    let old = pipeline::run_with(
        &graph,
        &Context::for_profile(profile::before_code_addresses()),
        &image,
    );
    let before = text(&old);
    assert!(
        before.contains("callback /* 0x5000 */, callback /* 0x6000 */"),
        "{before}"
    );
    let new = run(&graph, &image);
    let after = text(&new);
    assert!(
        after.contains(
            "consume_pair((uint64_t)0x5000 /* callback */, (uint64_t)0x6000 /* callback */"
        ),
        "{after}"
    );
    assert!(
        after.contains("return (uint64_t)0x5000 /* callback */;"),
        "{after}"
    );
    assert_eq!(
        token(&new, "(uint64_t)0x6000").entity,
        Some(EntityRef::Address { address: 0x6000 })
    );
}

#[test]
fn exact_unique_code_names_remain_designators_in_arguments_and_values() {
    let image = literal_fixture(&[(0x2000, "consume"), (0x5000, "compare")], &[]);
    let graph = graph(
        "elf",
        "x86_64",
        0x1000,
        &[
            ("488d3df93f0000", "next"), // lea rdi, [rip + 0x3ff9] -> 0x5000
            ("e8f40f0000", "call"),     // call 0x2000
            ("488d05ed3f0000", "next"), // lea rax, [rip + 0x3fed] -> 0x5000
            ("c3", "return"),
        ],
    );
    let old = pipeline::run_with(
        &graph,
        &Context::for_profile(profile::before_code_addresses()),
        &image,
    );
    let shown = text(&run(&graph, &image));
    assert_eq!(shown, text(&old));
    assert!(shown.contains("consume(compare /* 0x5000 */"), "{shown}");
    assert!(
        shown.contains("return (uint64_t)compare /* 0x5000 */;"),
        "{shown}"
    );
}

#[test]
fn a_named_code_address_keeps_the_inferred_code_pointer_type() {
    let image = literal_fixture(&[(0x5000, "on.ready")], &[]);
    let graph = graph(
        "elf",
        "x86_64",
        0x1000,
        &[
            ("488d05f93f0000", "next"), // lea rax, [rip + 0x3ff9] -> 0x5000
            ("488905f25f0000", "next"), // mov [rip + 0x5ff2], rax -> 0x7000
            ("31c0", "next"),
            ("c3", "return"),
        ],
    );
    let output = run(&graph, &image);
    let shown = text(&output);
    assert!(shown.contains("extern code_ptr_t g_7000;"), "{shown}");
    assert!(
        shown.contains("g_7000 = (code_ptr_t)0x5000 /* on_ready */;"),
        "{shown}"
    );
    assert_eq!(
        token(&output, "(code_ptr_t)0x5000").entity,
        Some(EntityRef::Address { address: 0x5000 })
    );

    // A section symbol is not proof of a code pointer if the bytes are
    // in data, even in an executable segment.
    let data = literal_fixture(&[(0x5000, "table")], &[(0x5000, 0x5100)]);
    let shown = text(&run(&graph, &data));
    assert!(
        shown.contains("g_7000 = (uint64_t)0x5000 /* table */;"),
        "{shown}"
    );
    assert!(!shown.contains("code_ptr_t"), "{shown}");

    let exact = literal_fixture(&[(0x5000, "on_ready")], &[]);
    let shown = text(&run(&graph, &exact));
    assert!(shown.contains("extern code_ptr_t g_7000;"), "{shown}");
    assert!(shown.contains("g_7000 = on_ready /* 0x5000 */;"), "{shown}");
}

#[test]
fn elf_x86_64_lea_prints_a_string_a_name_and_keeps_other_data() {
    // .rodata at 0x3000 (mixed): "\0Refusing to read %s\n\0"; `stdout` at
    // 0x5000 (size 8); 0x6000 is writable data no symbol names.
    let image = Image {
        sections: vec![Section {
            start: 0x3000,
            bytes: b"\0Refusing to read %s\n\0".to_vec(),
            pure: false,
        }],
        wide: false,
        data: vec![(0x5000, 8, "stdout"), (0x7000, 0x40, "_Py_NoneStruct")],
        functions: vec![(0x2000, "fprintf")],
    };
    let graph = graph(
        "elf",
        "x86_64",
        0x1000,
        &[
            ("4883ec08", "next"),       // sub rsp, 8
            ("488d3df53f0000", "next"), // lea rdi, [rip+0x3ff5] -> 0x5000
            ("488d35ef1f0000", "next"), // lea rsi, [rip+0x1fef] -> 0x3001
            ("488d15e74f0000", "next"), // lea rdx, [rip+0x4fe7] -> 0x6000
            ("e8e20f0000", "call"),     // call 0x2000
            ("488d05db5f0000", "next"), // lea rax, [rip+0x5fdb] -> 0x7000
            ("4883c408", "next"),       // add rsp, 8
            ("c3", "return"),
        ],
    );
    let output = run(&graph, &image);
    let printed = text(&output);
    assert!(
        printed.contains(
            "fprintf(&stdout /* 0x5000 */, \"Refusing to read %s\\n\" /* 0x3001 */, 0x6000"
        ),
        "{printed}"
    );
    assert!(
        printed.contains("return (uint64_t)&_Py_NoneStruct /* 0x7000 */;"),
        "{printed}"
    );
}

#[test]
fn pe_x86_64_lea_prints_utf16_and_byte_strings() {
    // .rdata at 0x140003000: L"Notepad" then, at 0x140003020, "%s\n".
    let mut rdata = Vec::new();
    for unit in "Notepad".encode_utf16() {
        rdata.extend_from_slice(&unit.to_le_bytes());
    }
    rdata.resize(0x20, 0);
    rdata.extend_from_slice(b"%s\n\0");
    let image = Image {
        sections: vec![Section {
            start: 0x1_4000_3000,
            bytes: rdata,
            pure: false,
        }],
        wide: true,
        data: Vec::new(),
        functions: vec![(0x1_4000_2000, "wprintf_s")],
    };
    let graph = graph(
        "pe",
        "x86_64",
        0x1_4000_1000,
        &[
            ("4883ec28", "next"),       // sub rsp, 0x28
            ("488d0df51f0000", "next"), // lea rcx, [rip+0x1ff5] -> 0x140003000
            ("488d150e200000", "next"), // lea rdx, [rip+0x200e] -> 0x140003020
            ("e8e90f0000", "call"),     // call 0x140002000
            ("4883c428", "next"),       // add rsp, 0x28
            ("c3", "return"),
        ],
    );
    let output = run(&graph, &image);
    let printed = text(&output);
    assert!(
        printed.contains("wprintf_s(L\"Notepad\" /* 0x140003000 */, \"%s\\n\" /* 0x140003020 */"),
        "{printed}"
    );
}

fn window(bytes: &[u8], previous: Option<u8>, pure: bool) -> StringWindow {
    StringWindow {
        bytes: bytes.to_vec(),
        previous,
        pure,
        wide: false,
    }
}

fn literal(bytes: &[u8]) -> Option<String> {
    string_literal(&window(bytes, None, true), 0x1000).map(|literal| literal.text)
}

#[test]
fn hostile_strings_print_as_plain_ascii_literals() {
    // Quotes, backslashes, trigraph marks and control characters.
    assert_eq!(
        literal(b"say \"hi\"\\ ??=\n\t\r\x07\x1b\0").as_deref(),
        Some(r#""say \"hi\"\\ \?\?=\n\t\r\a\x1b""#)
    );
    // Neither a comment opener nor a closer appears in the text.
    let comment = literal(b"a*/b/*c//d\0").unwrap();
    assert!(!comment.contains("*/") && !comment.contains("/*") && !comment.contains("//"));
    assert_eq!(comment, r#""a*\x2f""b\x2f*c\x2f\x2f""d""#);
    // A right-to-left override and other non-ASCII letters as \u; a C1
    // control (U+0085) as its UTF-8 bytes; bytes that are not UTF-8 as
    // \x, cut from a hexadecimal digit after them by "".
    assert_eq!(
        literal("\u{202e}evil \u{e9}\u{1f600}\u{85}\0".as_bytes()).as_deref(),
        Some(r#""\u202eevil \u00e9\U0001f600\xc2\x85""#)
    );
    assert_eq!(
        literal(b"\xffab\xfeg\0").as_deref(),
        Some(r#""\xff""ab\xfeg""#)
    );
    // Every character of the text is printable ASCII.
    for text in [&comment] {
        assert!(text.bytes().all(|byte| (0x20..0x7f).contains(&byte)));
    }
}

#[test]
fn a_long_string_is_cut_and_says_how_long_it_is() {
    let mut bytes = vec![b'x'; 5000];
    bytes[1000] = 0;
    let literal = string_literal(&window(&bytes, None, true), 0x1000).unwrap();
    assert_eq!(literal.truncated, Some(1000));
    assert_eq!(literal.text.len(), MAX_SHOWN_CHARS + 2);
    // Exactly the shown length is not cut.
    let exact = [vec![b'y'; MAX_SHOWN_CHARS], vec![0]].concat();
    assert_eq!(
        string_literal(&window(&exact, None, true), 0x1000)
            .unwrap()
            .truncated,
        None
    );
    // No terminator within the bytes read: no string.
    assert_eq!(
        string_literal(&window(&[b'z'; 64], None, true), 0x1000),
        None
    );
}

#[test]
fn mixed_sections_take_only_text_that_starts_after_a_terminator() {
    let mixed = |bytes: &[u8], previous| {
        string_literal(&window(bytes, previous, false), 0x1000).map(|literal| literal.text)
    };
    assert_eq!(mixed(b"ok\0", Some(0)).as_deref(), Some("\"ok\""));
    assert_eq!(mixed(b"ok\0", None).as_deref(), Some("\"ok\""));
    // Inside a string, one character, a control character, not UTF-8.
    assert_eq!(mixed(b"ok\0", Some(b'x')), None);
    assert_eq!(mixed(b"k\0", Some(0)), None);
    assert_eq!(mixed(b"o\x01k\0", Some(0)), None);
    assert_eq!(mixed(b"o\xffk\0", Some(0)), None);
    // A section of strings only takes all of them: a shared tail, one
    // character, the empty string.
    assert_eq!(
        string_literal(&window(b"k\0", Some(b'o'), true), 0x1000).map(|l| l.text),
        Some("\"k\"".to_owned())
    );
    assert_eq!(literal(b"\0").as_deref(), Some("\"\""));
}

#[test]
fn utf16_strings_are_read_where_the_section_says_so() {
    let mut bytes = Vec::new();
    for unit in "C:\\\u{e9}t\u{e9}".encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    bytes.extend_from_slice(&[0, 0]);
    let wide = StringWindow {
        bytes: bytes.clone(),
        previous: Some(0),
        pure: false,
        wide: true,
    };
    assert_eq!(
        string_literal(&wide, 0x1000).map(|literal| literal.text),
        Some(r#"L"C:\\\u00e9t\u00e9""#.to_owned())
    );
    // An odd address, or a section of byte strings, reads no wide string.
    assert_eq!(string_literal(&wide, 0x1001), None);
    let narrow = StringWindow {
        wide: false,
        ..wide
    };
    assert_eq!(string_literal(&narrow, 0x1000), None);
}

#[test]
fn names_must_be_plain_identifiers() {
    assert!(identifier("_Py_NoneStruct"));
    assert!(!identifier("?x@@3HA"));
    assert!(!identifier("go.string.*"));
    assert!(!identifier("1abc"));
    assert!(!identifier(""));
    assert!(!identifier(&"a".repeat(MAX_NAME_BYTES + 1)));
    for name in ["v12", "sub_401000", "stack_28", "L_10", "unknown_rax_10"] {
        assert!(generated_name(name), "{name}");
    }
    assert!(!generated_name("vtable") && !generated_name("subtotal"));
}

// The propagated-types layer (`PassSet::PROPAGATED_TYPES`): strings given
// to what is read only as a pointer print as the strings.

/// ELF x86-64 `.rodata` at 0x3000 holding "yes" at 0x3001 and "no" at
/// 0x3010, and `fprintf` at 0x2000.
fn yes_no_image() -> Image {
    let mut rodata = b"\0yes\0".to_vec();
    rodata.resize(0x10, 0);
    rodata.extend_from_slice(b"no\0");
    Image {
        sections: vec![Section {
            start: 0x3000,
            bytes: rodata,
            pure: true,
        }],
        wide: false,
        data: Vec::new(),
        functions: vec![(0x2000, "fprintf")],
    }
}

/// The text under the dispatcher before the layer and under `current()`.
fn propagated_texts(graph: &FunctionGraph, image: &Image) -> (String, String) {
    let before = pipeline::run_with(
        graph,
        &Context::for_profile(profile::before_propagated_types()),
        image,
    );
    let after = run(graph, image);
    assert!(after.profile.has_propagated_types());
    assert!(!before.profile.has_propagated_types());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    (text(&before), text(&after))
}

#[test]
fn a_choice_between_two_strings_is_passed_as_the_strings() {
    let graph = graph(
        "elf",
        "x86_64",
        0x1000,
        &[
            ("4883ec08", "next"),       // sub rsp, 8
            ("488d35f61f0000", "next"), // lea rsi, [rip+0x1ff6] -> 0x3001
            ("488d05fe1f0000", "next"), // lea rax, [rip+0x1ffe] -> 0x3010
            ("85ff", "next"),           // test edi, edi
            ("480f45f0", "next"),       // cmovne rsi, rax
            ("e8e30f0000", "call"),     // call 0x2000
            ("4883c408", "next"),       // add rsp, 8
            ("c3", "return"),
        ],
    );
    let (before, after) = propagated_texts(&graph, &yes_no_image());
    assert!(before.contains("(uint64_t)\"no\""), "{before}");
    assert!(
        after.contains("? \"no\" /* 0x3010 */ : \"yes\" /* 0x3001 */")
            || after.contains("? \"yes\" /* 0x3001 */ : \"no\" /* 0x3010 */"),
        "{after}"
    );
    assert!(!after.contains("(uint64_t)\""), "{after}");
}

#[test]
fn a_frame_slot_given_only_a_string_and_passed_on_is_a_string() {
    let graph = graph(
        "elf",
        "x86_64",
        0x1000,
        &[
            ("4883ec18", "next"),       // sub rsp, 0x18
            ("488d05f61f0000", "next"), // lea rax, [rip+0x1ff6] -> 0x3001
            ("4889442408", "next"),     // mov [rsp+8], rax
            ("488b742408", "next"),     // mov rsi, [rsp+8]
            ("e8e20f0000", "call"),     // call 0x1ffc, no prototype
            ("4883c418", "next"),       // add rsp, 0x18
            ("c3", "return"),
        ],
    );
    let (before, after) = propagated_texts(&graph, &yes_no_image());
    assert!(
        before.contains("local_10 = (uint64_t)\"yes\" /* 0x3001 */;"),
        "{before}"
    );
    assert!(after.contains("const char *local_10;"), "{after}");
    assert!(
        after.contains("local_10 = \"yes\" /* 0x3001 */;"),
        "{after}"
    );
    assert!(after.contains("sub_1ffc(rdi, local_10)"), "{after}");
}

/// Tokens a rendered constant printed: kind string or global, naming an
/// address.
fn rendered(output: &pipeline::Output) -> (u64, u64) {
    let mut counts = (0, 0);
    for token in output
        .decompilation
        .lines
        .iter()
        .flat_map(|line| &line.tokens)
    {
        if !matches!(token.entity, Some(EntityRef::Address { .. })) {
            continue;
        }
        match token.kind {
            TokenKind::String => counts.0 += 1,
            TokenKind::Global => counts.1 += 1,
            _ => {}
        }
    }
    counts
}

/// Every function of a stored sweep decompiled under the profile before
/// constant literals and under `current()`, on the stored graphs, with the
/// binary's callee answers: the constants printed as strings and names,
/// the status of each function under both, and the time of each run and
/// of the literal pass alone. `ZWORD_LITERALS_SHOW` lists function
/// addresses (hex, comma-separated) whose changed lines are printed.
#[test]
#[ignore = "measures a real stored sweep: set ZWORD_LITERALS_STORE, _BINARY and _SWEEP"]
fn literals_of_a_stored_sweep() {
    use std::collections::BTreeMap;
    use std::time::{Duration, Instant};
    let variable = |name: &str| {
        std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run this measurement"))
    };
    let store = variable("ZWORD_LITERALS_STORE");
    let binary = variable("ZWORD_LITERALS_BINARY");
    let sweep = variable("ZWORD_LITERALS_SWEEP");
    let show: Vec<u64> = std::env::var("ZWORD_LITERALS_SHOW")
        .unwrap_or_default()
        .split(',')
        .filter_map(|text| u64::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok())
        .collect();
    let compare_stored = std::env::var_os("ZWORD_LITERALS_COMPARE_STORED").is_some();
    let root = std::path::Path::new(&store);
    let callees = crate::decompile::callees::for_binary(root, &binary, None);
    let before = Context::for_profile(profile::before_constant_literals());
    let after = Context::current();
    let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
    let mut status: BTreeMap<String, u64> = BTreeMap::new();
    let (mut before_time, mut after_time, mut pass_time) =
        (Duration::ZERO, Duration::ZERO, Duration::ZERO);
    let mut offset = 0;
    loop {
        let page = crate::sweep::read_sweep_page(root, &binary, &sweep, offset, 128).unwrap();
        for entry in &page.entries {
            let Some(result) = &entry.result else {
                continue;
            };
            let Some(graph_id) = &result.graph_artifact_id else {
                continue;
            };
            let Ok((graph, _)) = crate::store::load_function_graph(
                root,
                &binary,
                result.address,
                Some(graph_id.as_str()),
                65_536,
                4_096,
            ) else {
                *counts.entry("graph_unreadable").or_default() += 1;
                continue;
            };
            // The callee answers a sweep worker sees.
            let recording = crate::decomp_store::Recording::new(callees.as_ref());
            let start = Instant::now();
            let old = pipeline::run_with(&graph, &before, &recording);
            before_time += start.elapsed();
            let start = Instant::now();
            let new = pipeline::run_with(&graph, &after, &recording);
            after_time += start.elapsed();
            // A row stored by an earlier build under the earlier key: its
            // text, byte for byte, is what the earlier profile prints now.
            if compare_stored && let Some(artifact) = &result.decompilation_artifact_id {
                let mut stored = Vec::new();
                let mut at = 0;
                loop {
                    let page = crate::decomp_store::read_decompilation_page(
                        root,
                        &binary,
                        result.address,
                        artifact,
                        at,
                        crate::decomp_store::MAX_DECOMPILATION_PAGE_LINES,
                    )
                    .unwrap();
                    stored.extend(page.lines.into_iter().map(|line| line.text));
                    match page.next_offset {
                        Some(next) => at = next,
                        None => break,
                    }
                }
                let id = crate::decomp_store::stored_semantic_profile(
                    root,
                    &binary,
                    result.address,
                    artifact,
                )
                .unwrap();
                let saved = profile::profile(id).expect("stored profile");
                let again = pipeline::run_with(&graph, &Context::for_profile(saved), &recording);
                assert_eq!(again.profile, saved, "{:#x}", result.address);
                let printed: Vec<&str> = again
                    .decompilation
                    .lines
                    .iter()
                    .map(|line| line.text.as_str())
                    .collect();
                *counts.entry("stored_compared").or_default() += 1;
                if stored != printed {
                    *counts.entry("stored_differs").or_default() += 1;
                    eprintln!("stored text differs at {:#x}", result.address);
                }
            }
            if let Some(function) = new.ssa.hir() {
                let start = Instant::now();
                let constants = resolve(function, callees.as_ref());
                pass_time += start.elapsed();
                *counts.entry("limited_functions").or_default() +=
                    u64::from(constants.stats.limited);
                *counts.entry("constants_examined").or_default() +=
                    u64::from(constants.stats.examined);
                *counts.entry("bytes_read").or_default() += u64::from(constants.stats.bytes_read);
            }
            *counts.entry("functions").or_default() += 1;
            *status
                .entry(format!(
                    "{:?} -> {:?}",
                    old.decompilation.status, new.decompilation.status
                ))
                .or_default() += 1;
            let (strings, names) = rendered(&new);
            *counts.entry("strings").or_default() += strings;
            *counts.entry("names").or_default() += names;
            let (old_text, new_text) = (old.decompilation.text(), new.decompilation.text());
            *counts.entry("functions_changed").or_default() += u64::from(old_text != new_text);
            if old.decompilation.lines.len() != new.decompilation.lines.len() {
                *counts.entry("line_count_changed").or_default() += 1;
            }
            if show.contains(&result.address) {
                eprintln!("==== {:#x}", result.address);
                for (old_line, new_line) in old_text.lines().zip(new_text.lines()) {
                    if old_line != new_line {
                        eprintln!("- {old_line}\n+ {new_line}");
                    }
                }
            }
        }
        match page.next_offset {
            Some(next) => offset = next,
            None => break,
        }
    }
    eprintln!("counts {counts:?}");
    eprintln!("status {status:?}");
    eprintln!(
        "time before {:.3} s, after {:.3} s, literal pass alone {:.3} s",
        before_time.as_secs_f64(),
        after_time.as_secs_f64(),
        pass_time.as_secs_f64()
    );
}

/// The text under the dispatcher before the use-types layer and with it.
fn use_types_texts(graph: &FunctionGraph, image: &Image) -> (String, String) {
    let before = pipeline::run_with(
        graph,
        &Context::for_profile(profile::before_use_types()),
        image,
    );
    let after = run(graph, image);
    assert!(after.profile.has_use_types());
    assert!(!before.profile.has_use_types());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    (text(&before), text(&after))
}

/// G3 (use-types layer): a data symbol read and written at one width is
/// the global its name declares, `extern uint32_t counter;`, with the
/// address kept in a comment: each access is the object, no cast.
#[test]
fn a_data_symbol_accessed_at_one_width_is_a_named_global() {
    let image = Image {
        sections: Vec::new(),
        wide: false,
        data: vec![(0x5000, 4, "counter")],
        functions: Vec::new(),
    };
    let graph = graph(
        "elf",
        "x86_64",
        0x1000,
        &[
            ("8b05fa3f0000", "next"), // mov eax, [rip+0x3ffa] -> 0x5000
            ("83c001", "next"),       // add eax, 1
            ("8905f13f0000", "next"), // mov [rip+0x3ff1], eax -> 0x5000
            ("c3", "return"),
        ],
    );
    let (before, after) = use_types_texts(&graph, &image);
    assert!(before.contains("*(uint32_t*)&counter"), "{before}");
    assert!(
        after.contains("extern uint32_t counter /* 0x5000 */;"),
        "{after}"
    );
    assert!(!after.contains("&counter"), "{after}");
    assert!(after.contains("counter = "), "{after}");
}

/// G3: a symbol accessed once keeps its literal form: a declaration would
/// cost a line for the one cast it saves.
#[test]
fn a_data_symbol_accessed_once_keeps_its_literal() {
    let image = Image {
        sections: Vec::new(),
        wide: false,
        data: vec![(0x5000, 4, "counter")],
        functions: Vec::new(),
    };
    let graph = graph(
        "elf",
        "x86_64",
        0x1000,
        &[
            ("8b05fa3f0000", "next"), // mov eax, [rip+0x3ffa] -> 0x5000
            ("c3", "return"),
        ],
    );
    let (_, after) = use_types_texts(&graph, &image);
    assert!(after.contains("*(uint32_t*)&counter"), "{after}");
    assert!(!after.contains("extern"), "{after}");
}

/// G4 (use-types layer): a byte table a data symbol names, indexed by a
/// scaled byte, is a byte array of that name: `table[i * 4]` is the byte at
/// `&table + i * 4`, as before.
#[test]
fn a_byte_table_a_symbol_names_is_indexed() {
    let image = Image {
        sections: Vec::new(),
        wide: false,
        data: vec![(0x6000, 0x400, "_Py_ctype_table")],
        functions: Vec::new(),
    };
    let graph = graph(
        "elf",
        "x86_64",
        0x1000,
        &[
            ("400fb6c7", "next"),       // movzx eax, dil
            ("488d15f54f0000", "next"), // lea rdx, [rip+0x4ff5] -> 0x6000
            ("0fb60482", "next"),       // movzx eax, byte [rdx+rax*4]
            ("83e008", "next"),         // and eax, 8
            ("c3", "return"),
        ],
    );
    let (before, after) = use_types_texts(&graph, &image);
    assert!(before.contains("(uint64_t)&_Py_ctype_table"), "{before}");
    assert!(
        after.contains("extern uint8_t _Py_ctype_table[] /* 0x6000 */;"),
        "{after}"
    );
    assert!(after.contains("_Py_ctype_table["), "{after}");
    assert!(!after.contains("&_Py_ctype_table"), "{after}");
}

#[test]
fn table_literals_resolves_over_200_distinct_cfstrs_and_keeps_archived_parity() {
    struct CfTableImage {
        cfstrs: Vec<(u64, Vec<u8>)>,
    }
    impl CalleeSource for CfTableImage {
        fn name(&self, address: u64) -> Option<String> {
            (address == 0x9000).then(|| "consume".to_owned())
        }
        fn constant_literals(&self) -> Option<&dyn LiteralSource> {
            Some(self)
        }
        fn address_name(&self, address: u64) -> Option<crate::decompile::names::AddressName> {
            self.cfstrs
                .iter()
                .find(|(at, _)| *at == address)
                .map(|(_, bytes)| crate::decompile::names::AddressName::CfString(bytes.clone()))
        }
    }
    impl LiteralSource for CfTableImage {
        fn string_window(&self, _address: u64, _max: usize) -> Option<StringWindow> {
            None
        }
        fn data_symbol(&self, _address: u64) -> Option<(u64, String)> {
            None
        }
    }

    let count = 210usize;
    let mut cfstrs = Vec::with_capacity(count);
    let mut code: Vec<(String, &'static str)> = Vec::with_capacity(count * 2 + 1);
    let mut pc = 0x1000u64;
    for i in 0..count {
        let target = 0x20000 + (i as u64) * 0x20;
        cfstrs.push((target, format!("key_{i}").into_bytes()));
        let disp = (target as i64 - (pc as i64 + 7)) as i32;
        let mut lea = String::from("488d3d");
        for b in disp.to_le_bytes() {
            lea.push_str(&format!("{b:02x}"));
        }
        code.push((lea, "next"));
        pc += 7;
        let rel = (0x9000i64 - (pc as i64 + 5)) as i32;
        let mut call = String::from("e8");
        for b in rel.to_le_bytes() {
            call.push_str(&format!("{b:02x}"));
        }
        code.push((call, "call"));
        pc += 5;
    }
    code.push(("c3".to_owned(), "return"));
    let refs: Vec<(&str, &str)> = code.iter().map(|(b, f)| (b.as_str(), *f)).collect();
    let mut g = graph("macho", "x86_64", 0x1000, &refs);
    g.limits.max_instructions = 1024;
    let image = CfTableImage { cfstrs };

    let before = pipeline::run_with(
        &g,
        &Context::for_profile(profile::before_table_literals()),
        &image,
    );
    let before_text = text(&before);
    assert!(before_text.contains("CFSTR(\"key_0\")"), "{before_text}");
    assert!(!before_text.contains("CFSTR(\"key_200\")"), "{before_text}");
    assert!(
        before
            .emitted
            .as_ref()
            .unwrap()
            .calls
            .constants
            .stats
            .limited
    );

    let after = run(&g, &image);
    let after_text = text(&after);
    for i in 0..count {
        assert!(
            after_text.contains(&format!("CFSTR(\"key_{i}\")")),
            "missing CFSTR(\"key_{i}\") in:\n{after_text}"
        );
    }
    assert!(
        !after
            .emitted
            .as_ref()
            .unwrap()
            .calls
            .constants
            .stats
            .limited
    );
}

#[test]
fn table_literals_caches_lookups_and_decouples_byte_scan_budget() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingImage {
        sections: Vec<Section>,
        cfstrs: Vec<(u64, Vec<u8>)>,
        data: Vec<(u64, u64, &'static str)>,
        string_calls: AtomicUsize,
        data_calls: AtomicUsize,
        func_calls: AtomicUsize,
        addr_name_calls: AtomicUsize,
    }
    impl CalleeSource for CountingImage {
        fn name(&self, address: u64) -> Option<String> {
            (address == 0x9000).then(|| "consume".to_owned())
        }
        fn function_start(&self, address: u64) -> Option<(String, bool)> {
            self.func_calls.fetch_add(1, Ordering::Relaxed);
            (address == 0x9500).then(|| ("helper_fn".to_owned(), false))
        }
        fn constant_literals(&self) -> Option<&dyn LiteralSource> {
            Some(self)
        }
        fn address_name(&self, address: u64) -> Option<crate::decompile::names::AddressName> {
            self.addr_name_calls.fetch_add(1, Ordering::Relaxed);
            self.cfstrs
                .iter()
                .find(|(at, _)| *at == address)
                .map(|(_, bytes)| crate::decompile::names::AddressName::CfString(bytes.clone()))
        }
    }
    impl LiteralSource for CountingImage {
        fn string_window(&self, address: u64, max: usize) -> Option<StringWindow> {
            self.string_calls.fetch_add(1, Ordering::Relaxed);
            let section = self.sections.iter().find(|section| {
                (section.start..section.start + section.bytes.len() as u64).contains(&address)
            })?;
            let at = (address - section.start) as usize;
            Some(StringWindow {
                bytes: section.bytes[at..section.bytes.len().min(at + max)].to_vec(),
                previous: at.checked_sub(1).map(|before| section.bytes[before]),
                pure: section.pure,
                wide: false,
            })
        }
        fn data_symbol(&self, address: u64) -> Option<(u64, String)> {
            self.data_calls.fetch_add(1, Ordering::Relaxed);
            self.data
                .iter()
                .find(|&&(start, size, _)| {
                    address == start || (start < address && address < start + size)
                })
                .map(|&(start, _, name)| (start, name.to_owned()))
        }
    }

    // 1) Duplicate addresses only look up each unique u64 once.
    let mut code: Vec<(String, &'static str)> = Vec::new();
    let mut pc = 0x1000u64;
    let push_lea_call = |code: &mut Vec<(String, &'static str)>, pc: &mut u64, target: u64| {
        let disp = (target as i64 - (*pc as i64 + 7)) as i32;
        let mut lea = String::from("488d3d");
        for b in disp.to_le_bytes() {
            lea.push_str(&format!("{b:02x}"));
        }
        code.push((lea, "next"));
        *pc += 7;
        let rel = (0x9000i64 - (*pc as i64 + 5)) as i32;
        let mut call = String::from("e8");
        for b in rel.to_le_bytes() {
            call.push_str(&format!("{b:02x}"));
        }
        code.push((call, "call"));
        *pc += 5;
    };
    for _ in 0..8 {
        push_lea_call(&mut code, &mut pc, 0x20000);
        push_lea_call(&mut code, &mut pc, 0x30000);
        push_lea_call(&mut code, &mut pc, 0x40000);
        push_lea_call(&mut code, &mut pc, 0x9500);
    }
    code.push(("c3".to_owned(), "return"));
    let refs: Vec<(&str, &str)> = code.iter().map(|(b, f)| (b.as_str(), *f)).collect();
    let mut g_dup = graph("macho", "x86_64", 0x1000, &refs);
    g_dup.limits.max_instructions = 512;
    let image_dup = CountingImage {
        sections: vec![Section {
            start: 0x20000,
            bytes: b"dup_cstr\0".to_vec(),
            pure: true,
        }],
        cfstrs: vec![(0x30000, b"dup_cfstr".to_vec())],
        data: vec![(0x40000, 8, "g_dup_sym")],
        string_calls: AtomicUsize::new(0),
        data_calls: AtomicUsize::new(0),
        func_calls: AtomicUsize::new(0),
        addr_name_calls: AtomicUsize::new(0),
    };
    let out_dup = run(&g_dup, &image_dup);
    assert_eq!(
        out_dup
            .emitted
            .as_ref()
            .unwrap()
            .calls
            .constants
            .stats
            .examined,
        4
    );
    assert_eq!(image_dup.string_calls.load(Ordering::Relaxed), 4);
    assert_eq!(image_dup.data_calls.load(Ordering::Relaxed), 3);
    assert_eq!(image_dup.func_calls.load(Ordering::Relaxed), 2);
    assert_eq!(image_dup.addr_name_calls.load(Ordering::Relaxed), 1);

    // 2) Exhausting MAX_BYTES stops new string_window scans, but CFSTR & data_symbol still resolve.
    let mut long_sections = Vec::new();
    let mut code2: Vec<(String, &'static str)> = Vec::new();
    let mut pc2 = 0x1000u64;
    for i in 0..40u64 {
        let addr = 0x50000 + i * 0x2000;
        let mut bytes = vec![b'a'; 4096];
        bytes.push(0);
        long_sections.push(Section {
            start: addr,
            bytes,
            pure: true,
        });
        push_lea_call(&mut code2, &mut pc2, addr);
    }
    push_lea_call(&mut code2, &mut pc2, 0x30000);
    push_lea_call(&mut code2, &mut pc2, 0x40000);
    code2.push(("c3".to_owned(), "return"));
    let refs2: Vec<(&str, &str)> = code2.iter().map(|(b, f)| (b.as_str(), *f)).collect();
    let mut g_bytes = graph("macho", "x86_64", 0x1000, &refs2);
    g_bytes.limits.max_instructions = 512;
    let image_bytes = CountingImage {
        sections: long_sections,
        cfstrs: vec![(0x30000, b"after_limit_cfstr".to_vec())],
        data: vec![(0x40000, 8, "after_limit_sym")],
        string_calls: AtomicUsize::new(0),
        data_calls: AtomicUsize::new(0),
        func_calls: AtomicUsize::new(0),
        addr_name_calls: AtomicUsize::new(0),
    };
    let before_bytes = pipeline::run_with(
        &g_bytes,
        &Context::for_profile(profile::before_table_literals()),
        &image_bytes,
    );
    let before_txt = text(&before_bytes);
    assert!(!before_txt.contains("after_limit_cfstr"), "{before_txt}");
    assert!(!before_txt.contains("after_limit_sym"), "{before_txt}");

    let after_bytes = run(&g_bytes, &image_bytes);
    let after_txt = text(&after_bytes);
    assert!(
        after_bytes
            .emitted
            .as_ref()
            .unwrap()
            .calls
            .constants
            .stats
            .limited
    );
    assert!(
        after_txt.contains("CFSTR(\"after_limit_cfstr\")"),
        "{after_txt}"
    );
    assert!(after_txt.contains("&after_limit_sym"), "{after_txt}");
}

#[test]
fn objc_data_names_print_only_under_native_cleanups_and_yield_to_data_symbol() {
    struct ObjcDataImage;
    impl CalleeSource for ObjcDataImage {
        fn name(&self, address: u64) -> Option<String> {
            (address == 0x9000).then(|| "use".to_owned())
        }
        fn constant_literals(&self) -> Option<&dyn LiteralSource> {
            Some(self)
        }
    }
    impl LiteralSource for ObjcDataImage {
        fn string_window(&self, _address: u64, _max: usize) -> Option<StringWindow> {
            None
        }
        fn data_symbol(&self, address: u64) -> Option<(u64, String)> {
            (address == 0x41000).then(|| (0x41000, "_explicit_sym".to_owned()))
        }
        fn objc_data_name(&self, address: u64) -> Option<String> {
            match address {
                0x41000 => Some("OBJC_CLASS___ShouldYield".to_owned()),
                0x42000 => Some("OBJC_IVAR___SGItem_flag".to_owned()),
                0x43000 => Some("OBJC_CLASS___NSSet".to_owned()),
                _ => None,
            }
        }
    }
    let mut code: Vec<(String, &'static str)> = Vec::new();
    let mut pc = 0x1000u64;
    for target in [0x41000u64, 0x42000, 0x43000] {
        let disp = (target as i64 - (pc as i64 + 7)) as i32;
        let mut lea = String::from("488d3d");
        for b in disp.to_le_bytes() {
            lea.push_str(&format!("{b:02x}"));
        }
        code.push((lea, "next"));
        pc += 7;
        let rel = (0x9000i64 - (pc as i64 + 5)) as i32;
        let mut call = String::from("e8");
        for b in rel.to_le_bytes() {
            call.push_str(&format!("{b:02x}"));
        }
        code.push((call, "call"));
        pc += 5;
    }
    code.push(("c3".to_owned(), "return"));
    let refs: Vec<(&str, &str)> = code.iter().map(|(b, f)| (b.as_str(), *f)).collect();
    let mut g = graph("macho", "x86_64", 0x1000, &refs);
    g.limits.max_instructions = 128;

    let before = pipeline::run_with(
        &g,
        &Context::for_profile(profile::before_native_cleanups()),
        &ObjcDataImage,
    );
    let before_txt = text(&before);
    assert!(!before_txt.contains("OBJC_IVAR___SGItem_flag"), "{before_txt}");
    assert!(!before_txt.contains("OBJC_CLASS___NSSet"), "{before_txt}");

    let after = pipeline::run_with(
        &g,
        &Context::for_profile(profile::with_native_cleanups(profile::current())),
        &ObjcDataImage,
    );
    let after_txt = text(&after);
    assert!(after_txt.contains("_explicit_sym"), "{after_txt}");
    assert!(!after_txt.contains("OBJC_CLASS___ShouldYield"), "{after_txt}");
    assert!(after_txt.contains("OBJC_IVAR___SGItem_flag"), "{after_txt}");
    assert!(after_txt.contains("OBJC_CLASS___NSSet"), "{after_txt}");
}
