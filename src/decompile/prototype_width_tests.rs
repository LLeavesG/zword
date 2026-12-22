//! Width evidence from direct System V x86-64 calls.

use super::calls::{Callee, CalleeSource, Prototype};
use super::pipeline::{self, Context, Output};
use super::{profile, protos};

const ENTRY: u64 = 0x1000;
const STUB: u64 = 0x2000;
const ALLOC: u64 = 0x2010;

struct Plt(&'static str);

impl CalleeSource for Plt {
    fn name(&self, address: u64) -> Option<String> {
        match address {
            STUB => Some(self.0.to_owned()),
            ALLOC => Some("malloc".to_owned()),
            _ => None,
        }
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        let Callee::Address(address) = *callee else {
            return None;
        };
        let family = protos::Family::for_format("elf")?;
        let found = protos::lookup(family, None, &self.name(address)?)?;
        super::callees::convert(found.prototype, "elf", "x86_64")
    }
}

fn compare(bytes: &[u8], name: &'static str) -> (String, Output) {
    let graph = crate::analysis::test_x64_graph(bytes, ENTRY, ENTRY);
    let run = |dispatcher| {
        pipeline::run_owned_with(graph.clone(), &Context::for_profile(dispatcher), &Plt(name))
    };
    let old = run(profile::before_prototype_widths());
    let new = run(profile::before_frame_local_names());
    assert_eq!(old.profile.id ^ new.profile.id, 1 << 121);
    assert_eq!(old.decompilation.status, new.decompilation.status);
    assert!(old.fallback.is_none() && new.fallback.is_none());
    // The later type layers change no text here: these frames have no
    // locals, and no function of the image hands on a pointer.
    let current = run(profile::current());
    assert_eq!(
        current.profile.id ^ new.profile.id,
        (1 << 115)
            | (1 << 117)
            | (1 << 118)
            | profile::X64_LOCAL_TYPE_OFFSETS
            | profile::CALL_POINTERS_PROFILE_OFFSET
            | profile::NATIVE_CLEANUPS_PROFILE_OFFSET
    );
    assert_eq!(current.decompilation.text(), new.decompilation.text());
    (old.decompilation.text(), new)
}

fn call(prefix: &[u8], name: &'static str) -> (String, Output) {
    let mut bytes = prefix.to_vec();
    bytes.push(0xe8);
    let relative = STUB - (ENTRY + bytes.len() as u64 + 4);
    bytes.extend_from_slice(&(relative as i32).to_le_bytes());
    bytes.push(0xc3);
    compare(&bytes, name)
}

#[test]
fn fixed_integer_arguments_read_only_the_low_32_bits() {
    let (old, new) = call(&[], "dup2");
    let text = new.decompilation.text();
    assert!(old.contains("uint64_t rdi, uint64_t rsi"), "{old}");
    assert!(text.contains("uint32_t rdi, uint32_t rsi"), "{text}");
    assert!(text.contains("dup2(rdi, rsi)"), "{text}");
    let report = new.decompilation.library_types.as_ref().unwrap();
    for name in ["rdi", "rsi"] {
        let row = report.inferred.iter().find(|row| row.name == name).unwrap();
        assert_eq!(row.kind, "parameter");
        assert_eq!(row.ty, "uint32_t");
        assert_eq!(row.source, "inferred_from_use");
        assert!(row.role.contains("low bits"));
    }
}

#[test]
fn a_low_cut_agrees_but_a_stored_whole_value_blocks_narrowing() {
    // mov [rsi], edi; call isatty; ret
    let (old, new) = call(&[0x89, 0x3e], "isatty");
    let text = new.decompilation.text();
    assert!(old.contains("uint64_t rdi"), "{old}");
    assert!(text.contains("uint32_t rdi"), "{text}");
    // mov [rsi], rdi; call isatty; ret
    let (old, new) = call(&[0x48, 0x89, 0x3e], "isatty");
    assert!(old.contains("uint64_t rdi"), "{old}");
    assert_eq!(old, new.decompilation.text());
}

#[test]
fn repeated_unknown_variadic_and_word_sized_arguments_are_not_width_proofs() {
    // mov rsi, rdi; call dup2; ret
    let (old, new) = call(&[0x48, 0x89, 0xfe], "dup2");
    assert!(old.contains("dup2(rdi, rdi)"), "{old}");
    assert_eq!(old, new.decompilation.text());
    for name in ["fcntl", "malloc", "strlen", "external_unknown"] {
        let (old, new) = call(&[], name);
        assert_eq!(old, new.decompilation.text(), "{name}");
    }
}

#[test]
fn calls_on_different_paths_must_agree_on_the_argument_width() {
    // test esi, esi; je alloc; call isatty; ret; alloc: call malloc; ret
    let (old, new) = compare(
        &[
            0x85, 0xf6, 0x74, 6, 0xe8, 0xf7, 0x0f, 0, 0, 0xc3, 0xe8, 0x01, 0x10, 0, 0, 0xc3,
        ],
        "isatty",
    );
    assert!(
        old.contains("isatty(rdi)") && old.contains("malloc(rdi)"),
        "{old}"
    );
    // The full-width malloc prototype already types the input.
    assert!(old.contains("size_t rdi"), "{old}");
    assert_eq!(old, new.decompilation.text());
}

#[test]
fn a_jump_and_an_indirect_call_do_not_supply_a_fixed_argument() {
    // test esi, esi; je tail; call isatty; ret; tail: jmp isatty
    // Both calls use the same input. The ordinary call supplies a width
    // but the tail use must still prevent the change.
    let mut bytes = vec![
        0x85, 0xf6, 0x74, 6, 0xe8, 0xf7, 0x0f, 0, 0, 0xc3, 0xe9, 0xf1, 0x0f, 0, 0,
    ];
    bytes.resize((STUB - ENTRY) as usize, 0xcc);
    bytes.push(0xc3);
    let (old, new) = compare(&bytes, "isatty");
    assert!(
        old.contains("tail call") && old.contains("uint64_t rdi"),
        "{old}"
    );
    assert_eq!(old, new.decompilation.text());
    // mov rdi, rsi; call rax; ret
    let (old, new) = compare(&[0x48, 0x89, 0xf7, 0xff, 0xd0, 0xc3], "isatty");
    assert_eq!(old, new.decompilation.text());
}
