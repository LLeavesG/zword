//! Names for constant addresses (semantic profiles with `PassSet::NAMES`,
//! docs/pseudocode-semantics.md "Names for addresses").
//!
//! The constant-literal rules (`super::literals`) print a constant the code
//! reads as a pointer as the string, data symbol or function start the
//! image has there. This layer adds what the image says of an address none
//! of those name:
//!
//! - an import thunk (a stub whose one instruction jumps through a named
//!   import slot) prints as the import's name, with the thunk's address in
//!   a comment: `g_140035378 = (uint64_t)DebugBreak /* 0x140004ca0, import
//!   thunk */;`;
//! - code whose first instruction is an indirect-branch landing (x86
//!   `endbr64`/`endbr32`, AArch64 `bti c`/`bti jc`) prints as
//!   `sub_<address>`, commented as an inferred function start;
//! - a Mach-O constant `CFString` (`__cfstring`: a class reference bound to
//!   `___CFConstantStringClassReference`, the 8-bit flags `0x7c8`, a
//!   pointer to its characters and their count) prints as `CFSTR("...")`;
//! - a string a prototype's `char *` parameter takes (one character, or
//!   none), which the constant-literal rules leave as an address because so
//!   short a run of `.rodata` bytes may be anything, prints as its literal;
//! - any other address of a mapped section that is not executable prints as
//!   `&g_<address>`: the object there, whose type the text does not know;
//!   one the text only reads or writes through does so there,
//!   `*(uint128_t *)&g_<address>`, and stays a constant to the other rules.
//!
//! The layer names only a constant the instructions compute (a PC-relative
//! address, an `adrp`+`add` pair), never one an instruction holds as a 32-bit
//! immediate: in an image loaded at address zero (an ELF executable built as
//! position independent) sizes and flags look like addresses.
//!
//! What is observed and what is inferred: the thunk's decoded jump and the
//! import it names, the landing instruction's bytes, the `CFString`'s words
//! and characters, the prototype's parameter type and the section's flags
//! are read from the image; that the constant is used as a pointer to them
//! is inferred from its uses, as for every constant literal (basis
//! `assumed`). An inferred function start says so in its comment.

use std::cell::RefCell;
use std::collections::HashMap;

use super::by_value::ByValue;
use super::calls::{ArgPlace, CallTable, Callee, CalleeSource, Source};
use super::hir::{Function, ValueId};
use super::literals::{Reserved, Shape, Shown, StringWindow, Uses};
use super::protos;

/// Bytes of the code scanned for landing instructions per image.
const MAX_LANDING_SCAN_BYTES: u64 = 256 * 1024 * 1024;
/// Constant `CFString`s read per image.
const MAX_CF_STRINGS: usize = 1 << 18;
/// Characters of a `CFString` read.
const MAX_CF_CHARACTERS: u64 = 4096;
/// Bytes read for a short string a prototype takes.
const SHORT_STRING_BYTES: usize = 2;

/// What the image holds at an address (`CalleeSource::address_name`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AddressName {
    /// A stub that jumps through the slot of this import (observed decode).
    ImportThunk(String),
    /// Code whose first instruction is an indirect-branch landing.
    Landing,
    /// A constant `CFString` of these 8-bit characters.
    CfString(Vec<u8>),
    /// An address of a mapped section that is not executable.
    Data,
}

/// The image facts the layer reads, made once per image.
#[derive(Debug, Default)]
pub struct AddressBook {
    /// `[start, end)` of the mapped sections that are not executable,
    /// ascending.
    data: Vec<(u64, u64)>,
    /// Addresses of landing instructions in executable sections, ascending.
    landings: Vec<u64>,
    /// Constant `CFString`s by address.
    cf_strings: HashMap<u64, Vec<u8>>,
    /// Whether every executable byte was scanned for landings.
    pub landings_complete: bool,
}

impl AddressBook {
    /// The book of an image: its segments (or PE sections) as the loader
    /// maps them, its Mach-O `__cfstring` sections, and the Mach-O sections
    /// of no instructions in executable segments (`__TEXT,__const`),
    /// `[start, end)`.
    pub fn build(
        image: &crate::image::Image,
        cf_string_sections: &[(u64, u64)],
        data_sections: &[(u64, u64)],
    ) -> Self {
        let mut book = AddressBook::default();
        for segment in &image.info.segments {
            if segment.memory_size == 0 || segment.executable || !segment.readable {
                continue;
            }
            if let Some(end) = segment.address.checked_add(segment.memory_size) {
                book.data.push((segment.address, end));
            }
        }
        book.data
            .extend(data_sections.iter().filter(|(start, end)| start < end));
        book.data.sort_unstable();
        // One range for overlapping ones, so the search finds the last start.
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(book.data.len());
        for (start, end) in book.data.drain(..) {
            match merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        book.data = merged;
        book.landings_complete = book.scan_landings(image);
        if image.info.format == "macho" {
            book.read_cf_strings(image, cf_string_sections);
        }
        book
    }

    /// What the book says is at `address`: a constant `CFString`, a landing,
    /// or data.
    pub fn lookup(&self, address: u64) -> Option<AddressName> {
        if let Some(characters) = self.cf_strings.get(&address) {
            return Some(AddressName::CfString(characters.clone()));
        }
        if self.landings.binary_search(&address).is_ok() {
            return Some(AddressName::Landing);
        }
        self.is_data(address).then_some(AddressName::Data)
    }

    /// Check the section independently of any decoded landing bytes.
    pub(super) fn is_data(&self, address: u64) -> bool {
        self.data
            .partition_point(|&(start, _)| start <= address)
            .checked_sub(1)
            .is_some_and(|index| address < self.data[index].1)
    }

    /// Bytes of a verified `__cfstring` constant at `address`, if known.
    pub(super) fn cf_string(&self, address: u64) -> Option<&[u8]> {
        self.cf_strings.get(&address).map(Vec::as_slice)
    }

    fn scan_landings(&mut self, image: &crate::image::Image) -> bool {
        let architecture = image.info.architecture.as_str();
        let x86 = matches!(architecture, "x86_64" | "x86");
        if !x86 && architecture != "aarch64" {
            return true;
        }
        // The most `read_code` reads at once.
        const WINDOW: usize = 1 << 16;
        let mut scanned = 0_u64;
        let mut complete = true;
        'segments: for section in image
            .info
            .segments
            .iter()
            .filter(|segment| segment.executable)
        {
            let size = section.file_size.min(section.memory_size);
            let mut offset = 0_u64;
            while offset < size {
                if scanned >= MAX_LANDING_SCAN_BYTES {
                    complete = false;
                    break 'segments;
                }
                let want = (size - offset).min(WINDOW as u64) as usize;
                let start = section.address + offset;
                // A window the image does not read as code is skipped, and
                // the scan is then incomplete.
                let bytes = match image.read_code(start, want) {
                    Ok(bytes) if !bytes.is_empty() => bytes,
                    _ => {
                        complete = false;
                        offset += want as u64;
                        continue;
                    }
                };
                scanned += bytes.len() as u64;
                if x86 {
                    // `endbr64` (F3 0F 1E FA) and `endbr32` (F3 0F 1E FB).
                    for (at, window) in bytes.windows(4).enumerate() {
                        if window[..3] == [0xf3, 0x0f, 0x1e] && matches!(window[3], 0xfa | 0xfb) {
                            self.landings.push(start + at as u64);
                        }
                    }
                    // A landing across two windows is read again at the next.
                    offset += bytes.len().saturating_sub(3).max(1) as u64;
                } else {
                    // `bti c` (D503245F) and `bti jc` (D50324DF), aligned.
                    let skip = (4 - (start % 4) as usize) % 4;
                    for (at, word) in bytes
                        .get(skip..)
                        .unwrap_or_default()
                        .chunks_exact(4)
                        .enumerate()
                    {
                        let word = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                        if matches!(word, 0xd503_245f | 0xd503_24df) {
                            self.landings.push(start + (skip + at * 4) as u64);
                        }
                    }
                    offset += bytes.len() as u64;
                }
            }
        }
        self.landings.sort_unstable();
        self.landings.dedup();
        complete
    }

    /// Every row of the image's `__cfstring` sections that is an 8-bit
    /// constant string: `{isa, flags, characters, length}`, the class
    /// reference bound to `___CFConstantStringClassReference`, the flags
    /// `0x7c8`, and `length` bytes of text then a NUL at `characters`.
    fn read_cf_strings(&mut self, image: &crate::image::Image, sections: &[(u64, u64)]) {
        for &(start, end) in sections {
            let mut row = start;
            while row.saturating_add(32) <= end && self.cf_strings.len() < MAX_CF_STRINGS {
                if let Some(text) = cf_string_at(image, row) {
                    self.cf_strings.insert(row, text);
                }
                row += 32;
            }
        }
    }
}

fn cf_string_at(image: &crate::image::Image, row: u64) -> Option<Vec<u8>> {
    let words = image.read_mapped_bytes(row, 32).ok()?.bytes;
    let word = |at: usize| -> Option<u64> {
        Some(u64::from_le_bytes(words.get(at..at + 8)?.try_into().ok()?))
    };
    if word(8)? & 0xffff_ffff != 0x7c8 {
        return None;
    }
    let length = word(24)?;
    if length > MAX_CF_CHARACTERS {
        return None;
    }
    let isa = crate::macho_fixups::fixed_pointer(image, row).ok()??;
    let class = isa.import.as_ref()?.name.as_deref()?;
    if class != "___CFConstantStringClassReference" {
        return None;
    }
    let characters = crate::macho_fixups::fixed_pointer(image, row + 16).ok()??;
    let target = characters.value? & 0x00ff_ffff_ffff_ffff;
    let read = image
        .read_mapped_bytes(target, usize::try_from(length).ok()? + 1)
        .ok()?
        .bytes;
    let (text, nul) = read.split_at(usize::try_from(length).ok()?);
    (nul == [0] && text.iter().all(|&byte| byte != 0)).then(|| text.to_vec())
}

/// The constants of `function` printed under the names layer: those of the
/// constant-literal rules, and for the others the rules of this module.
pub(crate) fn resolve(
    function: &Function,
    callees: &dyn CalleeSource,
    ir: &crate::ir::FunctionIr,
    table: &CallTable,
    profile: &'static super::profile::SemanticProfile,
    function_starts: bool,
) -> super::literals::Constants {
    let callee_types = profile
        .has_callee_types()
        .then(|| super::profile::without_callee_types(profile));
    let table_literals = profile.has_table_literals();
    // Pre-index call arguments by ValueId so short_string stays O(1) per
    // candidate even when functions have thousands of constants and calls.
    let mut call_args: ByValue<(u32, u32)> = ByValue::default();
    for (call_index, call) in table.calls.iter().enumerate() {
        for (arg_index, arg) in call.args.iter().enumerate() {
            call_args.push(arg.value, (call_index as u32, arg_index as u32));
        }
    }
    call_args.settle();
    let address_name_cache: RefCell<HashMap<u64, Option<AddressName>>> =
        RefCell::new(HashMap::new());
    let short_string_cache: RefCell<HashMap<u64, Option<String>>> = RefCell::new(HashMap::new());
    let lookup_address_name = |address: u64| -> Option<AddressName> {
        if !table_literals {
            return callees.address_name(address);
        }
        if let Some(cached) = address_name_cache.borrow().get(&address) {
            return cached.clone();
        }
        let found = callees.address_name(address);
        address_name_cache
            .borrow_mut()
            .insert(address, found.clone());
        found
    };
    // Data the text only reads or writes through: named where it does so
    // (`Constants::place`), and left a constant for every other rule.
    let places = RefCell::new(super::id_hash::IdMap::default());
    let hook = |id: ValueId, address: u64, bits: u16, uses: Uses, reserved: &Reserved<'_>| {
        if uses.other || uses.offset || !computed(function, ir, id, address) {
            return None;
        }
        if uses.address {
            if !uses.argument
                && !uses.value
                && !uses.compare
                && lookup_address_name(address) == Some(AddressName::Data)
            {
                places.borrow_mut().insert(
                    id,
                    Shown {
                        text: format!("&g_{address:x}"),
                        shape: Shape::Name,
                        address,
                        comment: String::new(),
                    },
                );
            }
            return None;
        }
        shown(
            function,
            callees,
            table,
            &call_args,
            callee_types,
            id,
            address,
            bits,
            uses,
            reserved,
            &lookup_address_name,
            table_literals.then_some(&short_string_cache),
        )
    };
    // The use-types layer: loads of pointer slots the loader binds to an
    // import are the import's address.
    let mut constants = super::literals::resolve_layered(
        function,
        callees,
        function_starts,
        Some(&hook),
        profile.has_use_types(),
        profile.has_code_addresses(),
        profile.has_objc_stub_arguments(),
        table_literals,
        profile.has_native_cleanups(),
    );
    constants.set_places(places.take());
    constants
}

/// Whether the instructions compute the constant rather than hold it: no
/// instruction it comes from encodes it as a 32-bit immediate or
/// displacement (a 64-bit immediate of a relocated image is an address).
pub(crate) fn computed(
    function: &Function,
    ir: &crate::ir::FunctionIr,
    id: ValueId,
    address: u64,
) -> bool {
    let origin = function.value(id).origin;
    if function.origins.truncated(origin) {
        return false;
    }
    let members = function.origins.members(origin);
    if members.is_empty() {
        return false;
    }
    let Ok(narrow) = u32::try_from(address) else {
        // No 32-bit field holds it (a sign-extended one reaches only the
        // top and bottom 2 GiB, which no image here maps).
        return true;
    };
    let needle = narrow.to_le_bytes();
    members.iter().all(|&index| {
        let Some(insn) = function.insns.get(index as usize) else {
            return false;
        };
        let Some(instruction) = ir
            .blocks
            .get(insn.ir_block as usize)
            .and_then(|block| block.instructions.get(insn.ir_index as usize))
        else {
            return false;
        };
        let Some(bytes) = decode_hex(instruction.bytes.as_str()) else {
            return false;
        };
        !bytes.windows(4).any(|window| window == needle)
    })
}

fn decode_hex(text: &str) -> Option<Vec<u8>> {
    let text = text.as_bytes();
    if !text.len().is_multiple_of(2) {
        return None;
    }
    text.chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok())
        .collect()
}

/// The rendering of one constant no constant-literal rule printed.
#[allow(clippy::too_many_arguments)]
fn shown(
    function: &Function,
    callees: &dyn CalleeSource,
    table: &CallTable,
    call_args: &ByValue<(u32, u32)>,
    callee_types: Option<&'static super::profile::SemanticProfile>,
    id: ValueId,
    address: u64,
    bits: u16,
    uses: Uses,
    reserved: &Reserved<'_>,
    lookup_address_name: &dyn Fn(u64) -> Option<AddressName>,
    short_string_cache: Option<&RefCell<HashMap<u64, Option<String>>>>,
) -> Option<Shown> {
    let as_value = uses.value || uses.compare;
    let cast = |text: String| {
        if as_value {
            format!("(uint{bits}_t){text}")
        } else {
            text
        }
    };
    if uses.argument
        && !as_value
        && let Some(text) = short_string(
            function,
            callees,
            table,
            call_args,
            callee_types,
            id,
            address,
            short_string_cache,
        )
    {
        return Some(Shown {
            text,
            shape: Shape::String,
            address,
            comment: format!(" /* {address:#x} */"),
        });
    }
    match lookup_address_name(address)? {
        AddressName::ImportThunk(name) => {
            if !super::literals::identifier(&name)
                || super::literals::generated_name(&name)
                || reserved.contains(&name)
            {
                return None;
            }
            Some(Shown {
                text: cast(name),
                shape: Shape::Name,
                address,
                comment: format!(" /* {address:#x}, import thunk */"),
            })
        }
        AddressName::Landing => Some(Shown {
            text: cast(format!("sub_{address:x}")),
            shape: Shape::Name,
            address,
            comment: " /* inferred function start */".to_owned(),
        }),
        AddressName::CfString(characters) => {
            let mut bytes = characters;
            bytes.push(0);
            let literal = super::literals::string_literal(
                &StringWindow {
                    bytes,
                    previous: Some(0),
                    pure: true,
                    wide: false,
                },
                address,
            )?;
            if literal.truncated.is_some() {
                return None;
            }
            Some(Shown {
                text: cast(format!("CFSTR({})", literal.text)),
                shape: Shape::String,
                address,
                comment: format!(" /* {address:#x} */"),
            })
        }
        AddressName::Data => Some(Shown {
            text: cast(format!("&g_{address:x}")),
            shape: Shape::Name,
            address,
            comment: String::new(),
        }),
    }
}

/// The literal of a string of fewer than two characters at `address` that
/// every call the constant is passed to takes as a `char *` its prototype
/// (or its own text, the callee-types layer) declares.
#[allow(clippy::too_many_arguments)]
fn short_string(
    function: &Function,
    callees: &dyn CalleeSource,
    table: &CallTable,
    call_args: &ByValue<(u32, u32)>,
    callee_types: Option<&'static super::profile::SemanticProfile>,
    id: ValueId,
    address: u64,
    short_string_cache: Option<&RefCell<HashMap<u64, Option<String>>>>,
) -> Option<String> {
    let args = call_args.of(id);
    if args.is_empty() {
        return None;
    }
    for &(call_index, arg_index) in args {
        let call = &table.calls[call_index as usize];
        let arg = &call.args[arg_index as usize];
        if !char_pointer_parameter(
            function,
            callees,
            call,
            callee_types,
            arg_index as usize,
            arg.place,
        ) {
            return None;
        }
    }
    if let Some(cache) = short_string_cache
        && let Some(cached) = cache.borrow().get(&address)
    {
        return cached.clone();
    }
    let found = (|| {
        let source = callees.constant_literals()?;
        let window = source.string_window(address, SHORT_STRING_BYTES)?;
        if window.pure || window.wide || !window.previous.is_none_or(text_byte) {
            // A string section of strings only, and UTF-16, are the
            // constant-literal rules' own. After a NUL or text (the tail a
            // linker shares of a longer string, `"..."` then `"."`), the
            // bytes are a string's.
            return None;
        }
        let text = match window.bytes.as_slice() {
            [0, ..] => Vec::new(),
            [c, 0] if (0x20..0x7f).contains(c) => vec![*c],
            _ => return None,
        };
        let mut bytes = text;
        bytes.push(0);
        super::literals::string_literal(
            &StringWindow {
                bytes,
                previous: Some(0),
                pure: true,
                wide: false,
            },
            address,
        )
        .map(|literal| literal.text)
    })();
    if let Some(cache) = short_string_cache {
        cache.borrow_mut().insert(address, found.clone());
    }
    found
}

/// A NUL, or a byte of text: printable ASCII, tab, line feed or return.
fn text_byte(byte: u8) -> bool {
    byte == 0 || (0x20..0x7f).contains(&byte) || matches!(byte, 9 | 10 | 13)
}

fn char_pointer_parameter(
    function: &Function,
    callees: &dyn CalleeSource,
    call: &super::calls::RecoveredCall,
    callee_types: Option<&'static super::profile::SemanticProfile>,
    index: usize,
    place: ArgPlace,
) -> bool {
    if call.arity == Source::Prototype {
        let callee = if let Some(import) = call.import {
            let Some(transfer) = function.imports.get(import as usize) else {
                return false;
            };
            Callee::Import {
                library: &transfer.target.library.text,
                name: transfer.target.name.as_ref().map(|name| name.text.as_str()),
                ordinal: transfer.target.ordinal,
            }
        } else if let Some(slot) = call.slot {
            Callee::Slot(slot)
        } else if let Some(target) = call.target {
            Callee::Address(target)
        } else {
            return false;
        };
        let Some(prototype) = callees.prototype(&callee) else {
            return false;
        };
        let Some(row) = protos::by_row_id(protos::RowId(prototype.row)) else {
            return false;
        };
        return row
            .params()
            .nth(index)
            .is_some_and(|param| char_pointer(param.ty));
    }
    // A direct call no prototype types: the type its own text gives the
    // parameter in this argument's register.
    let (Some(profile), Some(target), ArgPlace::Register(var)) = (callee_types, call.target, place)
    else {
        return false;
    };
    if call.kind != super::calls::CalleeKind::Address
        && call.kind != super::calls::CalleeKind::Symbol
    {
        return false;
    }
    let Some(convention) = call.convention else {
        return false;
    };
    let name = function.var_name(var);
    let Some(position) = super::calls::argument_registers(convention)
        .iter()
        .position(|register| *register == name)
    else {
        return false;
    };
    callees
        .body_signature(target, profile)
        .and_then(|signature| signature.params.get(position).cloned().flatten())
        .is_some_and(|ty| matches!(ty.spelling(), "char *" | "const char *"))
}

/// A pointer to plain `char`, `const` or not.
fn char_pointer(ty: protos::TypeRef) -> bool {
    match ty.resolved().kind() {
        protos::TypeKind::Pointer { pointee, .. } => matches!(
            pointee.resolved().kind(),
            protos::TypeKind::Int(protos::IntKind::Char)
        ),
        _ => false,
    }
}

#[cfg(test)]
#[path = "names_tests.rs"]
mod tests;
