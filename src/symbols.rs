//! Paged symbol, import, and export tables for ELF and Mach-O images.
//!
//! Every row is an observed table entry with the file offset it was read
//! from. Demangled names are a derived presentation of the observed name.
//! Nothing here claims that a symbol's address starts a function.

use std::{collections::HashMap, path::Path};

use anyhow::{Result, ensure};
use serde::Serialize;

use crate::{
    nav_format::{self, Details, Elf, ElfSection, Layout, Mach, Opened, Source, ViewOrigin},
    store::{open_snapshot, validate_binary_id},
};

mod macho_linkage;

pub const MAX_SYMBOL_PAGE: usize = 256;
const MAX_NAME_QUERY_BYTES: usize = 512;
const MAX_NAME_CHARS: usize = 1024;
const MAX_SLOTS_PER_SYMBOL: usize = 4;
const MAX_TABLE_BYTES: u64 = 64 * 1024 * 1024;
/// Bytes of symbol, string, and relocation tables one call may read in all.
/// Section headers can name the same file range many times, so a per-table
/// bound alone does not bound the work.
const MAX_CALL_TABLE_BYTES: u64 = 256 * 1024 * 1024;
/// Tables of one kind that are read. The gABI allows one of each today.
const MAX_TABLES_PER_KIND: usize = 4;
/// Relocation sections searched for the import slots of one page.
const MAX_RELOCATION_SECTIONS: usize = 16;

const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_REL: u32 = 9;
const SHT_DYNSYM: u32 = 11;
const MH_TWOLEVEL: u32 = 0x80;

/// Which entries a page lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolView {
    /// Every entry of every symbol table.
    #[default]
    All,
    /// ELF `.symtab`, or the whole Mach-O symbol table.
    Static,
    /// ELF `.dynsym`, or the Mach-O entries LC_DYSYMTAB marks as external.
    Dynamic,
    /// Undefined names another image must supply.
    Imports,
    /// Defined names visible to other images.
    Exports,
}

impl std::str::FromStr for SymbolView {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "all" => Ok(Self::All),
            "static" => Ok(Self::Static),
            "dynamic" => Ok(Self::Dynamic),
            "imports" => Ok(Self::Imports),
            "exports" => Ok(Self::Exports),
            _ => Err("expected all, static, dynamic, imports, or exports".to_owned()),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SymbolQuery {
    pub view: SymbolView,
    /// Substring of the raw or demangled name.
    pub name_contains: Option<String>,
    pub ignore_case: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolRole {
    Import,
    Export,
    /// Defined with global or weak binding in a table that is not the
    /// dynamic export table.
    Defined,
    Local,
    /// Mach-O symbolic debugging (stab) entry.
    Debug,
}

/// A relocated slot that the dynamic loader fills for an imported name.
#[derive(Debug, Clone, Serialize)]
pub struct ImportSlot {
    /// `r_offset`: the slot's preferred virtual address in a linked image.
    pub address: u64,
    pub relocation_file_offset: u64,
    pub relocation_type: u32,
    pub relocation_section: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SymbolRow {
    /// `symtab` or `dynsym`.
    pub table: &'static str,
    /// Index of the entry within its table.
    pub index: u32,
    pub entry_file_offset: u64,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name_file_offset: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub demangled: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub demangle_scheme: Option<&'static str>,
    /// Symbol value for a defined entry, with the meaning the page gives in
    /// `address_kind`. Absent for an undefined entry, an ELF common symbol
    /// (whose value is an alignment), and a Mach-O indirect symbol (whose
    /// value is a string table index).
    pub address: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    pub kind: &'static str,
    pub binding: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub section: Option<String>,
    pub role: SymbolRole,
    /// Mach-O two-level namespace library for an import.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub library: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub library_ordinal: Option<u8>,
    /// ELF relocation slots that name this dynamic symbol.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub slots: Vec<ImportSlot>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub slots_truncated: bool,
    /// For the Mach-O imports and exports views: the dyld tables that
    /// name the entry, with what each recorded.
    #[serde(flatten)]
    pub linkage: Option<Box<macho_linkage::Linkage>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TableSummary {
    pub table: &'static str,
    /// `present`, `absent`, or `unreadable`.
    pub state: &'static str,
    pub entries: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_offset: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_size: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolStatus {
    /// Every table this tool reads for the format was located and read.
    Complete,
    /// A table was unreadable or exceeded a read bound, the header tables
    /// were damaged, or an ELF has no section headers to locate tables with.
    Partial,
}

#[derive(Debug, Serialize)]
pub struct SymbolPage {
    pub status: SymbolStatus,
    pub binary_id: String,
    pub format: &'static str,
    pub architecture: String,
    /// `binary`, or `universal_parent` for a selected Mach-O slice.
    pub file_offset_base: &'static str,
    pub view: SymbolView,
    /// What `address` holds in every row: `virtual_address` for a linked
    /// image, or `section_offset` for a relocatable ELF object, where it is
    /// an offset into the row's `section`.
    pub address_kind: &'static str,
    /// The tables read, at most four of each kind. A warning says when an
    /// image declares more.
    pub tables: Vec<TableSummary>,
    pub offset: usize,
    pub total: usize,
    pub next_offset: Option<usize>,
    pub symbols: Vec<SymbolRow>,
    pub warnings: Vec<String>,
    /// Sources of names for this format that this tool does not read.
    pub not_read: &'static [&'static str],
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum SymbolOutcome {
    Page(Box<SymbolPage>),
    Unsupported {
        status: &'static str,
        binary_id: String,
        message: String,
    },
}

fn unsupported(binary_id: &str, message: impl Into<String>) -> SymbolOutcome {
    SymbolOutcome::Unsupported {
        status: "unsupported",
        binary_id: binary_id.to_owned(),
        message: message.into(),
    }
}

/// Read one page of symbol table entries from a stored binary.
pub fn page(
    root: &Path,
    binary_id: &str,
    query: &SymbolQuery,
    offset: usize,
    limit: usize,
) -> Result<SymbolOutcome> {
    validate_binary_id(binary_id)?;
    let snapshot = open_snapshot(root, binary_id)?;
    page_with_snapshot(root, binary_id, &snapshot, query, offset, limit)
}

/// Read from a path the caller already verified for this binary ID.
pub fn page_with_snapshot(
    root: &Path,
    binary_id: &str,
    snapshot: &Path,
    query: &SymbolQuery,
    offset: usize,
    limit: usize,
) -> Result<SymbolOutcome> {
    validate_binary_id(binary_id)?;
    ensure!(
        (1..=MAX_SYMBOL_PAGE).contains(&limit),
        "symbol page limit must be 1..={MAX_SYMBOL_PAGE}"
    );
    if let Some(text) = &query.name_contains {
        ensure!(
            !text.is_empty() && text.len() <= MAX_NAME_QUERY_BYTES,
            "name filter must be 1..={MAX_NAME_QUERY_BYTES} bytes"
        );
    }
    let (mut source, origin) = match nav_format::open(root, snapshot)? {
        Opened::Image(source, origin) => (source, origin),
        Opened::Unsupported(message) => return Ok(unsupported(binary_id, message)),
    };
    page_from_source(
        &mut source,
        origin,
        binary_id,
        query,
        offset,
        limit,
        MAX_CALL_TABLE_BYTES,
    )
}

/// Sections listed by [`macho_sections`]; `total` counts them all.
pub const MAX_MACHO_SECTIONS: usize = 256;

/// One Mach-O section as its load command declares it.
#[derive(Debug, Clone, Serialize)]
pub struct MachSectionRow {
    pub segment: String,
    pub name: String,
    /// Preferred virtual address.
    pub address: u64,
    pub size: u64,
    /// File offset of the first byte (same base as the other offsets of
    /// the view); absent for zero-fill sections and a zero `offset`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_offset: Option<u64>,
    /// `SECTION_TYPE` of `flags`, by its `<mach-o/loader.h>` name less
    /// `S_` (`regular`, `zerofill`, `cstring_literals`, `symbol_stubs`, ...).
    #[serde(rename = "type")]
    pub kind: &'static str,
    /// The whole `flags` field: type and attributes.
    pub flags: u32,
    /// `S_ATTR_PURE_INSTRUCTIONS` or `S_ATTR_SOME_INSTRUCTIONS`.
    pub instructions: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct MachSections {
    pub total: usize,
    pub sections: Vec<MachSectionRow>,
}

fn section_type(flags: u32) -> &'static str {
    match flags & 0xff {
        0x0 => "regular",
        0x1 => "zerofill",
        0x2 => "cstring_literals",
        0x3 => "4byte_literals",
        0x4 => "8byte_literals",
        0x5 => "literal_pointers",
        0x6 => "non_lazy_symbol_pointers",
        0x7 => "lazy_symbol_pointers",
        0x8 => "symbol_stubs",
        0x9 => "mod_init_func_pointers",
        0xa => "mod_term_func_pointers",
        0xb => "coalesced",
        0xc => "gb_zerofill",
        0xd => "interposing",
        0xe => "16byte_literals",
        0xf => "dtrace_dof",
        0x10 => "lazy_dylib_symbol_pointers",
        0x11 => "thread_local_regular",
        0x12 => "thread_local_zerofill",
        0x13 => "thread_local_variables",
        0x14 => "thread_local_variable_pointers",
        0x15 => "thread_local_init_function_pointers",
        0x16 => "init_func_offsets",
        _ => "other",
    }
}

/// The section table of a thin Mach-O image or slice view, at most
/// [`MAX_MACHO_SECTIONS`] rows. `Ok(None)` for any other artifact.
pub fn macho_sections(root: &Path, snapshot: &Path) -> Result<Option<MachSections>> {
    let mut source = match nav_format::open(root, snapshot)? {
        Opened::Image(source, _) => source,
        Opened::Unsupported(_) => return Ok(None),
    };
    let Some(layout) = nav_format::parse(&mut source)? else {
        return Ok(None);
    };
    let Details::Mach(mach) = &layout.details else {
        return Ok(None);
    };
    let base = source.base;
    Ok(Some(MachSections {
        total: mach.section_table.len(),
        sections: mach
            .section_table
            .iter()
            .take(MAX_MACHO_SECTIONS)
            .map(|section| MachSectionRow {
                segment: section.segment.clone(),
                name: section.name.clone(),
                address: section.address,
                size: section.size,
                file_offset: (section.offset != 0
                    && !matches!(section.flags & 0xff, 0x1 | 0xc | 0x12))
                .then(|| base + section.offset),
                kind: section_type(section.flags),
                flags: section.flags,
                instructions: section.flags & 0x8000_0400 != 0,
            })
            .collect(),
    }))
}

/// Every symbol row of an ELF or thin Mach-O image, up to `max_rows`, for
/// building a name index. `Ok(None)` means the format has no symbol tables
/// this module reads (PE, or not a native image).
pub(crate) struct Collected {
    pub rows: Vec<SymbolRow>,
    /// Rows the tables hold in all. More than `rows.len()` means truncation.
    pub total: usize,
    pub partial: bool,
    /// `virtual_address` or `section_offset`.
    pub address_kind: &'static str,
    pub warnings: Vec<String>,
}

pub(crate) fn collect(
    root: &Path,
    snapshot: &Path,
    max_rows: usize,
    max_text_bytes: usize,
) -> Result<Option<Collected>> {
    // A cache-aware dyld view (ZWDYV002) is named from the cache's tables.
    if let Some(collected) = crate::dyld_analysis::collect(root, snapshot, max_rows)? {
        return Ok(Some(collected));
    }
    let (mut source, origin) = match nav_format::open_analysis(root, snapshot)? {
        Opened::Image(source, origin) => (source, origin),
        Opened::Unsupported(_) => return Ok(None),
    };
    collect_from_source(&mut source, origin, max_rows, max_text_bytes)
}

pub(crate) fn collect_from_source(
    source: &mut Source,
    origin: ViewOrigin,
    max_rows: usize,
    max_text_bytes: usize,
) -> Result<Option<Collected>> {
    let query = SymbolQuery::default();
    match page_from_source_bounded(
        source,
        origin,
        "",
        &query,
        0,
        max_rows.max(1),
        MAX_CALL_TABLE_BYTES,
        max_text_bytes,
    )? {
        SymbolOutcome::Page(page) => Ok(Some(Collected {
            partial: page.status == SymbolStatus::Partial,
            total: page.total,
            address_kind: page.address_kind,
            rows: page.symbols,
            warnings: page.warnings,
        })),
        SymbolOutcome::Unsupported { .. } => Ok(None),
    }
}

/// A Mach-O stub or symbol pointer that the indirect symbol table binds to
/// a symbol. Both are observed table entries: the section type and its
/// `reserved1` / `reserved2` fields place the entry, and the indirect
/// symbol table names the symbol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IndirectBinding {
    pub address: u64,
    /// The symbol's name as the string table spells it (`_malloc`).
    pub name: String,
    /// A `S_SYMBOL_STUBS` entry (code) rather than a pointer slot (data).
    pub stub: bool,
}

/// Bindings of stubs in a thin Mach-O image or selected slice, and of symbol
/// pointers in 64-bit images. Returns at most `max_bindings` and reports
/// whether the tables were unreadable or bounded.
pub(crate) fn macho_indirect_bindings(
    root: &Path,
    snapshot: &Path,
    max_bindings: usize,
) -> Result<Option<(Vec<IndirectBinding>, bool)>> {
    // A cache-aware dyld view names its stubs and cross-image call targets.
    if let Some(bindings) = crate::dyld_analysis::bindings(root, snapshot, max_bindings)? {
        return Ok(Some(bindings));
    }
    let mut source = match nav_format::open_analysis(root, snapshot)? {
        Opened::Image(source, _) => source,
        Opened::Unsupported(_) => return Ok(None),
    };
    macho_indirect_bindings_from_source(&mut source, max_bindings)
}

pub(crate) fn macho_indirect_bindings_from_source(
    source: &mut Source,
    max_bindings: usize,
) -> Result<Option<(Vec<IndirectBinding>, bool)>> {
    let Some(layout) = nav_format::parse(source)? else {
        return Ok(None);
    };
    let Details::Mach(mach) = &layout.details else {
        return Ok(None);
    };
    macho_bindings_from(source, mach, max_bindings).map(Some)
}

fn macho_bindings_from(
    source: &mut Source,
    mach: &Mach,
    max_bindings: usize,
) -> Result<(Vec<IndirectBinding>, bool)> {
    walk_macho_indirect(source, mach, max_bindings, |entry, name| {
        IndirectBinding {
            address: entry.address,
            stub: entry.section_type == S_SYMBOL_STUBS,
            name: if mach.is_64 {
                display_table_name(name)
            } else {
                // The 32-bit walk validated the entire name.
                String::from_utf8_lossy(name).into_owned()
            },
        }
    })
}

const S_SYMBOL_STUBS: u32 = 0x8;

/// One stub or symbol pointer the indirect symbol table binds to a symbol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IndirectEntry {
    pub address: u64,
    /// The section type: `S_SYMBOL_STUBS`, `S_NON_LAZY_SYMBOL_POINTERS`,
    /// `S_LAZY_SYMBOL_POINTERS` or `S_LAZY_DYLIB_SYMBOL_POINTERS`.
    pub section_type: u32,
    /// Index of the entry in the indirect symbol table.
    pub entry: u64,
    /// The symbol table index the entry names.
    pub symbol: u32,
}

/// The stubs and symbol pointers of a Mach-O image with the symbols the
/// indirect symbol table names for them, at most `max_entries`, and
/// whether the tables were unreadable or bounded.
pub(crate) fn macho_indirect_entries(
    source: &mut Source,
    mach: &Mach,
    max_bindings: usize,
) -> Result<(Vec<IndirectEntry>, bool)> {
    // The linkage join already has symbol names indexed by nlist row.
    walk_macho_indirect(source, mach, max_bindings, |entry, _| entry)
}

/// Validate names in place. Only the standalone binding view needs to
/// materialize the text; the linkage join keeps just the symbol index.
fn walk_macho_indirect<T>(
    source: &mut Source,
    mach: &Mach,
    max_bindings: usize,
    mut keep: impl FnMut(IndirectEntry, &[u8]) -> T,
) -> Result<(Vec<T>, bool)> {
    const LC_SEGMENT: u32 = 0x1;
    const LC_SEGMENT_64: u32 = 0x19;
    const LC_SYMTAB: u32 = 0x2;
    const LC_DYSYMTAB: u32 = 0xb;
    // Section types: non-lazy and lazy symbol pointers, stubs, lazy dylib
    // symbol pointers.
    const POINTERS: [u32; 3] = [0x6, 0x7, 0x10];
    const STUBS: u32 = 0x8;
    const INDIRECT_LOCAL_OR_ABSOLUTE: u32 = 0xc000_0000;
    const MAX_INDIRECT_ENTRIES: u64 = 4 * 1024 * 1024;
    let e = mach.endian;
    let (header_size, record_size) = if mach.is_64 { (32, 16) } else { (28, 12) };
    let head = source.read(0, header_size)?;
    let command_count = e.u32(&head, 16) as usize;
    let command_bytes = e.u32(&head, 20) as usize;
    ensure!(
        command_count <= 65_536 && command_bytes <= 16 * 1024 * 1024,
        "Mach-O load command table exceeds bounded size"
    );
    let commands = source.read(header_size as u64, command_bytes)?;
    // (address, size, type, reserved1, reserved2) of every indirect section.
    let mut sections: Vec<(u64, u64, u32, u32, u32)> = Vec::new();
    let mut indirect: Option<(u64, u64)> = None;
    let mut symtab_seen = false;
    let mut partial = false;
    let mut at = 0_usize;
    for _ in 0..command_count {
        let Some(header) = commands.get(at..at + 8) else {
            partial = true;
            break;
        };
        let command = e.u32(header, 0);
        let size = e.u32(header, 4) as usize;
        let Some(body) = commands
            .get(at..at.saturating_add(size))
            .filter(|_| size >= 8)
        else {
            partial = true;
            break;
        };
        if !mach.is_64 && !size.is_multiple_of(4) {
            return Ok((Vec::new(), true));
        }
        match command {
            LC_SEGMENT_64 if mach.is_64 && body.len() >= 72 => {
                let count = e.u32(body, 64) as usize;
                for ordinal in 0..count {
                    let begin = 72 + ordinal * 80;
                    let Some(raw) = body.get(begin..begin + 80) else {
                        partial = true;
                        break;
                    };
                    let flags = e.u32(raw, 64);
                    let kind = flags & 0xff;
                    if kind == STUBS || POINTERS.contains(&kind) {
                        sections.push((
                            e.u64(raw, 32),
                            e.u64(raw, 40),
                            kind,
                            e.u32(raw, 68),
                            e.u32(raw, 72),
                        ));
                    }
                }
            }
            LC_SEGMENT if !mach.is_64 => {
                const SEGMENT_BYTES: usize = 56;
                const SECTION_BYTES: usize = 68;
                if body.len() < SEGMENT_BYTES {
                    return Ok((Vec::new(), true));
                }
                let count = e.u32(body, 48) as usize;
                if count
                    .checked_mul(SECTION_BYTES)
                    .and_then(|size| size.checked_add(SEGMENT_BYTES))
                    != Some(body.len())
                {
                    return Ok((Vec::new(), true));
                }
                let segment_address = u64::from(e.u32(body, 24));
                let segment_size = u64::from(e.u32(body, 28));
                let segment_file = u64::from(e.u32(body, 32));
                let segment_file_size = u64::from(e.u32(body, 36));
                let executable = e.u32(body, 44) & 4 != 0;
                for raw in body[SEGMENT_BYTES..].chunks_exact(SECTION_BYTES) {
                    let flags = e.u32(raw, 56);
                    if flags & 0xff != STUBS {
                        continue;
                    }
                    let address = u64::from(e.u32(raw, 32));
                    let size = u64::from(e.u32(raw, 36));
                    let offset = u64::from(e.u32(raw, 40));
                    let stride = e.u32(raw, 64);
                    let start = address.checked_sub(segment_address);
                    if !executable
                        || flags & 0x8000_0400 == 0
                        || segment_file + segment_file_size > source.size
                        || offset < (header_size + command_bytes) as u64
                        || address + size > (1u64 << 32)
                        || !start.is_some_and(|start| {
                            segment_file + start == offset
                                && start + size <= segment_size.min(segment_file_size)
                        })
                        || stride == 0
                        || !size.is_multiple_of(u64::from(stride))
                    {
                        return Ok((Vec::new(), true));
                    }
                    if size != 0 {
                        sections.push((address, size, STUBS, e.u32(raw, 60), stride));
                    }
                }
            }
            LC_SEGMENT_64 if !mach.is_64 => return Ok((Vec::new(), true)),
            LC_SYMTAB if !mach.is_64 => {
                if symtab_seen || body.len() != 24 {
                    return Ok((Vec::new(), true));
                }
                symtab_seen = true;
            }
            LC_DYSYMTAB if !mach.is_64 => {
                if indirect.is_some() || body.len() != 80 {
                    return Ok((Vec::new(), true));
                }
                indirect = Some((u64::from(e.u32(body, 56)), u64::from(e.u32(body, 60))));
            }
            LC_DYSYMTAB if body.len() >= 64 => {
                indirect = Some((u64::from(e.u32(body, 56)), u64::from(e.u32(body, 60))));
            }
            _ => {}
        }
        at += size;
    }
    if !mach.is_64 && (partial || at != commands.len()) {
        return Ok((Vec::new(), true));
    }
    let (Some((table_offset, entries)), Some(symtab)) = (indirect, mach.symtab.as_ref()) else {
        return Ok((Vec::new(), partial));
    };
    if entries == 0 || sections.is_empty() {
        return Ok((Vec::new(), partial));
    }
    let symbol_bytes = u64::from(symtab.symbol_count) * record_size as u64;
    if entries > MAX_INDIRECT_ENTRIES
        || symbol_bytes > MAX_TABLE_BYTES
        || symtab.string_size > MAX_TABLE_BYTES
    {
        return Ok((Vec::new(), true));
    }
    let undefined = if mach.is_64 {
        None
    } else {
        let Some(dysymtab) = mach.dysymtab.as_ref() else {
            return Ok((Vec::new(), true));
        };
        let (first, count) = dysymtab.undefined;
        let Some(end) = first
            .checked_add(count)
            .filter(|&end| end <= symtab.symbol_count)
        else {
            return Ok((Vec::new(), true));
        };
        let tables = [
            (table_offset, entries * 4),
            (symtab.symbol_offset, symbol_bytes),
            (symtab.string_offset, symtab.string_size),
        ];
        if tables.iter().enumerate().any(|(index, &(offset, size))| {
            offset < (header_size + command_bytes) as u64
                || !offset
                    .checked_add(size)
                    .is_some_and(|end| end <= source.size)
                || tables[..index].iter().any(|&(other, n)| {
                    offset < other.saturating_add(n) && other < offset.saturating_add(size)
                })
        }) {
            return Ok((Vec::new(), true));
        }
        sections.sort_unstable_by_key(|section| section.0);
        if sections
            .windows(2)
            .any(|pair| pair[0].0 + pair[0].1 > pair[1].0)
        {
            return Ok((Vec::new(), true));
        }
        Some(first..end)
    };
    let table = source.read(table_offset, (entries * 4) as usize)?;
    let symbols = source.read(symtab.symbol_offset, symbol_bytes as usize)?;
    let strings = source.read(symtab.string_offset, symtab.string_size as usize)?;
    let mut bindings = Vec::new();
    // Indirect entries visited in all. Sections may overlap in the table, so
    // a per-section bound alone lets a hostile file with many sections that
    // each claim the whole table visit `sections * entries` rows; the walk
    // visits at most twice the table instead.
    let mut visits_left = entries.saturating_mul(2);
    'sections: for (address, size, kind, first, stride) in sections {
        let stride = if kind == STUBS { u64::from(stride) } else { 8 };
        if stride == 0 {
            partial = true;
            continue;
        }
        for index in 0..size / stride {
            if visits_left == 0 {
                partial = true;
                break 'sections;
            }
            visits_left -= 1;
            let Some(entry) = u64::from(first)
                .checked_add(index)
                .filter(|&entry| entry < entries)
            else {
                partial = true;
                break;
            };
            let symbol = e.u32(&table, (entry * 4) as usize);
            if symbol & INDIRECT_LOCAL_OR_ABSOLUTE != 0 {
                continue;
            }
            let Some(row) = (symbol as usize)
                .checked_mul(record_size)
                .and_then(|offset| symbols.get(offset..offset.saturating_add(record_size)))
            else {
                partial = true;
                continue;
            };
            let name = if let Some(undefined) = &undefined {
                // An external undefined symbol in the dynamic import range.
                // A nonzero value would describe storage for a common symbol.
                if !undefined.contains(&symbol)
                    || row[4] != 0x01
                    || row[5] != 0
                    || e.u32(row, 8) != 0
                {
                    partial = true;
                    continue;
                }
                let ordinal = usize::from(e.u16(row, 6) >> 8);
                if mach.flags & MH_TWOLEVEL != 0 && !(1..=0xfd).contains(&ordinal) {
                    partial = true;
                    continue;
                }
                if mach.flags & MH_TWOLEVEL != 0
                    && !mach
                        .libraries
                        .get(ordinal - 1)
                        .is_some_and(|name| !name.is_empty())
                {
                    partial = true;
                    continue;
                }
                let tail = strings.get(e.u32(row, 0) as usize..);
                tail.and_then(|tail| {
                    let end = tail
                        .iter()
                        .take(4 * MAX_NAME_CHARS + 1)
                        .position(|&b| b == 0)?;
                    let name = std::str::from_utf8(&tail[..end]).ok()?;
                    (!name.is_empty() && !name.chars().any(char::is_control))
                        .then_some(name.as_bytes())
                })
            } else {
                table_name_bytes(&strings, u64::from(e.u32(row, 0)))
            };
            let Some(name) = name else {
                partial = true;
                continue;
            };
            if name.is_empty() {
                continue;
            }
            if bindings.len() == max_bindings {
                return Ok((bindings, true));
            }
            bindings.push(keep(
                IndirectEntry {
                    address: address.wrapping_add(index * stride),
                    section_type: kind,
                    entry,
                    symbol,
                },
                name,
            ));
        }
    }
    Ok((bindings, partial))
}

/// `budget` bounds the table bytes this call reads in all.
fn page_from_source(
    source: &mut Source,
    origin: ViewOrigin,
    binary_id: &str,
    query: &SymbolQuery,
    offset: usize,
    limit: usize,
    budget: u64,
) -> Result<SymbolOutcome> {
    page_from_source_bounded(
        source,
        origin,
        binary_id,
        query,
        offset,
        limit,
        budget,
        usize::MAX,
    )
}

/// As `page_from_source`. `keep_bytes` bounds the name text the kept rows
/// hold in all: many table entries can name one long string, so a row bound
/// alone does not bound the memory of a large collection.
#[allow(clippy::too_many_arguments)]
fn page_from_source_bounded(
    source: &mut Source,
    origin: ViewOrigin,
    binary_id: &str,
    query: &SymbolQuery,
    offset: usize,
    limit: usize,
    budget: u64,
    keep_bytes: usize,
) -> Result<SymbolOutcome> {
    let Some(layout) = nav_format::parse(source)? else {
        return Ok(unsupported(
            binary_id,
            "The stored object is not an ELF or thin Mach-O image.",
        ));
    };
    let mut reader = Reader {
        source,
        query,
        needle: query.name_contains.as_ref().map(|text| {
            if query.ignore_case {
                text.to_lowercase()
            } else {
                text.clone()
            }
        }),
        offset,
        limit,
        matched: 0,
        rows: Vec::new(),
        tables: Vec::new(),
        warnings: layout.warnings.iter().take(16).cloned().collect(),
        partial: false,
        budget,
        budget_spent: false,
        keep_bytes,
    };
    let mut address_kind = "virtual_address";
    let not_read: &'static [&'static str] = match &layout.details {
        Details::Pe => {
            return Ok(unsupported(
                binary_id,
                "PE images have dedicated tools. Use read_pe_imports, read_pe_delay_imports, \
                 and read_pe_exports (CLI: pe-imports, pe-delay-imports, pe-exports).",
            ));
        }
        Details::Elf(elf) => {
            if elf.relocatable {
                address_kind = "section_offset";
                reader.warnings.push(
                    "Symbol address values in a relocatable object are offsets into the \
                     symbol's section, not virtual addresses."
                        .to_owned(),
                );
            }
            reader.partial |= elf.sections_incomplete;
            reader.elf(&layout, elf)?;
            &[
                "symbol version tables (.gnu.version*)",
                "dynamic symbols reachable only through PT_DYNAMIC when section headers are absent",
                "SHN_XINDEX extended section indexes",
            ]
        }
        Details::Mach(mach) => {
            // Every Mach-O layout warning reports a damaged load command.
            reader.partial |= !layout.warnings.is_empty();
            match query.view {
                SymbolView::Imports => {
                    macho_linkage::read(&mut reader, &layout, mach)?;
                    macho_linkage::IMPORTS_NOT_READ
                }
                SymbolView::Exports => {
                    macho_linkage::read(&mut reader, &layout, mach)?;
                    macho_linkage::EXPORTS_NOT_READ
                }
                _ => {
                    reader.mach(mach)?;
                    macho_linkage::SYMTAB_VIEWS_NOT_READ
                }
            }
        }
    };
    let total = reader.matched;
    ensure!(offset <= total, "symbol offset exceeds total {total}");
    let next = offset + reader.rows.len();
    reader.warnings.truncate(32);
    Ok(SymbolOutcome::Page(Box::new(SymbolPage {
        status: if reader.partial {
            SymbolStatus::Partial
        } else {
            SymbolStatus::Complete
        },
        binary_id: binary_id.to_owned(),
        format: layout.format,
        architecture: layout.architecture,
        file_offset_base: match origin {
            ViewOrigin::Binary => "binary",
            ViewOrigin::MachoSliceParent { .. } => "universal_parent",
        },
        view: query.view,
        address_kind,
        tables: reader.tables,
        offset,
        total,
        next_offset: (next < total).then_some(next),
        symbols: reader.rows,
        warnings: reader.warnings,
        not_read,
    })))
}

struct Reader<'a> {
    source: &'a mut Source,
    query: &'a SymbolQuery,
    needle: Option<String>,
    offset: usize,
    limit: usize,
    matched: usize,
    rows: Vec<SymbolRow>,
    tables: Vec<TableSummary>,
    warnings: Vec<String>,
    partial: bool,
    /// Table bytes this call may still read.
    budget: u64,
    budget_spent: bool,
    /// Name bytes the kept rows may still hold.
    keep_bytes: usize,
}

/// The name at `index` of a string table, cut to `MAX_NAME_CHARS`.
///
/// Only the bytes a kept name can use are looked at (a character is at most
/// four bytes). The terminator was searched for, and the text validated, to
/// the end of the table for every symbol, so a 64 MiB table without a NUL
/// before its end cost 64 MiB per row: quadratic with up to four million
/// rows. A name longer than the window is cut exactly as before; one that
/// reaches the end of the table without a terminator is still not a name.
fn table_name(bytes: &[u8], index: u64) -> Option<String> {
    table_name_bytes(bytes, index).map(display_table_name)
}

fn display_table_name(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .chars()
        .take(MAX_NAME_CHARS)
        .collect()
}

fn table_name_bytes(bytes: &[u8], index: u64) -> Option<&[u8]> {
    const WINDOW: usize = 4 * MAX_NAME_CHARS + 1;
    let rest = bytes.get(usize::try_from(index).ok()?..)?;
    let window = &rest[..rest.len().min(WINDOW)];
    let end = match window.iter().position(|byte| *byte == 0) {
        Some(end) => end,
        None if window.len() == WINDOW => WINDOW - 1,
        None => return None,
    };
    Some(&rest[..end])
}

impl Reader<'_> {
    /// Count a matching row and keep it when it falls inside the page.
    fn offer(&mut self, row: SymbolRow) {
        if let Some(needle) = &self.needle {
            let hit = |text: &str| {
                if self.query.ignore_case {
                    text.to_lowercase().contains(needle)
                } else {
                    text.contains(needle)
                }
            };
            if !hit(&row.name) && !row.demangled.as_deref().is_some_and(hit) {
                return;
            }
        }
        if self.matched >= self.offset && self.rows.len() < self.limit {
            let text = row.name.len() + row.demangled.as_ref().map_or(0, String::len);
            if text <= self.keep_bytes {
                self.keep_bytes -= text;
                self.rows.push(row);
            } else {
                // The row is counted but not kept, so the total shows it.
                self.keep_bytes = 0;
            }
        }
        self.matched += 1;
    }

    fn read_table(&mut self, what: &str, offset: u64, size: u64) -> Option<Vec<u8>> {
        if size > MAX_TABLE_BYTES {
            self.partial = true;
            self.warnings.push(format!(
                "{what} is {size} bytes, above the {MAX_TABLE_BYTES} byte read bound"
            ));
            return None;
        }
        if size > self.budget {
            self.partial = true;
            // Later tables are skipped too, so the bound holds for the call.
            // One warning covers all of them.
            if !std::mem::replace(&mut self.budget_spent, true) {
                self.warnings.push(format!(
                    "{what} and any later table were not read: this call reached its bound \
                     on table bytes"
                ));
            }
            self.budget = 0;
            return None;
        }
        self.budget -= size;
        match self.source.read(offset, size as usize) {
            Ok(bytes) => Some(bytes),
            Err(error) => {
                self.partial = true;
                self.warnings.push(format!("{what} is unreadable: {error}"));
                None
            }
        }
    }

    fn elf(&mut self, layout: &Layout, elf: &Elf) -> Result<()> {
        let view = self.query.view;
        let has_dynsym = elf.sections.iter().any(|s| s.kind == SHT_DYNSYM);
        if elf.sections.is_empty() {
            // Not an empty symbol table: the tables were never located.
            self.partial = true;
            self.warnings.push(
                "The ELF has no section headers. Symbol tables are located through section \
                 headers, so none can be listed. Dynamic symbols may still exist behind \
                 PT_DYNAMIC."
                    .to_owned(),
            );
        }
        for (kind, table) in [(SHT_SYMTAB, "symtab"), (SHT_DYNSYM, "dynsym")] {
            let dynamic = kind == SHT_DYNSYM;
            let found: Vec<(usize, &ElfSection)> = elf
                .sections
                .iter()
                .enumerate()
                .filter(|(_, section)| section.kind == kind)
                .collect();
            if found.is_empty() {
                self.tables.push(TableSummary {
                    table,
                    state: "absent",
                    entries: 0,
                    file_offset: None,
                    entry_size: None,
                });
                continue;
            }
            // Imports and exports come from the dynamic table when it exists.
            let wanted = match view {
                SymbolView::All => true,
                SymbolView::Static => !dynamic,
                SymbolView::Dynamic => dynamic,
                SymbolView::Imports | SymbolView::Exports => dynamic == has_dynsym,
            };
            if found.len() > MAX_TABLES_PER_KIND {
                self.partial = true;
                self.warnings.push(format!(
                    "{} {table} sections exist; only the first {MAX_TABLES_PER_KIND} are read",
                    found.len()
                ));
            }
            for (section_index, section) in found.into_iter().take(MAX_TABLES_PER_KIND) {
                let entry_size = if elf.is_64 { 24 } else { 16 };
                let base = self.source.base;
                let summary = |state| TableSummary {
                    table,
                    state,
                    entries: section.size / entry_size,
                    // Report values from file fields: wrapping, as the shipping
                    // build always did (P2-L8d), not a panic with overflow checks.
                    file_offset: Some(base.wrapping_add(section.offset)),
                    entry_size: Some(entry_size),
                };
                if section.entry_size != entry_size {
                    self.partial = true;
                    self.warnings.push(format!(
                        "{table} has entry size {}, expected {entry_size}",
                        section.entry_size
                    ));
                    self.tables.push(summary("unreadable"));
                    continue;
                }
                if !wanted {
                    self.tables.push(summary("present"));
                    continue;
                }
                let Some(entries) = self.read_table(table, section.offset, section.size) else {
                    self.tables.push(summary("unreadable"));
                    continue;
                };
                self.tables.push(summary("present"));
                let strings = elf.sections.get(section.link as usize);
                let names = strings
                    .and_then(|s| self.read_table("symbol string table", s.offset, s.size))
                    .unwrap_or_default();
                let names_at = strings.map_or(0, |s| s.offset);
                let first_kept = self.rows.len();
                for (index, raw) in entries.chunks_exact(entry_size as usize).enumerate() {
                    if index == 0 {
                        continue; // The reserved null entry.
                    }
                    let e = elf.endian;
                    let (name_at, info, other, shndx, value, size) = if elf.is_64 {
                        (
                            e.u32(raw, 0),
                            raw[4],
                            raw[5],
                            e.u16(raw, 6),
                            e.u64(raw, 8),
                            e.u64(raw, 16),
                        )
                    } else {
                        (
                            e.u32(raw, 0),
                            raw[12],
                            raw[13],
                            e.u16(raw, 14),
                            e.u32(raw, 4) as u64,
                            e.u32(raw, 8) as u64,
                        )
                    };
                    let undefined = shndx == 0;
                    let binding = match info >> 4 {
                        0 => "local",
                        1 => "global",
                        2 => "weak",
                        10 => "gnu_unique",
                        _ => "other",
                    };
                    let kind = match info & 0xf {
                        0 => "none",
                        1 => "object",
                        2 => "function",
                        3 => "section",
                        4 => "file",
                        5 => "common",
                        6 => "tls",
                        10 => "gnu_ifunc",
                        _ => "other",
                    };
                    let external = binding != "local";
                    // STV_INTERNAL and STV_HIDDEN names are not exported.
                    let visible = matches!(other & 3, 0 | 3);
                    let role = if undefined && external {
                        SymbolRole::Import
                    } else if !external || undefined {
                        SymbolRole::Local
                    } else if dynamic && visible && !matches!(kind, "section" | "file") {
                        SymbolRole::Export
                    } else {
                        SymbolRole::Defined
                    };
                    let name = table_name(&names, u64::from(name_at)).unwrap_or_default();
                    let keep = match view {
                        SymbolView::Imports => role == SymbolRole::Import && !name.is_empty(),
                        SymbolView::Exports => {
                            !undefined
                                && external
                                && visible
                                && !matches!(kind, "section" | "file")
                                && !name.is_empty()
                        }
                        _ => true,
                    };
                    if !keep {
                        continue;
                    }
                    let demangled = demangle(&name);
                    self.offer(SymbolRow {
                        table,
                        index: index as u32,
                        entry_file_offset: self
                            .source
                            .base
                            .wrapping_add(section.offset)
                            .wrapping_add((index as u64).wrapping_mul(entry_size)),
                        name_file_offset: (!name.is_empty()).then(|| {
                            self.source
                                .base
                                .wrapping_add(names_at)
                                .wrapping_add(u64::from(name_at))
                        }),
                        demangle_scheme: demangled.as_ref().map(|(_, scheme)| *scheme),
                        demangled: demangled.map(|(text, _)| text),
                        name,
                        // The value of a common symbol is its alignment.
                        address: (!undefined && shndx != 0xfff2).then_some(value),
                        size: Some(size),
                        kind,
                        binding,
                        section: match shndx {
                            0 => None,
                            0xfff1 => Some("SHN_ABS".to_owned()),
                            0xfff2 => Some("SHN_COMMON".to_owned()),
                            0xffff => Some("SHN_XINDEX".to_owned()),
                            index => elf
                                .sections
                                .get(index as usize)
                                .map(|section| section.name.clone()),
                        },
                        role,
                        library: None,
                        library_ordinal: None,
                        slots: Vec::new(),
                        slots_truncated: false,
                        linkage: None,
                    });
                }
                if dynamic {
                    self.elf_slots(layout, elf, section_index, first_kept);
                }
            }
        }
        Ok(())
    }

    /// Attach relocation slots to the dynamic import rows kept on this page.
    fn elf_slots(&mut self, layout: &Layout, elf: &Elf, dynsym: usize, first_kept: usize) {
        let mut wanted: HashMap<u32, usize> = HashMap::new();
        for (position, row) in self.rows.iter().enumerate().skip(first_kept) {
            if row.role == SymbolRole::Import {
                wanted.insert(row.index, position);
            }
        }
        if wanted.is_empty() {
            return;
        }
        let mut searched = 0;
        for section in &elf.sections {
            let rela = section.kind == SHT_RELA;
            if !(rela || section.kind == SHT_REL) || section.link as usize != dynsym {
                continue;
            }
            if searched == MAX_RELOCATION_SECTIONS {
                self.partial = true;
                self.warnings.push(format!(
                    "more than {MAX_RELOCATION_SECTIONS} relocation sections name this symbol \
                     table; import slots from the rest are missing"
                ));
                break;
            }
            searched += 1;
            let entry_size: u64 = match (elf.is_64, rela) {
                (true, true) => 24,
                (true, false) => 16,
                (false, true) => 12,
                (false, false) => 8,
            };
            if section.entry_size != entry_size {
                continue;
            }
            let Some(entries) = self.read_table(&section.name, section.offset, section.size) else {
                continue;
            };
            for (index, raw) in entries.chunks_exact(entry_size as usize).enumerate() {
                let e = elf.endian;
                let (address, symbol, kind) = if elf.is_64 {
                    let info = e.u64(raw, 8);
                    (e.u64(raw, 0), (info >> 32) as u32, info as u32)
                } else {
                    let info = e.u32(raw, 4);
                    (e.u32(raw, 0) as u64, info >> 8, info & 0xff)
                };
                let Some(position) = wanted.get(&symbol) else {
                    continue;
                };
                let row = &mut self.rows[*position];
                if row.slots.len() == MAX_SLOTS_PER_SYMBOL {
                    row.slots_truncated = true;
                    continue;
                }
                row.slots.push(ImportSlot {
                    address,
                    relocation_file_offset: self
                        .source
                        .base
                        .wrapping_add(section.offset)
                        .wrapping_add((index as u64).wrapping_mul(entry_size)),
                    relocation_type: kind,
                    relocation_section: section.name.clone(),
                });
            }
        }
        if crate::mips64::Variant::for_architecture(&layout.architecture).is_some() {
            self.mips_got_slots(elf, &wanted);
        }
    }

    /// MIPS: the global part of the GOT has no relocations. Its entries
    /// follow the `DT_MIPS_LOCAL_GOTNO` local entries from `DT_PLTGOT`, one
    /// per dynamic symbol from `DT_MIPS_GOTSYM` to `DT_MIPS_SYMTABNO`, in
    /// symbol order (SYSV ABI MIPS supplement, "Global Offset Table"). The
    /// binding is the `DT_MIPS_GOTSYM` row of `.dynamic` (relocation type 0).
    fn mips_got_slots(&mut self, elf: &Elf, wanted: &HashMap<u32, usize>) {
        const DT_PLTGOT: u64 = 3;
        const DT_MIPS_LOCAL_GOTNO: u64 = 0x7000_000a;
        const DT_MIPS_SYMTABNO: u64 = 0x7000_0011;
        const DT_MIPS_GOTSYM: u64 = 0x7000_0013;
        const SHT_DYNAMIC: u32 = 6;
        let Some(section) = elf
            .sections
            .iter()
            .find(|section| section.kind == SHT_DYNAMIC)
        else {
            return;
        };
        let row_bytes: usize = if elf.is_64 { 16 } else { 8 };
        let Some(rows) = self.read_table(&section.name, section.offset, section.size) else {
            return;
        };
        let e = elf.endian;
        let (mut got, mut local, mut count, mut first) = (None, None, None, None);
        for (index, row) in rows.chunks_exact(row_bytes).enumerate() {
            let (tag, value) = if elf.is_64 {
                (e.u64(row, 0), e.u64(row, 8))
            } else {
                (u64::from(e.u32(row, 0)), u64::from(e.u32(row, 4)))
            };
            match tag {
                0 => break,
                DT_PLTGOT => got = got.or(Some(value)),
                DT_MIPS_LOCAL_GOTNO => local = local.or(Some(value)),
                DT_MIPS_SYMTABNO => count = count.or(Some(value)),
                DT_MIPS_GOTSYM => first = first.or(Some((value, index))),
                _ => {}
            }
        }
        let (Some(got), Some(local), Some(count), Some((first, row))) = (got, local, count, first)
        else {
            return;
        };
        let width = if elf.is_64 { 8 } else { 4 };
        let binding = self.source.base + section.offset + (row * row_bytes) as u64;
        for (&symbol, &position) in wanted {
            let symbol = u64::from(symbol);
            if symbol < first || symbol >= count {
                continue;
            }
            let Some(address) = (symbol - first)
                .checked_add(local)
                .and_then(|entry| entry.checked_mul(width))
                .and_then(|offset| got.checked_add(offset))
                .filter(|&address| elf.is_64 || address <= u64::from(u32::MAX))
            else {
                continue;
            };
            let row = &mut self.rows[position];
            if row.slots.len() == MAX_SLOTS_PER_SYMBOL {
                row.slots_truncated = true;
                continue;
            }
            row.slots.push(ImportSlot {
                address,
                relocation_file_offset: binding,
                relocation_type: 0,
                relocation_section: section.name.clone(),
            });
        }
    }

    fn mach(&mut self, mach: &Mach) -> Result<()> {
        let view = self.query.view;
        let Some(symtab) = &mach.symtab else {
            self.tables.push(TableSummary {
                table: "symtab",
                state: "absent",
                entries: 0,
                file_offset: None,
                entry_size: None,
            });
            return Ok(());
        };
        let entry_size: u64 = if mach.is_64 { 16 } else { 12 };
        let bytes = u64::from(symtab.symbol_count) * entry_size;
        let base = self.source.base;
        let summary = |state| TableSummary {
            table: "symtab",
            state,
            entries: u64::from(symtab.symbol_count),
            file_offset: Some(base + symtab.symbol_offset),
            entry_size: Some(entry_size),
        };
        let Some(entries) = self.read_table("symtab", symtab.symbol_offset, bytes) else {
            self.tables.push(summary("unreadable"));
            return Ok(());
        };
        self.tables.push(summary("present"));
        // LC_DYSYMTAB partitions the table. Its external ranges are the
        // dynamic view.
        let dynamic_ranges = mach
            .dysymtab
            .as_ref()
            .map(|table| [table.external_defined, table.undefined]);
        self.tables.push(TableSummary {
            table: "dysymtab",
            state: if dynamic_ranges.is_some() {
                "present"
            } else {
                "absent"
            },
            entries: dynamic_ranges.map_or(0, |ranges| {
                ranges.iter().map(|range| u64::from(range.1)).sum()
            }),
            file_offset: None,
            entry_size: None,
        });
        if view == SymbolView::Dynamic && dynamic_ranges.is_none() {
            self.warnings.push(
                "No LC_DYSYMTAB command. The dynamic view is empty. Use view all or static."
                    .to_owned(),
            );
            return Ok(());
        }
        let names = self
            .read_table(
                "symbol string table",
                symtab.string_offset,
                symtab.string_size,
            )
            .unwrap_or_default();
        for (index, raw) in entries.chunks_exact(entry_size as usize).enumerate() {
            let e = mach.endian;
            let name_at = e.u32(raw, 0);
            let (kind_byte, section, desc) = (raw[4], raw[5], e.u16(raw, 6));
            let value = if mach.is_64 {
                e.u64(raw, 8)
            } else {
                e.u32(raw, 8) as u64
            };
            let stab = kind_byte & 0xe0 != 0;
            let external = kind_byte & 0x01 != 0;
            let private = kind_byte & 0x10 != 0;
            let kind_bits = kind_byte & 0x0e;
            // N_UNDF, and N_PBUD (undefined, prebound to a library).
            let undefined = !stab && matches!(kind_bits, 0x0 | 0xc);
            let kind = if stab {
                "debug"
            } else {
                match kind_bits {
                    0x0 => "undefined",
                    0x2 => "absolute",
                    0xa => "indirect",
                    0xc => "prebound_undefined",
                    0xe => "section_defined",
                    _ => "other",
                }
            };
            let role = if stab {
                SymbolRole::Debug
            } else if undefined && external {
                SymbolRole::Import
            } else if !undefined && external && !private {
                SymbolRole::Export
            } else {
                SymbolRole::Local
            };
            let in_dynamic = dynamic_ranges.is_some_and(|ranges| {
                ranges.iter().any(|(first, count)| {
                    (index as u64) >= u64::from(*first)
                        && (index as u64) < u64::from(*first) + u64::from(*count)
                })
            });
            let keep = match view {
                SymbolView::All | SymbolView::Static => true,
                SymbolView::Dynamic => in_dynamic,
                SymbolView::Imports => role == SymbolRole::Import,
                SymbolView::Exports => role == SymbolRole::Export,
            };
            if !keep {
                continue;
            }
            let name = table_name(&names, u64::from(name_at)).unwrap_or_default();
            // Mach-O C symbols carry one extra leading underscore.
            let demangled = name.strip_prefix('_').and_then(demangle);
            let ordinal = (desc >> 8) as u8;
            let two_level = undefined && external && mach.flags & MH_TWOLEVEL != 0;
            self.offer(SymbolRow {
                table: "symtab",
                index: index as u32,
                entry_file_offset: self.source.base
                    + symtab.symbol_offset
                    + index as u64 * entry_size,
                name_file_offset: (!name.is_empty())
                    .then(|| self.source.base + symtab.string_offset + u64::from(name_at)),
                demangle_scheme: demangled.as_ref().map(|(_, scheme)| *scheme),
                demangled: demangled.map(|(text, _)| text),
                name,
                // The value of an N_INDR alias indexes the string table.
                address: (!undefined && (stab || kind_bits != 0xa)).then_some(value),
                size: None,
                kind,
                binding: if !external {
                    "local"
                } else if (desc & (if undefined { 0x40 } else { 0x80 })) != 0 {
                    "weak"
                } else {
                    "global"
                },
                section: (!stab && section != 0)
                    .then(|| mach.section_names.get(section as usize - 1).cloned())
                    .flatten(),
                role,
                library: two_level
                    .then(|| match ordinal {
                        0 => Some("(self)".to_owned()),
                        0xfe => Some("(dynamic lookup)".to_owned()),
                        0xff => Some("(main executable)".to_owned()),
                        ordinal => mach.libraries.get(ordinal as usize - 1).cloned(),
                    })
                    .flatten(),
                library_ordinal: two_level.then_some(ordinal),
                slots: Vec::new(),
                slots_truncated: false,
                linkage: None,
            });
        }
        Ok(())
    }
}

fn source_name(text: &str) -> Option<(&str, &str)> {
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 || digits > 4 {
        return None;
    }
    let length: usize = text[..digits].parse().ok()?;
    let rest = &text[digits..];
    if length == 0 || !rest.is_char_boundary(length) || rest.len() < length {
        return None;
    }
    Some(rest.split_at(length))
}

/// Undo the escapes of one legacy Rust path component.
fn rust_legacy_component(component: &str) -> Option<String> {
    let mut text = component;
    if text.starts_with("_$") {
        text = &text[1..];
    }
    let mut out = String::new();
    while !text.is_empty() {
        if let Some(rest) = text.strip_prefix("..") {
            out.push_str("::");
            text = rest;
        } else if let Some(rest) = text.strip_prefix('$') {
            let end = rest.find('$')?;
            let escape = &rest[..end];
            let literal = match escape {
                "SP" => "@",
                "BP" => "*",
                "RF" => "&",
                "LT" => "<",
                "GT" => ">",
                "LP" => "(",
                "RP" => ")",
                "C" => ",",
                _ => "",
            };
            if literal.is_empty() {
                let code = u32::from_str_radix(escape.strip_prefix('u')?, 16).ok()?;
                out.push(char::from_u32(code)?);
            } else {
                out.push_str(literal);
            }
            text = &rest[end + 1..];
        } else {
            let c = text.chars().next()?;
            out.push(c);
            text = &text[c.len_utf8()..];
        }
    }
    Some(out)
}

fn rust_legacy_demangle(body: &str) -> Option<String> {
    let mut rest = body.strip_prefix('N')?;
    // CV and reference qualifiers of a member function.
    rest = rest.trim_start_matches(['r', 'V', 'K', 'R', 'O']);
    let mut parts: Vec<&str> = Vec::new();
    loop {
        if let Some(after) = rest.strip_prefix('E') {
            rest = after;
            break;
        }
        let (ident, after) = source_name(rest)?;
        parts.push(ident);
        rest = after;
    }
    let last = *parts.last()?;
    let is_hash = last.len() == 17
        && last.starts_with('h')
        && last[1..].bytes().all(|b| b.is_ascii_hexdigit());
    if is_hash && parts.len() >= 2 && (rest.is_empty() || rest.starts_with('.')) {
        let path = parts[..parts.len() - 1]
            .iter()
            .map(|part| rust_legacy_component(part))
            .collect::<Option<Vec<_>>>()?;
        return Some(path.join("::"));
    }
    None
}

/// Demangle the name of an Itanium C++ or legacy Rust symbol.
///
/// Returns the text and the scheme that produced it:
/// - `rust_legacy`: a `_ZN..17h<16 hex>E` path with the hash removed.
/// - `itanium`: an Itanium C++ symbol decoded by
///   [`crate::classes::demangle::itanium_symbol`] (qualified name for entities
///   and functions, full text for special names).
/// - `swift`: a Swift symbol decoded by [`crate::demangle_swift`].
///
/// Rust v0 (`_R`) names are not decoded.
pub fn demangle(name: &str) -> Option<(String, &'static str)> {
    // Swift names (`$s`, `_$s`, `$S`, `_T0`): a partially decoded name
    // keeps its raw form (objc-swift track: see `crate::demangle_swift`).
    if crate::demangle_swift::is_swift_symbol(name) {
        return match crate::demangle_swift::demangle(name) {
            crate::demangle_swift::Demangled::Full(text) => Some((text, "swift")),
            _ => None,
        };
    }
    let body = name.strip_prefix("_Z")?;
    if let Some(path) = rust_legacy_demangle(body) {
        return Some((path, "rust_legacy"));
    }
    let symbol = crate::classes::demangle::itanium_symbol(name)?;
    let text = if symbol.special.is_some() {
        symbol.text
    } else {
        symbol.qualified
    };
    Some((text, "itanium"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strings::{fixtures, import_fixture};

    fn rows(root: &Path, binary_id: &str, view: &str) -> SymbolPage {
        let query = SymbolQuery {
            view: view.parse().unwrap(),
            ..SymbolQuery::default()
        };
        match page(root, binary_id, &query, 0, 64).unwrap() {
            SymbolOutcome::Page(page) => *page,
            SymbolOutcome::Unsupported { message, .. } => panic!("unsupported: {message}"),
        }
    }

    fn named<'a>(page: &'a SymbolPage, table: &str, name: &str) -> &'a SymbolRow {
        page.symbols
            .iter()
            .find(|row| row.table == table && row.name == name)
            .unwrap_or_else(|| panic!("missing {table} {name}: {:#?}", page.symbols))
    }

    /// A thin arm64 Mach-O with two stubs and two symbol pointers, laid out
    /// by hand from `<mach-o/loader.h>` and `<mach-o/nlist.h>`.
    fn indirect_fixture() -> Vec<u8> {
        let mut bytes = vec![0_u8; 0x1000];
        let put32 = |bytes: &mut Vec<u8>, at: usize, value: u32| {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes())
        };
        let put64 = |bytes: &mut Vec<u8>, at: usize, value: u64| {
            bytes[at..at + 8].copy_from_slice(&value.to_le_bytes())
        };
        let name = |bytes: &mut Vec<u8>, at: usize, text: &str| {
            bytes[at..at + text.len()].copy_from_slice(text.as_bytes())
        };
        // mach_header_64: magic, CPU_TYPE_ARM64, MH_EXECUTE, 3 commands.
        put32(&mut bytes, 0, 0xfeed_facf);
        put32(&mut bytes, 4, 0x0100_000c);
        put32(&mut bytes, 12, 2);
        put32(&mut bytes, 16, 3);
        put32(&mut bytes, 20, 232 + 24 + 80);
        // LC_SEGMENT_64 __TEXT with two section_64 headers.
        let segment = 32;
        put32(&mut bytes, segment, 0x19);
        put32(&mut bytes, segment + 4, 232);
        name(&mut bytes, segment + 8, "__TEXT");
        put64(&mut bytes, segment + 24, 0x1_0000_0000);
        put64(&mut bytes, segment + 32, 0x1000);
        put64(&mut bytes, segment + 48, 0x1000);
        put32(&mut bytes, segment + 56, 5);
        put32(&mut bytes, segment + 60, 5);
        put32(&mut bytes, segment + 64, 2);
        // __stubs: S_SYMBOL_STUBS, two 12-byte stubs, indirect entries 0..2.
        let stubs = segment + 72;
        name(&mut bytes, stubs, "__stubs");
        name(&mut bytes, stubs + 16, "__TEXT");
        put64(&mut bytes, stubs + 32, 0x1_0000_0400);
        put64(&mut bytes, stubs + 40, 24);
        put32(&mut bytes, stubs + 48, 0x400);
        put32(&mut bytes, stubs + 64, 0x8000_0408);
        put32(&mut bytes, stubs + 68, 0);
        put32(&mut bytes, stubs + 72, 12);
        // __got: S_NON_LAZY_SYMBOL_POINTERS, two slots, entries 2..4.
        let got = stubs + 80;
        name(&mut bytes, got, "__got");
        name(&mut bytes, got + 16, "__TEXT");
        put64(&mut bytes, got + 32, 0x1_0000_0800);
        put64(&mut bytes, got + 40, 16);
        put32(&mut bytes, got + 48, 0x800);
        put32(&mut bytes, got + 64, 0x6);
        put32(&mut bytes, got + 68, 2);
        // LC_SYMTAB: two nlist_64 at 0x500, strings at 0x600.
        let symtab = segment + 232;
        put32(&mut bytes, symtab, 0x2);
        put32(&mut bytes, symtab + 4, 24);
        put32(&mut bytes, symtab + 8, 0x500);
        put32(&mut bytes, symtab + 12, 2);
        put32(&mut bytes, symtab + 16, 0x600);
        put32(&mut bytes, symtab + 20, 16);
        // LC_DYSYMTAB: four indirect entries at 0x700.
        let dysymtab = symtab + 24;
        put32(&mut bytes, dysymtab, 0xb);
        put32(&mut bytes, dysymtab + 4, 80);
        put32(&mut bytes, dysymtab + 56, 0x700);
        put32(&mut bytes, dysymtab + 60, 4);
        // Symbol 0 `_malloc` (string 1), symbol 1 `_free` (string 9), both
        // undefined external (N_EXT).
        put32(&mut bytes, 0x500, 1);
        bytes[0x504] = 0x01;
        put32(&mut bytes, 0x510, 9);
        bytes[0x514] = 0x01;
        name(&mut bytes, 0x601, "_malloc");
        name(&mut bytes, 0x609, "_free");
        // Stub 0 -> _free, stub 1 -> _malloc, slot 0 local, slot 1 -> _free.
        for (index, value) in [1_u32, 0, 0x8000_0000, 1].into_iter().enumerate() {
            put32(&mut bytes, 0x700 + 4 * index, value);
        }
        bytes
    }

    #[test]
    fn macho_import_joins_bound_section_and_source_probes() {
        // Each pointer names one of 64 duplicate nlist imports. The section
        // containing it comes after 64 unrelated, file-backed sections.
        let original = indirect_fixture();
        let mut bytes = vec![0; 0x4000];
        let section = 32 + 72;
        let shift = 64 * 80;
        bytes[..section].copy_from_slice(&original[..section]);
        bytes[section + shift..368 + shift].copy_from_slice(&original[section..368]);
        let symtab = 32 + 232 + shift;
        let dysymtab = symtab + 24;
        let got = section + shift + 80;
        for (at, value) in [
            (20, 336 + shift as u32),
            (32 + 4, 232 + shift as u32),
            (32 + 32, 0x4000),
            (32 + 48, 0x4000),
            (32 + 64, 66),
            (section + shift + 40, 0), // omit the stubs
            (got + 32, 0x2000),
            (got + 40, 64 * 8),
            (got + 48, 0x2000),
            (got + 68, 0),
            (symtab + 8, 0x3000),
            (symtab + 12, 64),
            (symtab + 16, 0x3400),
            (dysymtab + 56, 0x3500),
            (dysymtab + 60, 64),
        ] {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes[0x3400..0x3410].copy_from_slice(&original[0x600..0x610]);
        for i in 0..64 {
            let at = section + i * 80;
            let offset = 0x1f00 + i as u32;
            let address = 0x1_0000_0000_u64 + u64::from(offset);
            bytes[at + 32..at + 40].copy_from_slice(&address.to_le_bytes());
            bytes[at + 40] = 1;
            bytes[at + 48..at + 52].copy_from_slice(&offset.to_le_bytes());
            bytes[0x3000 + 16 * i..0x3010 + 16 * i].copy_from_slice(&original[0x500..0x510]);
            bytes[0x3500 + 4 * i] = i as u8;
        }
        macho_linkage::JOIN_PROBES.set(0);
        let page = read_bytes(bytes, "imports", MAX_CALL_TABLE_BYTES);
        let linkage = named(&page, "symtab", "_malloc")
            .linkage
            .as_deref()
            .unwrap();
        assert_eq!(linkage.bindings_total, 64);
        assert_eq!(linkage.bindings[0].section.as_deref(), Some("__TEXT,__got"));
        // One source check plus binary search over at most two boundaries
        // per section. A linear scan of either list exceeds this bound.
        let probes = macho_linkage::JOIN_PROBES.get();
        assert!((64..=64 * 10).contains(&probes), "{probes} join probes");
    }

    #[test]
    fn macho_imports_bound_duplicate_sources_and_count_the_first_indirect_entry_once() {
        let mut bytes = indirect_fixture();
        let count = 32 + 232 + 12;
        bytes[count..count + 4].copy_from_slice(&16_u32.to_le_bytes());
        for i in 1..16 {
            bytes.copy_within(0x500..0x510, 0x500 + 16 * i);
        }
        let page = read_bytes(bytes, "imports", MAX_CALL_TABLE_BYTES);
        assert_eq!(page.status, SymbolStatus::Partial);
        assert!(page.warnings.iter().any(|s| s.contains("sources")));
        let row = named(&page, "symtab", "_malloc");
        let linkage = row.linkage.as_deref().unwrap();
        assert_eq!(linkage.sources.len(), 8);
        assert_eq!(linkage.sources[7].index, 7);
        assert!(linkage.issues.contains(&"sources_truncated"));
        assert_eq!(serde_json::to_value(row).unwrap()["sources_total"], 17);
        assert_eq!(linkage.bindings_total, 3);
    }

    #[test]
    fn macho_indirect_entries_do_not_own_symbol_names() {
        // The join uses the nlist index. Even a million references to one
        // long name should only retain plain records in the entry vector.
        assert!(!std::mem::needs_drop::<IndirectEntry>());
    }

    fn indirect_macho32_fixture() -> Vec<u8> {
        let mut bytes = vec![0_u8; 0x800];
        let put = |bytes: &mut [u8], at: usize, value: u32| {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        let segment = 28;
        let stubs = segment + 56;
        let symtab = stubs + 68;
        let dysymtab = symtab + 24;
        let dylib = dysymtab + 80;
        for (at, value) in [
            (0, 0xfeed_face),
            (4, 12),
            (8, 9),
            (12, 2),
            (16, 4),
            (20, 124 + 24 + 80 + 40),
            (24, MH_TWOLEVEL),
            (segment, 1),
            (segment + 4, 124),
            (segment + 24, 0x1000),
            (segment + 28, 0x800),
            (segment + 36, 0x800),
            (segment + 40, 5),
            (segment + 44, 5),
            (segment + 48, 1),
            (stubs + 32, 0x1300),
            (stubs + 36, 36),
            (stubs + 40, 0x300),
            (stubs + 56, 0x8000_0408),
            (stubs + 60, 1),
            (stubs + 64, 12),
            (symtab, 2),
            (symtab + 4, 24),
            (symtab + 8, 0x400),
            (symtab + 12, 3),
            (symtab + 16, 0x500),
            (symtab + 20, 14),
            (dysymtab, 0xb),
            (dysymtab + 4, 80),
            (dysymtab + 24, 1),
            (dysymtab + 28, 2),
            (dysymtab + 56, 0x600),
            (dysymtab + 60, 4),
            (dylib, 0xc),
            (dylib + 4, 40),
            (dylib + 8, 24),
            (0x40c, 1),
            (0x418, 7),
            (0x604, 1),
            (0x608, 0xc000_0000),
            (0x60c, 2),
        ] {
            put(&mut bytes, at, value);
        }
        bytes[segment + 8..segment + 14].copy_from_slice(b"__TEXT");
        bytes[stubs..stubs + 7].copy_from_slice(b"__stubs");
        bytes[stubs + 16..stubs + 22].copy_from_slice(b"__TEXT");
        bytes[dylib + 24..dylib + 24 + 13].copy_from_slice(b"libTest.dylib");
        bytes[0x410] = 0x01;
        bytes[0x413] = 0x01;
        bytes[0x41c] = 0x01;
        bytes[0x41f] = 0x01;
        bytes[0x500..0x50e].copy_from_slice(b"\0_read\0_write\0");
        bytes
    }

    #[test]
    fn macho32_stubs_read_nlist32_imports_from_thin_and_selected_slice() {
        let original = indirect_macho32_fixture();
        let expected = vec![
            IndirectBinding {
                address: 0x1300,
                name: "_read".into(),
                stub: true,
            },
            IndirectBinding {
                address: 0x1318,
                name: "_write".into(),
                stub: true,
            },
        ];
        let mut source = Source::from_bytes(original.clone());
        assert_eq!(
            macho_indirect_bindings_from_source(&mut source, 16).unwrap(),
            Some((expected.clone(), false))
        );

        let scratch = fixtures::Scratch::new("symbols-macho32-stub-slice");
        let mut universal = vec![0; 0x1000];
        for (index, value) in [0xcafe_babe_u32, 1, 12, 9, 0x1000, original.len() as u32, 12]
            .into_iter()
            .enumerate()
        {
            universal[index * 4..index * 4 + 4].copy_from_slice(&value.to_be_bytes());
        }
        universal.extend_from_slice(&original);
        let parent_id = import_fixture(&scratch.0, &universal);
        let parent = open_snapshot(&scratch.0, &parent_id).unwrap();
        let (view, _) =
            crate::macho_slice_view::select(&scratch.0, &parent, &parent_id, 0).unwrap();
        assert_eq!(
            macho_indirect_bindings(&scratch.0, &view.path, 16).unwrap(),
            Some((expected, false))
        );
    }

    #[test]
    fn macho32_stubs_skip_non_import_entries_and_invalid_names() {
        let original = indirect_macho32_fixture();
        for (offset, replacement) in [
            (0x410, 0x0f), // Section-defined, rather than undefined.
            (0x413, 0x02), // Library ordinal outside the load commands.
            (0x414, 0x01), // A common symbol has a nonzero n_value.
            (0x604, 0xff), // Indirect entry outside the nlist table.
            (0x50d, b'x'), // No NUL in the string table for the second name.
        ] {
            let mut bytes = original.clone();
            bytes[offset] = replacement;
            let mut source = Source::from_bytes(bytes);
            let (rows, part) = macho_indirect_bindings_from_source(&mut source, 16)
                .unwrap()
                .unwrap();
            assert!(part);
            assert_eq!(rows.len(), 1);
            assert_eq!(
                rows[0].name,
                if offset == 0x50d { "_read" } else { "_write" }
            );
        }
    }

    #[test]
    fn macho32_stubs_refuse_conflicting_layout_commands() {
        let original = indirect_macho32_fixture();
        let mut conflict = original.clone();
        // The duplicated LC_DYSYMTAB is in the same load-command stream.
        let original_command = &original[176..256];
        conflict[296..376].copy_from_slice(original_command);
        conflict[16..20].copy_from_slice(&5_u32.to_le_bytes());
        conflict[20..24].copy_from_slice(&348_u32.to_le_bytes());
        let mut misplaced = original;
        misplaced[124..128].copy_from_slice(&0x304_u32.to_le_bytes());
        for image in [conflict, misplaced] {
            let mut source = Source::from_bytes(image);
            assert_eq!(
                macho_indirect_bindings_from_source(&mut source, 16).unwrap(),
                Some((Vec::new(), true))
            );
        }
    }

    #[test]
    fn macho_stubs_and_pointers_take_the_indirect_symbol_names() {
        let mut source = Source::from_bytes(indirect_fixture());
        let layout = nav_format::parse(&mut source).unwrap().unwrap();
        let Details::Mach(mach) = &layout.details else {
            panic!("expected Mach-O");
        };
        let (bindings, partial) = macho_bindings_from(&mut source, mach, 16).unwrap();
        assert!(!partial);
        let binding = |address: u64, name: &str, stub: bool| IndirectBinding {
            address,
            name: name.to_owned(),
            stub,
        };
        assert_eq!(
            bindings,
            [
                binding(0x1_0000_0400, "_free", true),
                binding(0x1_0000_040c, "_malloc", true),
                // The first pointer is INDIRECT_SYMBOL_LOCAL: no name.
                binding(0x1_0000_0808, "_free", false),
            ]
        );
        // The bound holds and is reported.
        let mut source = Source::from_bytes(indirect_fixture());
        let (bindings, partial) = macho_bindings_from(&mut source, mach, 1).unwrap();
        assert_eq!(bindings.len(), 1);
        assert!(partial);
    }

    /// The imports view joins each nlist import with the stubs and symbol
    /// pointers the indirect symbol table binds to it; the other views
    /// still list the symbol table alone.
    #[test]
    fn macho_imports_carry_their_stub_and_pointer_slots() {
        let page = read_bytes(indirect_fixture(), "imports", MAX_CALL_TABLE_BYTES);
        assert_eq!(page.status, SymbolStatus::Complete, "{:?}", page.warnings);
        assert_eq!(page.total, 2);
        let indirect = page
            .tables
            .iter()
            .find(|table| table.table == "indirect_symbols")
            .unwrap();
        assert_eq!(
            (indirect.state, indirect.entries, indirect.file_offset),
            ("present", 4, Some(0x700))
        );
        let slots = |name: &str| {
            let row = named(&page, "symtab", name);
            let linkage = row.linkage.as_deref().unwrap();
            let tables: Vec<_> = linkage.sources.iter().map(|s| s.table).collect();
            assert_eq!(tables, ["symtab", "indirect_symbols"], "{name}");
            linkage
                .bindings
                .iter()
                .map(|b| (b.address, b.kind, b.section.clone().unwrap()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            slots("_free"),
            [
                (0x1_0000_0400, "stub", "__TEXT,__stubs".to_owned()),
                (
                    0x1_0000_0808,
                    "non_lazy_symbol_pointer",
                    "__TEXT,__got".to_owned()
                ),
            ]
        );
        assert_eq!(
            slots("_malloc"),
            [(0x1_0000_040c, "stub", "__TEXT,__stubs".to_owned())]
        );
        // `_free` is named by indirect entry 0, at the table's start.
        let free = named(&page, "symtab", "_free").linkage.as_deref().unwrap();
        assert_eq!(free.sources[1].index, 0);
        assert_eq!(free.sources[1].entry_file_offset, Some(0x700));
        assert!(
            page.not_read
                .iter()
                .all(|text| !text.contains("indirect symbol table:"))
        );

        let all = read_bytes(indirect_fixture(), "all", MAX_CALL_TABLE_BYTES);
        assert!(all.symbols.iter().all(|row| row.linkage.is_none()));
        assert!(
            all.not_read
                .iter()
                .any(|text| text.contains("view imports"))
        );
    }

    /// A dylib linked by ld64.lld with chained fixups
    /// (`tests/fixtures/macho_fixups/README.md`). `dyld_info -imports
    /// -exports` lists `_puts` from the flat namespace and the exports
    /// `_call` 0x470, `_msg` 0x8008 and `_table` 0x8000; `nm -m` agrees.
    #[test]
    fn real_chained_dylib_matches_dyld_info() {
        let bytes =
            include_bytes!("../tests/fixtures/macho_fixups/lld-arm64-chained.dylib").to_vec();
        let imports = read_bytes(bytes.clone(), "imports", MAX_CALL_TABLE_BYTES);
        assert_eq!(
            imports.status,
            SymbolStatus::Complete,
            "{:?}",
            imports.warnings
        );
        assert_eq!(imports.total, 1);
        let puts = &imports.symbols[0];
        assert_eq!(puts.name, "_puts");
        let linkage = puts.linkage.as_deref().unwrap();
        let chained = linkage
            .sources
            .iter()
            .find(|source| source.table == "chained_fixups")
            .unwrap();
        assert_eq!(chained.library.as_deref(), Some("(dynamic lookup)"));
        assert_eq!(chained.library_ordinal, Some(-2));
        // `otool -Iv`: the stub at 0x4ac and the GOT slot at 0x4000 name
        // `_puts`; llvm-objdump --dyld-info: __DATA_CONST __got 0x4000 bind.
        let slots: Vec<_> = linkage
            .bindings
            .iter()
            .map(|b| (b.address, b.kind, b.section.as_deref(), b.tables.clone()))
            .collect();
        assert_eq!(
            slots,
            [
                (
                    0x4ac,
                    "stub",
                    Some("__TEXT,__stubs"),
                    vec!["indirect_symbols"]
                ),
                (
                    0x4000,
                    "non_lazy_symbol_pointer",
                    Some("__DATA_CONST,__got"),
                    vec!["chained_fixups", "indirect_symbols"]
                ),
            ]
        );

        let exports = read_bytes(bytes, "exports", MAX_CALL_TABLE_BYTES);
        assert_eq!(
            exports.status,
            SymbolStatus::Complete,
            "{:?}",
            exports.warnings
        );
        let mut rows: Vec<_> = exports
            .symbols
            .iter()
            .map(|row| {
                let tables: Vec<_> = row
                    .linkage
                    .as_deref()
                    .unwrap()
                    .sources
                    .iter()
                    .map(|source| source.table)
                    .collect();
                (row.name.as_str(), row.address, tables)
            })
            .collect();
        rows.sort();
        let both = vec!["symtab", "export_trie"];
        assert_eq!(
            rows,
            [
                ("_call", Some(0x470), both.clone()),
                ("_msg", Some(0x8008), both.clone()),
                ("_table", Some(0x8000), both),
            ]
        );
    }

    /// Through a slice view of a universal file, trie and indirect entry
    /// offsets index the universal parent like the nlist offsets.
    #[test]
    fn macho_slice_exports_use_parent_file_offsets() {
        let scratch = fixtures::Scratch::new("symbols-macho-slice-linkage");
        let bytes = include_bytes!("../tests/fixtures/universal/x1-universal.macho");
        let fat = import_fixture(&scratch.0, bytes);
        let parent = open_snapshot(&scratch.0, &fat).unwrap();
        // Slice 1 (arm64e) starts at 0x4000 of the universal file.
        let (view, _) = crate::macho_slice_view::select(&scratch.0, &parent, &fat, 1).unwrap();
        let exports = rows(&scratch.0, &view.binary_id, "exports");
        assert_eq!(exports.file_offset_base, "universal_parent");
        assert_eq!(
            exports.status,
            SymbolStatus::Complete,
            "{:?}",
            exports.warnings
        );
        // dyld_info -exports lists five names for this slice.
        assert_eq!(exports.total, 5);
        let counter = named(&exports, "symtab", "_counter");
        assert_eq!(counter.address, Some(0x1_0000_4000));
        let trie = &counter.linkage.as_deref().unwrap().sources[1];
        assert_eq!(trie.table, "export_trie");
        assert_eq!(trie.address, Some(0x1_0000_4000));
        let summary = exports
            .tables
            .iter()
            .find(|table| table.table == "export_trie")
            .unwrap();
        let trie_at = summary.file_offset.unwrap();
        assert!(trie_at > 0x4000 && trie_at < 0x4000 + 16912, "{trie_at:#x}");
        let entry = trie.entry_file_offset.unwrap();
        assert!(entry > trie_at && entry < trie_at + 0x100, "{entry:#x}");
        // The terminal at that offset holds the export's flags and offset.
        assert_eq!(&bytes[entry as usize..entry as usize + 2], &[4, 0]);

        // The section table of the view: file offsets index the parent.
        let table = macho_sections(
            &scratch.0,
            &open_snapshot(&scratch.0, &view.binary_id).unwrap(),
        )
        .unwrap()
        .unwrap();
        let text = &table.sections[0];
        assert_eq!(
            (text.segment.as_str(), text.name.as_str()),
            ("__TEXT", "__text")
        );
        assert_eq!((text.kind, text.instructions), ("regular", true));
        assert_eq!(
            text.file_offset,
            Some(0x4000 + (text.address - 0x1_0000_0000))
        );
        assert_eq!(table.total, table.sections.len());
        // A universal parent has no one section table.
        assert!(macho_sections(&scratch.0, &parent).unwrap().is_none());
    }

    #[test]
    fn hostile_indirect_tables_stay_bounded() {
        let mut bytes = indirect_fixture();
        // A stub section claiming 2^60 bytes and an indirect index past the
        // table: the walk stops at the table's end.
        bytes[32 + 72 + 40..32 + 72 + 48].copy_from_slice(&(1_u64 << 60).to_le_bytes());
        bytes[0x700..0x704].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut source = Source::from_bytes(bytes);
        let layout = nav_format::parse(&mut source).unwrap().unwrap();
        let Details::Mach(mach) = &layout.details else {
            panic!("expected Mach-O");
        };
        let (bindings, partial) = macho_bindings_from(&mut source, mach, 1_000_000).unwrap();
        assert!(partial);
        assert!(bindings.len() <= 4);
    }

    #[test]
    fn many_sections_over_one_indirect_table_are_walked_once_or_twice() {
        // One segment with 4,000 pointer sections that all start at indirect
        // entry 0 and each claim all four entries, every entry
        // INDIRECT_SYMBOL_LOCAL: without a walk budget the work is
        // sections * entries; with it, at most twice the table.
        const SECTIONS: usize = 4_000;
        let commands = 72 + SECTIONS * 80 + 24 + 80;
        let tables = 32 + commands;
        let mut bytes = vec![0_u8; tables + 0x100];
        let put32 = |bytes: &mut Vec<u8>, at: usize, value: u32| {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes())
        };
        let put64 = |bytes: &mut Vec<u8>, at: usize, value: u64| {
            bytes[at..at + 8].copy_from_slice(&value.to_le_bytes())
        };
        put32(&mut bytes, 0, 0xfeed_facf);
        put32(&mut bytes, 4, 0x0100_000c);
        put32(&mut bytes, 12, 2);
        put32(&mut bytes, 16, 3);
        put32(&mut bytes, 20, commands as u32);
        let segment = 32;
        put32(&mut bytes, segment, 0x19);
        put32(&mut bytes, segment + 4, (72 + SECTIONS * 80) as u32);
        bytes[segment + 8..segment + 14].copy_from_slice(b"__DATA");
        put64(&mut bytes, segment + 24, 0x1_0000_0000);
        put64(&mut bytes, segment + 32, 0x1000);
        put32(&mut bytes, segment + 64, SECTIONS as u32);
        for index in 0..SECTIONS {
            let section = segment + 72 + index * 80;
            put64(&mut bytes, section + 32, 0x1_0000_0000 + 32 * index as u64);
            put64(&mut bytes, section + 40, 32);
            put32(&mut bytes, section + 64, 0x6);
        }
        let symtab = segment + 72 + SECTIONS * 80;
        put32(&mut bytes, symtab, 0x2);
        put32(&mut bytes, symtab + 4, 24);
        put32(&mut bytes, symtab + 8, tables as u32);
        put32(&mut bytes, symtab + 12, 1);
        put32(&mut bytes, symtab + 16, (tables + 0x20) as u32);
        put32(&mut bytes, symtab + 20, 8);
        let dysymtab = symtab + 24;
        put32(&mut bytes, dysymtab, 0xb);
        put32(&mut bytes, dysymtab + 4, 80);
        put32(&mut bytes, dysymtab + 56, (tables + 0x40) as u32);
        put32(&mut bytes, dysymtab + 60, 4);
        for index in 0..4 {
            put32(&mut bytes, tables + 0x40 + 4 * index, 0x8000_0000);
        }
        let mut source = Source::from_bytes(bytes);
        let layout = nav_format::parse(&mut source).unwrap().unwrap();
        let Details::Mach(mach) = &layout.details else {
            panic!("expected Mach-O");
        };
        let (bindings, partial) = macho_bindings_from(&mut source, mach, 1_000_000).unwrap();
        assert!(bindings.is_empty());
        // The budget (2 * 4 entries) ran out long before 4,000 sections.
        assert!(partial);
    }

    #[test]
    fn demangles_legacy_rust_and_plain_itanium_names() {
        // Legacy Rust mangling: Itanium nested name ending in a 17 byte hash.
        assert_eq!(
            demangle(fixtures::RUST_LEGACY_SYMBOL),
            Some(("core::fmt::write".to_owned(), "rust_legacy"))
        );
        assert_eq!(
            demangle("_ZN36_$LT$T$u20$as$u20$core..any..Any$GT$7type_id17h0123456789abcdefE"),
            Some(("<T as core::any::Any>::type_id".to_owned(), "rust_legacy"))
        );
        // Itanium C++ ABI 5.1.2: nested-name is N <prefix> <unqualified-name> E.
        assert_eq!(
            demangle("_ZN3foo3barE"),
            Some(("foo::bar".to_owned(), "itanium"))
        );
        assert_eq!(
            demangle("_ZN3foo3barEv"),
            Some(("foo::bar".to_owned(), "itanium"))
        );
        assert_eq!(
            demangle("_ZNK3foo3barEv"),
            Some(("foo::bar".to_owned(), "itanium"))
        );
        assert_eq!(demangle("_Z3bazi"), Some(("baz".to_owned(), "itanium")));
        // C1 is the complete object constructor, D1 the complete destructor.
        assert_eq!(
            demangle("_ZN3FooC1Ev"),
            Some(("Foo::Foo".to_owned(), "itanium"))
        );
        assert_eq!(
            demangle("_ZN3FooD1Ev"),
            Some(("Foo::~Foo".to_owned(), "itanium"))
        );
        // Substitutions, templates, operators, internal linkage, and special names.
        assert_eq!(
            demangle("_ZSt4cout"),
            Some(("std::cout".to_owned(), "itanium"))
        );
        assert_eq!(
            demangle("_ZN3fooIiE3barEv"),
            Some(("foo<int>::bar".to_owned(), "itanium"))
        );
        assert_eq!(
            demangle("_ZN3fooplERKS_"),
            Some(("foo::operator+".to_owned(), "itanium"))
        );
        assert_eq!(
            demangle("_ZL12sUpdaterName"),
            Some(("sUpdaterName".to_owned(), "itanium"))
        );
        assert_eq!(
            demangle("_ZTV6Widget"),
            Some(("vtable for Widget".to_owned(), "itanium"))
        );
        // Not decoded: C names, Rust v0, Mach-O double-underscore prefix without stripping, malformed.
        for name in [
            "main",
            "__ZN3foo3barE",
            "_RNvCs1234_7mycrate3foo",
            "_ZN",
            "_ZN3fo",
            "_Z0",
        ] {
            assert_eq!(demangle(name), None, "{name}");
        }
    }

    #[test]
    fn elf_tables_report_entry_offsets_roles_and_import_slots() {
        let scratch = fixtures::Scratch::new("symbols-elf");
        let binary_id = import_fixture(&scratch.0, &fixtures::elf64());
        let all = rows(&scratch.0, &binary_id, "all");
        assert_eq!(all.status, SymbolStatus::Complete);
        assert_eq!(all.format, "elf");
        // Three named entries in each table. The null entries are skipped.
        assert_eq!(all.total, 6);
        let tables: Vec<_> = all
            .tables
            .iter()
            .map(|table| (table.table, table.state, table.entries, table.file_offset))
            .collect();
        assert_eq!(
            tables,
            [
                ("symtab", "present", 4, Some(0x300)),
                ("dynsym", "present", 4, Some(0x3c0)),
            ]
        );

        // Elf64_Sym is 24 bytes, so entry 2 of .symtab at 0x300 is at 0x330.
        let main = named(&all, "symtab", "main");
        assert_eq!((main.index, main.entry_file_offset), (2, 0x330));
        assert_eq!(main.address, Some(0x400100));
        assert_eq!(main.size, Some(8));
        assert_eq!((main.kind, main.binding), ("function", "global"));
        assert_eq!(main.section.as_deref(), Some(".text"));
        assert_eq!(main.role, SymbolRole::Defined);
        // .strtab is at 0x360 and "main" is at string offset 8.
        assert_eq!(main.name_file_offset, Some(0x368));
        let helper = named(&all, "symtab", "helper");
        assert_eq!((helper.index, helper.entry_file_offset), (1, 0x318));
        assert_eq!(helper.role, SymbolRole::Local);
        let rust = named(&all, "symtab", fixtures::RUST_LEGACY_SYMBOL);
        assert_eq!(rust.demangled.as_deref(), Some("core::fmt::write"));
        assert_eq!(rust.demangle_scheme, Some("rust_legacy"));

        let imports = rows(&scratch.0, &binary_id, "imports");
        assert_eq!(imports.total, 1);
        let puts = &imports.symbols[0];
        assert_eq!((puts.table, puts.name.as_str()), ("dynsym", "puts"));
        // Entry 1 of .dynsym at 0x3c0.
        assert_eq!((puts.index, puts.entry_file_offset), (1, 0x3d8));
        assert_eq!(puts.address, None);
        assert_eq!(puts.role, SymbolRole::Import);
        // .rela.plt at 0x460 holds one R_X86_64_JUMP_SLOT (7) for 0x700290.
        assert_eq!(puts.slots.len(), 1);
        assert_eq!(puts.slots[0].address, 0x700290);
        assert_eq!(puts.slots[0].relocation_file_offset, 0x460);
        assert_eq!(puts.slots[0].relocation_type, 7);
        assert_eq!(puts.slots[0].relocation_section, ".rela.plt");

        let exports = rows(&scratch.0, &binary_id, "exports");
        let names: Vec<_> = exports
            .symbols
            .iter()
            .map(|row| row.name.as_str())
            .collect();
        assert_eq!(names, ["exported_fn", "_ZN3foo3barE"]);
        let exported = &exports.symbols[0];
        assert_eq!(exported.entry_file_offset, 0x3f0);
        assert_eq!(exported.address, Some(0x400110));
        assert_eq!(exported.role, SymbolRole::Export);
        let weak = &exports.symbols[1];
        assert_eq!((weak.kind, weak.binding), ("object", "weak"));
        assert_eq!(weak.section.as_deref(), Some(".rodata"));
        assert_eq!(weak.demangled.as_deref(), Some("foo::bar"));
        assert_eq!(weak.demangle_scheme, Some("itanium"));

        assert_eq!(rows(&scratch.0, &binary_id, "static").total, 3);
        assert_eq!(rows(&scratch.0, &binary_id, "dynamic").total, 3);
    }

    #[test]
    fn symbol_pages_filter_by_raw_and_demangled_names() {
        let scratch = fixtures::Scratch::new("symbols-pages");
        let binary_id = import_fixture(&scratch.0, &fixtures::elf64());
        let read = |query: &SymbolQuery, offset, limit| match page(
            &scratch.0, &binary_id, query, offset, limit,
        )
        .unwrap()
        {
            SymbolOutcome::Page(page) => *page,
            SymbolOutcome::Unsupported { .. } => panic!("unsupported"),
        };
        let all = SymbolQuery::default();
        let mut seen = Vec::new();
        let mut offset = Some(0);
        while let Some(at) = offset {
            let page = read(&all, at, 4);
            assert_eq!(page.total, 6);
            seen.extend(page.symbols.iter().map(|row| (row.table, row.index)));
            offset = page.next_offset;
        }
        assert_eq!(
            seen,
            [
                ("symtab", 1),
                ("symtab", 2),
                ("symtab", 3),
                ("dynsym", 1),
                ("dynsym", 2),
                ("dynsym", 3)
            ]
        );
        // A demangled name is searchable even though the raw name differs.
        let demangled = read(
            &SymbolQuery {
                name_contains: Some("fmt::write".to_owned()),
                ..SymbolQuery::default()
            },
            0,
            8,
        );
        assert_eq!(demangled.total, 1);
        let folded = SymbolQuery {
            name_contains: Some("EXPORTED".to_owned()),
            ..SymbolQuery::default()
        };
        assert_eq!(read(&folded, 0, 8).total, 0);
        assert_eq!(
            read(
                &SymbolQuery {
                    ignore_case: true,
                    ..folded
                },
                0,
                8
            )
            .total,
            1
        );
        let bad = |offset, limit| page(&scratch.0, &binary_id, &all, offset, limit).is_err();
        assert!(bad(0, 0));
        assert!(bad(0, MAX_SYMBOL_PAGE + 1));
        assert!(bad(7, 1));
    }

    #[test]
    fn macho_symbols_report_nlist_offsets_libraries_and_slice_coordinates() {
        let scratch = fixtures::Scratch::new("symbols-macho");
        let binary_id = import_fixture(&scratch.0, &fixtures::macho64());
        let all = rows(&scratch.0, &binary_id, "all");
        assert_eq!(all.format, "macho");
        assert_eq!(all.total, 3);
        assert_eq!(all.tables[0].file_offset, Some(0x400));
        assert_eq!(all.tables[0].entries, 3);
        assert_eq!(
            (all.tables[1].table, all.tables[1].entries),
            ("dysymtab", 2)
        );

        // nlist_64 is 16 bytes: entries at 0x400, 0x410, 0x420.
        let local = named(&all, "symtab", "_local_helper");
        assert_eq!((local.index, local.entry_file_offset), (0, 0x400));
        assert_eq!(local.address, Some(0x1_0000_0308));
        assert_eq!(local.role, SymbolRole::Local);
        assert_eq!(local.section.as_deref(), Some("__TEXT,__text"));

        let exports = rows(&scratch.0, &binary_id, "exports");
        assert_eq!(exports.total, 1);
        let main = &exports.symbols[0];
        assert_eq!(main.name, "_main");
        assert_eq!((main.index, main.entry_file_offset), (1, 0x410));
        assert_eq!(main.address, Some(0x1_0000_0300));
        assert_eq!((main.kind, main.binding), ("section_defined", "global"));
        // The string table is at 0x440 and "_main" is at string offset 15.
        assert_eq!(main.name_file_offset, Some(0x44f));

        let imports = rows(&scratch.0, &binary_id, "imports");
        assert_eq!(imports.total, 1);
        let puts = &imports.symbols[0];
        assert_eq!(puts.name, "_puts");
        assert_eq!((puts.index, puts.entry_file_offset), (2, 0x420));
        assert_eq!(puts.address, None);
        assert_eq!(puts.library_ordinal, Some(1));
        assert_eq!(puts.library.as_deref(), Some(fixtures::MACHO_LIBRARY));

        let dynamic = rows(&scratch.0, &binary_id, "dynamic");
        let names: Vec<_> = dynamic
            .symbols
            .iter()
            .map(|row| row.name.as_str())
            .collect();
        assert_eq!(names, ["_main", "_puts"]);

        // In a slice view the entry offsets index the universal parent.
        let fat = import_fixture(&scratch.0, &fixtures::fat_macho());
        let SymbolOutcome::Unsupported { message, .. } =
            page(&scratch.0, &fat, &SymbolQuery::default(), 0, 8).unwrap()
        else {
            panic!("universal Mach-O must be unsupported");
        };
        assert!(message.contains("select_macho_slice"));
        let parent = open_snapshot(&scratch.0, &fat).unwrap();
        let (view, _) = crate::macho_slice_view::select(&scratch.0, &parent, &fat, 0).unwrap();
        let sliced = rows(&scratch.0, &view.binary_id, "exports");
        assert_eq!(sliced.file_offset_base, "universal_parent");
        assert_eq!(sliced.symbols[0].entry_file_offset, 0x1410);
        assert_eq!(sliced.symbols[0].address, Some(0x1_0000_0300));
    }

    #[test]
    fn pe_and_non_images_are_explicitly_unsupported() {
        let scratch = fixtures::Scratch::new("symbols-unsupported");
        let pe = import_fixture(&scratch.0, &fixtures::pe64());
        let SymbolOutcome::Unsupported {
            status, message, ..
        } = page(&scratch.0, &pe, &SymbolQuery::default(), 0, 8).unwrap()
        else {
            panic!("PE must point at the PE tools");
        };
        assert_eq!(status, "unsupported");
        assert!(message.contains("read_pe_imports"));
        let text = import_fixture(&scratch.0, b"not an image at all");
        assert!(matches!(
            page(&scratch.0, &text, &SymbolQuery::default(), 0, 8).unwrap(),
            SymbolOutcome::Unsupported { .. }
        ));
    }

    /// Read a page straight from image bytes, without a store.
    fn read_bytes(bytes: Vec<u8>, view: &str, budget: u64) -> SymbolPage {
        let mut source = Source::from_bytes(bytes);
        let query = SymbolQuery {
            view: view.parse().unwrap(),
            ..SymbolQuery::default()
        };
        let id = "0".repeat(64);
        match page_from_source(&mut source, ViewOrigin::Binary, &id, &query, 0, 64, budget).unwrap()
        {
            SymbolOutcome::Page(page) => *page,
            SymbolOutcome::Unsupported { message, .. } => panic!("unsupported: {message}"),
        }
    }

    #[test]
    fn elf32_tables_use_the_16_byte_symbol_and_8_byte_rel_layouts() {
        let all = read_bytes(fixtures::elf32(), "all", MAX_CALL_TABLE_BYTES);
        assert_eq!(all.status, SymbolStatus::Complete);
        assert_eq!(all.architecture, "i386");
        assert_eq!(all.address_kind, "virtual_address");
        let tables: Vec<_> = all
            .tables
            .iter()
            .map(|table| {
                (
                    table.table,
                    table.entries,
                    table.file_offset,
                    table.entry_size,
                )
            })
            .collect();
        assert_eq!(
            tables,
            [
                ("symtab", 2, Some(0x140), Some(16)),
                ("dynsym", 2, Some(0x170), Some(16)),
            ]
        );
        assert_eq!(all.total, 2);
        // Elf32_Sym is 16 bytes, so entry 1 of .symtab at 0x140 is at 0x150.
        let start = named(&all, "symtab", "start");
        assert_eq!((start.index, start.entry_file_offset), (1, 0x150));
        assert_eq!(start.address, Some(0x0804_8100));
        assert_eq!(start.size, Some(1));
        assert_eq!((start.kind, start.binding), ("function", "global"));
        assert_eq!(start.section.as_deref(), Some(".text"));
        // .strtab is at 0x160 and "start" is at string offset 1.
        assert_eq!(start.name_file_offset, Some(0x161));

        let imports = read_bytes(fixtures::elf32(), "imports", MAX_CALL_TABLE_BYTES);
        assert_eq!(imports.total, 1);
        let write = &imports.symbols[0];
        assert_eq!((write.table, write.name.as_str()), ("dynsym", "write"));
        assert_eq!((write.index, write.entry_file_offset), (1, 0x180));
        assert_eq!(write.address, None);
        // .rel.plt at 0x1a0 holds one 8 byte Elf32_Rel: R_386_JMP_SLOT (7).
        assert_eq!(write.slots.len(), 1);
        assert_eq!(write.slots[0].address, 0x0804_a000);
        assert_eq!(write.slots[0].relocation_file_offset, 0x1a0);
        assert_eq!(write.slots[0].relocation_type, 7);
        assert_eq!(write.slots[0].relocation_section, ".rel.plt");
    }

    #[test]
    fn relocatable_object_values_are_section_offsets_and_common_has_no_address() {
        let page = read_bytes(fixtures::elf64_relocatable(), "all", MAX_CALL_TABLE_BYTES);
        assert_eq!(page.status, SymbolStatus::Complete);
        assert_eq!(page.address_kind, "section_offset");
        assert!(
            page.warnings
                .iter()
                .any(|warning| warning.contains("offsets into")),
            "{:?}",
            page.warnings
        );
        // `in_b` is 4 bytes into .rodata.b. That is not a virtual address.
        let in_b = named(&page, "symtab", "in_b");
        assert_eq!(in_b.address, Some(4));
        assert_eq!(in_b.section.as_deref(), Some(".rodata.b"));
        // st_value of a common symbol is its alignment (8), not a location.
        let shared = named(&page, "symtab", "shared");
        assert_eq!(shared.address, None);
        assert_eq!(shared.size, Some(16));
        assert_eq!(shared.section.as_deref(), Some("SHN_COMMON"));

        let linked = read_bytes(fixtures::elf64(), "all", MAX_CALL_TABLE_BYTES);
        assert_eq!(linked.address_kind, "virtual_address");
    }

    #[test]
    fn missing_or_damaged_section_headers_are_partial_not_an_empty_table() {
        // One load segment and no section header table.
        let bare = read_bytes(fixtures::elf64_code(&[0xc3]), "all", MAX_CALL_TABLE_BYTES);
        assert_eq!(bare.status, SymbolStatus::Partial);
        assert_eq!(bare.total, 0);
        assert!(
            bare.warnings
                .iter()
                .any(|warning| warning.contains("no section headers")),
            "{:?}",
            bare.warnings
        );

        // Cut the file inside the section header table: headers 8 to 10
        // (.dynstr, .rela.plt, .shstrtab) are gone, the symbol tables remain.
        let mut cut = fixtures::elf64();
        cut.truncate(0x500 + 8 * 64);
        let cut = read_bytes(cut, "all", MAX_CALL_TABLE_BYTES);
        assert_eq!(cut.status, SymbolStatus::Partial);
        assert!(
            cut.warnings
                .iter()
                .any(|warning| warning.contains("section header 8 is unreadable")),
            "{:?}",
            cut.warnings
        );
        // .symtab and its .strtab are intact. .dynsym lost its string table.
        assert_eq!(cut.total, 6);
        assert_eq!(named(&cut, "symtab", "main").address, Some(0x400100));
        assert!(
            cut.symbols
                .iter()
                .filter(|row| row.table == "dynsym")
                .all(|row| row.name.is_empty())
        );
    }

    /// ELF with `tables` SHT_SYMTAB sections that all name one two-entry
    /// table, one `.dynsym` with an undefined `puts`, and `relocations`
    /// SHT_RELA sections that each hold one JUMP_SLOT for it.
    fn repeated_tables(tables: usize, relocations: usize) -> Vec<u8> {
        use fixtures::Section;
        let mut symbols = vec![0_u8; 24];
        symbols.extend_from_slice(&fixtures::elf64_symbol(1, 0x12, 0, 0, 0)); // UND puts
        let mut rela = Vec::new();
        rela.extend_from_slice(&0x700290_u64.to_le_bytes());
        rela.extend_from_slice(&((1_u64 << 32) | 7).to_le_bytes());
        rela.extend_from_slice(&0_u64.to_le_bytes());
        let table = |kind, link| Section {
            kind,
            offset: 0x100,
            size: 48,
            link,
            info: 1,
            entry_size: 24,
            ..Section::default()
        };
        let mut sections = vec![
            Section::default(),
            Section {
                kind: 3, // SHT_STRTAB
                offset: 0x180,
                size: 6,
                ..Section::default()
            },
            table(11, 1), // .dynsym is section 2
        ];
        sections.extend(std::iter::repeat_n(table(2, 1), tables));
        sections.extend(std::iter::repeat_n(
            Section {
                kind: 4, // SHT_RELA
                offset: 0x140,
                size: 24,
                link: 2,
                entry_size: 24,
                ..Section::default()
            },
            relocations,
        ));
        fixtures::elf64_custom(
            2,
            0x200,
            &[(0x100, &symbols), (0x140, &rela), (0x180, b"\0puts\0")],
            &sections,
            0,
        )
    }

    #[test]
    fn repeated_tables_relocation_sections_and_table_bytes_are_bounded() {
        // Six symbol tables over the same bytes: four are read, and the
        // page says so instead of listing the range six times.
        let many = read_bytes(repeated_tables(6, 0), "static", MAX_CALL_TABLE_BYTES);
        assert_eq!(many.status, SymbolStatus::Partial);
        assert_eq!(many.total, MAX_TABLES_PER_KIND);
        assert_eq!(
            many.tables
                .iter()
                .filter(|table| table.table == "symtab")
                .count(),
            MAX_TABLES_PER_KIND
        );
        assert!(
            many.warnings
                .iter()
                .any(|warning| warning.contains("6 symtab sections exist")),
            "{:?}",
            many.warnings
        );
        let one = read_bytes(repeated_tables(1, 2), "all", MAX_CALL_TABLE_BYTES);
        assert_eq!(one.status, SymbolStatus::Complete);

        // Twenty relocation sections name .dynsym: sixteen are searched.
        let slots = read_bytes(repeated_tables(1, 20), "imports", MAX_CALL_TABLE_BYTES);
        assert_eq!(slots.status, SymbolStatus::Partial);
        assert_eq!(slots.total, 1);
        assert_eq!(slots.symbols[0].slots.len(), MAX_SLOTS_PER_SYMBOL);
        assert!(slots.symbols[0].slots_truncated);
        assert!(
            slots
                .warnings
                .iter()
                .any(|warning| warning.contains("more than 16 relocation sections")),
            "{:?}",
            slots.warnings
        );

        // A call may read 100 table bytes: the 96 byte .symtab fits, its
        // string table and everything after it do not.
        let starved = read_bytes(fixtures::elf64(), "all", 100);
        assert_eq!(starved.status, SymbolStatus::Partial);
        assert!(
            starved
                .warnings
                .iter()
                .any(|warning| warning.contains("reached its bound on table bytes")),
            "{:?}",
            starved.warnings
        );
        assert_eq!(starved.total, 3);
        assert!(starved.symbols.iter().all(|row| row.name.is_empty()));
        let states: Vec<_> = starved
            .tables
            .iter()
            .map(|table| (table.table, table.state))
            .collect();
        assert_eq!(states, [("symtab", "present"), ("dynsym", "unreadable")]);
        // Every skipped table shares one warning.
        assert_eq!(starved.warnings.len(), 1, "{:?}", starved.warnings);
    }

    #[test]
    fn itanium_template_and_tagged_names_are_demangled() {
        assert_eq!(
            demangle("_Z3fooIiEvT_"),
            Some(("foo<int>".to_owned(), "itanium"))
        );
        assert_eq!(
            demangle("_Z3fooB5cxx11v"),
            Some(("foo[abi:cxx11]".to_owned(), "itanium"))
        );
        assert_eq!(demangle("_Z3foov"), Some(("foo".to_owned(), "itanium")));
    }

    #[test]
    fn macho_prebound_indirect_and_object_file_entries_are_classified() {
        let mut bytes = fixtures::macho64();
        bytes[0x404] = 0x0b; // nlist 0: N_INDR | N_EXT
        bytes[0x424] = 0x0d; // nlist 2: N_PBUD | N_EXT
        // An object file leaves the segment command unnamed. The section
        // headers still carry "__TEXT" in their own segname field.
        bytes[0x28..0x38].fill(0);
        let page = read_bytes(bytes, "all", MAX_CALL_TABLE_BYTES);
        let alias = named(&page, "symtab", "_local_helper");
        assert_eq!(alias.kind, "indirect");
        // n_value of an indirect symbol is a string table index.
        assert_eq!(alias.address, None);
        let prebound = named(&page, "symtab", "_puts");
        assert_eq!(prebound.kind, "prebound_undefined");
        assert_eq!(prebound.role, SymbolRole::Import);
        assert_eq!(prebound.address, None);
        assert_eq!(prebound.library.as_deref(), Some(fixtures::MACHO_LIBRARY));
        let main = named(&page, "symtab", "_main");
        assert_eq!(main.section.as_deref(), Some("__TEXT,__text"));
    }

    /// (name, address) of every named symbol the `object` crate reports.
    fn object_symbols<'a, S: object::ObjectSymbol<'a>>(
        symbols: impl Iterator<Item = S>,
    ) -> Vec<(String, u64)> {
        symbols
            .filter(|symbol| !symbol.name().unwrap_or("").is_empty())
            .map(|symbol| (symbol.name().unwrap().to_owned(), symbol.address()))
            .collect()
    }

    fn our_symbols(page: &SymbolPage, table: &str) -> Vec<(String, u64)> {
        page.symbols
            .iter()
            .filter(|row| row.table == table && !row.name.is_empty())
            .map(|row| (row.name.clone(), row.address.unwrap_or(0)))
            .collect()
    }

    /// The fixtures and this module's readers were written together. The
    /// `object` crate is an independent reader of the same formats, so
    /// agreement with it shows both follow the specifications.
    #[test]
    fn layouts_and_symbols_agree_with_the_object_crate() {
        use object::{Object, ObjectSection};

        let mut images = vec![
            ("elf64", fixtures::elf64()),
            ("elf32", fixtures::elf32()),
            ("pe64", fixtures::pe64()),
            ("macho64", fixtures::macho64()),
        ];
        // A real image when the host has one.
        if let Ok(bytes) = std::fs::read(r"C:\Windows\System32\notepad.exe") {
            images.push(("notepad.exe", bytes));
        }
        for (label, bytes) in images {
            let file = object::File::parse(&*bytes).unwrap_or_else(|e| panic!("{label}: {e}"));
            let layout = nav_format::parse(&mut Source::from_bytes(bytes.clone()))
                .unwrap()
                .unwrap_or_else(|| panic!("{label}: not an image"));
            let mut compared = 0;
            for section in file.sections() {
                let Some((offset, size)) = section.file_range() else {
                    continue;
                };
                let name = section.name().unwrap_or("");
                if size == 0 || offset == 0 || name.is_empty() {
                    continue;
                }
                let ours = layout
                    .sections
                    .iter()
                    .find(|region| region.name == name && region.file_offset == offset)
                    .unwrap_or_else(|| panic!("{label}: no region for {name} at {offset:#x}"));
                assert_eq!(ours.file_size, size, "{label} {name}");
                if let Some(address) = ours.address {
                    assert_eq!(address, section.address(), "{label} {name}");
                }
                compared += 1;
            }
            assert!(compared >= 2, "{label}: compared {compared} sections");

            if label == "pe64" || label == "notepad.exe" {
                continue; // PE symbols are served by the PE import and export tools.
            }
            let page = read_bytes(bytes.clone(), "all", MAX_CALL_TABLE_BYTES);
            assert_eq!(
                our_symbols(&page, "symtab"),
                object_symbols(file.symbols()),
                "{label} symtab"
            );
            if file.format() == object::BinaryFormat::Elf {
                assert_eq!(
                    our_symbols(&page, "dynsym"),
                    object_symbols(file.dynamic_symbols()),
                    "{label} dynsym"
                );
            }
        }
    }

    #[test]
    fn damaged_tables_never_panic_and_pages_stay_bounded() {
        let images = [
            fixtures::elf64(),
            fixtures::elf32(),
            fixtures::elf64_relocatable(),
            fixtures::macho64(),
            repeated_tables(3, 3),
        ];
        let id = "0".repeat(64);
        let mut pages = 0_usize;
        for image in &images {
            // Headers and load commands, then the tables at the end.
            let mut damaged = fixtures::mutations(image, 0x240);
            let tail = image.len().saturating_sub(0x2c0);
            for mut copy in fixtures::mutations(&image[tail..], 0x2c0) {
                let mut whole = image[..tail].to_vec();
                whole.append(&mut copy);
                damaged.push(whole);
            }
            for bytes in damaged {
                let length = bytes.len() as u64;
                for view in [SymbolView::All, SymbolView::Imports, SymbolView::Dynamic] {
                    let mut source = Source::from_bytes(bytes.clone());
                    let query = SymbolQuery {
                        view,
                        ..SymbolQuery::default()
                    };
                    // An error or an unsupported state is fine. A panic is not.
                    let Ok(SymbolOutcome::Page(page)) = page_from_source(
                        &mut source,
                        ViewOrigin::Binary,
                        &id,
                        &query,
                        0,
                        8,
                        MAX_CALL_TABLE_BYTES,
                    ) else {
                        continue;
                    };
                    pages += 1;
                    assert!(page.symbols.len() <= 8);
                    assert!(page.tables.len() <= 2 * MAX_TABLES_PER_KIND + 2);
                    assert!(page.warnings.len() <= 32);
                    for row in &page.symbols {
                        assert!(row.entry_file_offset < length, "{row:?}");
                        assert!(row.name_file_offset.is_none_or(|at| at < length));
                        assert!(row.slots.len() <= MAX_SLOTS_PER_SYMBOL);
                    }
                }
            }
        }
        assert!(pages > 1000, "{pages}");
    }

    // ---- security review 2026-12-02 ----

    /// Security review M1: `table_name` searched for the terminator and
    /// validated the text to the end of the string table for every symbol.
    /// 400 rows naming offset 0 of an 8 MiB table with its only NUL at the
    /// end scanned 3.2 GB (the review's case: four million rows over
    /// 64 MiB). The scan is now bounded by the longest name kept.
    #[test]
    fn table_names_are_read_from_a_bounded_window() {
        let mut table = vec![b'A'; 8 << 20];
        *table.last_mut().unwrap() = 0;
        let started = std::time::Instant::now();
        for _ in 0..400 {
            let name = table_name(&table, 0).expect("a long name is cut, not refused");
            assert_eq!(name.len(), MAX_NAME_CHARS);
        }
        assert!(
            started.elapsed() < std::time::Duration::from_millis(1500),
            "400 names took {:?}",
            started.elapsed()
        );

        // Unchanged results: a terminated name, a long name cut to the
        // limit in characters, and an unterminated tail.
        assert_eq!(table_name(b"\0main\0", 1).as_deref(), Some("main"));
        assert_eq!(table_name(b"\0main\0", 0).as_deref(), Some(""));
        assert_eq!(table_name(b"\0main", 1), None);
        assert_eq!(table_name(b"\0main\0", 7), None);
        let mut wide = "\u{00e9}".repeat(3000).into_bytes();
        wide.push(0);
        let name = table_name(&wide, 0).unwrap();
        assert_eq!(name.chars().count(), MAX_NAME_CHARS);
        assert!(name.chars().all(|c| c == '\u{00e9}'));
    }
}
