//! Mach-O loader fixups, decoded from the bytes of the image.
//!
//! dyld writes every pointer of a linked Mach-O image that depends on where
//! the image or its libraries load. The image records those writes in one of
//! three ways, and this module reads all three:
//!
//! - `LC_DYLD_CHAINED_FIXUPS`: a header, a table of chain starts per segment
//!   and page, and an import table. Each fixed-up slot holds, in place of the
//!   pointer, a packed record (a rebase target or an import ordinal, plus the
//!   distance to the next slot of its chain). The layouts are those of
//!   Apple's `<mach-o/fixup-chains.h>`, every `DYLD_CHAINED_PTR_*` format 1
//!   to 14, including the arm64e authenticated forms.
//! - The `__TEXT,__chain_starts` section of firmware images
//!   (`dyld_chained_starts_offsets`), which lists chain starts without the
//!   load command.
//! - The rebase and bind opcode streams of `LC_DYLD_INFO[_ONLY]`, which
//!   name slots whose stored bytes are the unslid pointer (rebases) or a
//!   placeholder (binds).
//!
//! What is observed and what is not: every row of a [`FixupTable`] is
//! decoded from bytes of the file, so the slot, its kind, its target or
//! import, and for authenticated pointers the key, the 16-bit discriminator
//! and the address-diversity flag are observations. That a target is a
//! function, or that a bound import resolves to a particular definition, is
//! not: callers that use a rebase target as a function start record that as
//! inference.
//!
//! Every walk is bounded: the bytes read, the rows kept, the chain length
//! (chains only move forward and must stay inside their segment's file
//! bytes), the page and segment counts, and the opcode steps. A damaged or
//! hostile table yields a `partial` or `failed` table with the reason in
//! `warnings`, never a panic and never unbounded memory.

use std::{cell::Cell, collections::BTreeMap, io::Read as _, ops::Range};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Serialize;

/// Fixup rows kept for one image. More leave the table partial.
pub const MAX_FIXUPS: usize = 1 << 20;
/// Import rows read for one image. 2^19 rows of `FixupImport` stay under a
/// 64 MiB allocation.
pub const MAX_IMPORTS: usize = 1 << 19;
/// Bytes of import and library names kept for one image, summed over
/// rows: every row owns its strings, so without this bound a million rows
/// naming the same 4 KiB string would hold gigabytes.
const MAX_KEPT_NAME_BYTES: u64 = 64 << 20;
/// Chain walks one image may start (chain starts, multi-start entries and
/// firmware starts together). A walk that fails pushes no row, so the
/// fixup bound alone does not end a table of failing starts.
const MAX_CHAIN_WALKS: usize = 1 << 21;
/// Bytes of the `LC_DYLD_CHAINED_FIXUPS` payload or of one opcode stream.
const MAX_METADATA_BYTES: u64 = 64 << 20;
/// Bytes of decompressed import names (`symbols_format` 1).
const MAX_SYMBOL_POOL_BYTES: u64 = 64 << 20;
/// Bytes of load commands read.
const MAX_LOAD_COMMAND_BYTES: u64 = 16 << 20;
/// Bytes the whole decode may read from the image, metadata and pages.
const MAX_READ_BYTES: u64 = 256 << 20;
/// Longest import name kept, in bytes.
const MAX_NAME_BYTES: usize = 4096;
/// Opcodes executed per stream.
const MAX_OPCODE_STEPS: usize = 1 << 24;
/// Warnings kept.
const MAX_WARNINGS: usize = 32;
/// Segments one image may declare.
const MAX_SEGMENTS: usize = 255;
/// Sections one image may declare.
const MAX_SECTIONS: usize = 1 << 16;
/// Chain starts of one firmware `__chain_starts` table.
const MAX_FIRMWARE_STARTS: u32 = 1 << 20;

const MH_MAGIC: u32 = 0xfeed_face;
const MH_MAGIC_64: u32 = 0xfeed_facf;
const LC_REQ_DYLD: u32 = 0x8000_0000;
const LC_SEGMENT: u32 = 0x1;
const LC_SEGMENT_64: u32 = 0x19;
const LC_LOAD_DYLIB: u32 = 0xc;
const LC_LOAD_WEAK_DYLIB: u32 = 0x18 | LC_REQ_DYLD;
const LC_REEXPORT_DYLIB: u32 = 0x1f | LC_REQ_DYLD;
const LC_LAZY_LOAD_DYLIB: u32 = 0x20;
const LC_LOAD_UPWARD_DYLIB: u32 = 0x23 | LC_REQ_DYLD;
const DYLIB_COMMAND_SIZE: usize = 24;
const DYLIB_USE_COMMAND_SIZE: usize = 28;
const DYLIB_USE_MARKER: u32 = 0x1a74_1800;
const LC_DYLD_INFO: u32 = 0x22;
const LC_DYLD_INFO_ONLY: u32 = 0x22 | LC_REQ_DYLD;
const LC_DYLD_CHAINED_FIXUPS: u32 = 0x34 | LC_REQ_DYLD;

/// `CPU_TYPE_ARM64`.
pub const CPU_TYPE_ARM64: u32 = 0x0100_000c;
/// `CPU_SUBTYPE_ARM64E`.
pub const CPU_SUBTYPE_ARM64E: u32 = 2;
/// The subtype ID (low 24 bits) of the arm64e.x1 slices of macOS 27 and
/// iOS 27 binaries (`cpusubtype` 0x8000000c). Checked against 1,954
/// universal system binaries of macOS 27.2.1: apart from this field, an x1
/// slice has the header flags, load commands, sections, chained-fixup
/// pointer formats (1 and 12), fixup kinds, PAC keys and diversity data of
/// the arm64e slice beside it, so it is read with the arm64e rules.
pub const CPU_SUBTYPE_ARM64E_X1: u32 = 12;
const CPU_SUBTYPE_MASK: u32 = 0xff00_0000;
const CPU_SUBTYPE_ARM64E_VERSIONED_ABI_MASK: u32 = 0x8000_0000;
const CPU_SUBTYPE_ARM64E_KERNEL_ABI_MASK: u32 = 0x4000_0000;
const CPU_SUBTYPE_ARM64E_PTR_AUTH_MASK: u32 = 0x0f00_0000;

/// `DYLD_CHAINED_PTR_*` pointer formats.
pub mod format {
    pub const ARM64E: u16 = 1;
    pub const PTR_64: u16 = 2;
    pub const PTR_32: u16 = 3;
    pub const PTR_32_CACHE: u16 = 4;
    pub const PTR_32_FIRMWARE: u16 = 5;
    pub const PTR_64_OFFSET: u16 = 6;
    pub const ARM64E_KERNEL: u16 = 7;
    pub const PTR_64_KERNEL_CACHE: u16 = 8;
    pub const ARM64E_USERLAND: u16 = 9;
    pub const ARM64E_FIRMWARE: u16 = 10;
    pub const X86_64_KERNEL_CACHE: u16 = 11;
    pub const ARM64E_USERLAND24: u16 = 12;
    pub const ARM64E_SHARED_CACHE: u16 = 13;
    pub const ARM64E_SEGMENTED: u16 = 14;
}

/// `DYLD_CHAINED_PTR_START_NONE`: no fixups on the page.
const START_NONE: u16 = 0xffff;
/// `DYLD_CHAINED_PTR_START_MULTI` / `_LAST`.
const START_MULTI: u16 = 0x8000;

/// The `<mach-o/fixup-chains.h>` name of a pointer format.
pub fn format_name(pointer_format: u16) -> Option<&'static str> {
    Some(match pointer_format {
        format::ARM64E => "DYLD_CHAINED_PTR_ARM64E",
        format::PTR_64 => "DYLD_CHAINED_PTR_64",
        format::PTR_32 => "DYLD_CHAINED_PTR_32",
        format::PTR_32_CACHE => "DYLD_CHAINED_PTR_32_CACHE",
        format::PTR_32_FIRMWARE => "DYLD_CHAINED_PTR_32_FIRMWARE",
        format::PTR_64_OFFSET => "DYLD_CHAINED_PTR_64_OFFSET",
        format::ARM64E_KERNEL => "DYLD_CHAINED_PTR_ARM64E_KERNEL",
        format::PTR_64_KERNEL_CACHE => "DYLD_CHAINED_PTR_64_KERNEL_CACHE",
        format::ARM64E_USERLAND => "DYLD_CHAINED_PTR_ARM64E_USERLAND",
        format::ARM64E_FIRMWARE => "DYLD_CHAINED_PTR_ARM64E_FIRMWARE",
        format::X86_64_KERNEL_CACHE => "DYLD_CHAINED_PTR_X86_64_KERNEL_CACHE",
        format::ARM64E_USERLAND24 => "DYLD_CHAINED_PTR_ARM64E_USERLAND24",
        format::ARM64E_SHARED_CACHE => "DYLD_CHAINED_PTR_ARM64E_SHARED_CACHE",
        format::ARM64E_SEGMENTED => "DYLD_CHAINED_PTR_ARM64E_SEGMENTED",
        _ => return None,
    })
}

/// Bytes between chain elements per unit of `next`, and the slot width.
pub fn format_stride_and_width(pointer_format: u16) -> Option<(u64, u8)> {
    Some(match pointer_format {
        format::ARM64E
        | format::ARM64E_USERLAND
        | format::ARM64E_USERLAND24
        | format::ARM64E_SHARED_CACHE => (8, 8),
        format::ARM64E_KERNEL
        | format::ARM64E_FIRMWARE
        | format::ARM64E_SEGMENTED
        | format::PTR_64
        | format::PTR_64_OFFSET
        | format::PTR_64_KERNEL_CACHE => (4, 8),
        format::X86_64_KERNEL_CACHE => (1, 8),
        format::PTR_32 | format::PTR_32_CACHE | format::PTR_32_FIRMWARE => (4, 4),
        _ => return None,
    })
}

/// Whether the image can be described as arm64e, from its CPU type and
/// subtype. The capability bits of the subtype carry the pointer
/// authentication ABI version (`<mach/machine.h>`). arm64e.x1 is an arm64e
/// variant whose code may also use FEAT_CSSC, FEAT_CPA, FEAT_PAuth_LR and
/// FEAT_CMPBR instructions (`crate::aarch64_ext`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ArchitectureVariant {
    /// `arm64e`, or `arm64e.x1`.
    pub name: &'static str,
    /// The raw `cpusubtype` field.
    pub cpu_subtype: u32,
    /// `CPU_SUBTYPE_ARM64E_VERSIONED_ABI_MASK`: the version below is declared.
    pub ptrauth_abi_versioned: bool,
    /// `CPU_SUBTYPE_ARM64E_PTR_AUTH_VERSION`, when versioned.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ptrauth_abi_version: Option<u8>,
    /// `CPU_SUBTYPE_ARM64E_KERNEL_ABI_MASK`.
    pub kernel_abi: bool,
}

pub fn architecture_variant(cpu_type: u32, cpu_subtype: u32) -> Option<ArchitectureVariant> {
    let name = match (cpu_type, cpu_subtype & !CPU_SUBTYPE_MASK) {
        (CPU_TYPE_ARM64, CPU_SUBTYPE_ARM64E) => "arm64e",
        (CPU_TYPE_ARM64, CPU_SUBTYPE_ARM64E_X1) => ARM64E_X1,
        _ => return None,
    };
    let versioned = cpu_subtype & CPU_SUBTYPE_ARM64E_VERSIONED_ABI_MASK != 0;
    Some(ArchitectureVariant {
        name,
        cpu_subtype,
        ptrauth_abi_versioned: versioned,
        ptrauth_abi_version: versioned
            .then_some(((cpu_subtype & CPU_SUBTYPE_ARM64E_PTR_AUTH_MASK) >> 24) as u8),
        kernel_abi: cpu_subtype & CPU_SUBTYPE_ARM64E_KERNEL_ABI_MASK != 0,
    })
}

/// The name `lipo` gives the arm64e.x1 slice.
pub const ARM64E_X1: &str = "arm64e.x1";

impl ArchitectureVariant {
    /// arm64e.x1 ([`CPU_SUBTYPE_ARM64E_X1`]).
    pub fn is_arm64e_x1(&self) -> bool {
        self.name == ARM64E_X1
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FixupStatus {
    /// The image declares no loader fixups: its stored pointers are final.
    #[default]
    Absent,
    /// Every declared fixup was decoded.
    Complete,
    /// Some fixups were not decoded or a bound was reached; `warnings` says
    /// which. A slot missing from the table is then not proof that the
    /// loader leaves it alone.
    Partial,
    /// The image uses a fixup encoding this reader does not decode.
    Unsupported,
    /// The fixup metadata is malformed.
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FixupSource {
    /// `LC_DYLD_CHAINED_FIXUPS`.
    ChainedFixups,
    /// `__TEXT,__chain_starts` (`dyld_chained_starts_offsets`).
    FirmwareChainStarts,
    /// Rebase and bind opcodes of `LC_DYLD_INFO[_ONLY]`.
    DyldInfoOpcodes,
}

impl FixupSource {
    pub fn name(self) -> &'static str {
        match self {
            Self::ChainedFixups => "chained_fixups",
            Self::FirmwareChainStarts => "firmware_chain_starts",
            Self::DyldInfoOpcodes => "dyld_info_opcodes",
        }
    }
}

/// The four arm64e pointer authentication keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PacKey {
    Ia,
    Ib,
    Da,
    Db,
}

impl PacKey {
    fn from_bits(bits: u64) -> Self {
        match bits & 3 {
            0 => Self::Ia,
            1 => Self::Ib,
            2 => Self::Da,
            _ => Self::Db,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Ia => "IA",
            Self::Ib => "IB",
            Self::Da => "DA",
            Self::Db => "DB",
        }
    }
}

/// How dyld signs an authenticated pointer: with `key`, and a modifier that
/// is `diversity` alone, or `diversity` blended into bits 48..64 of the
/// slot's address when `address_diversity` is set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PointerAuth {
    pub key: PacKey,
    pub diversity: u16,
    pub address_diversity: bool,
}

impl PointerAuth {
    /// The modifier dyld signs with for a slot at `slot`.
    pub fn modifier(self, slot: u64) -> u64 {
        if self.address_diversity {
            (slot & 0x0000_ffff_ffff_ffff) | (u64::from(self.diversity) << 48)
        } else {
            u64::from(self.diversity)
        }
    }

    /// A C comment naming the key and discriminator, e.g.
    /// `/* ptrauth IA, disc 0x1234, address-diversified */`.
    pub fn comment(self) -> String {
        format!(
            "/* ptrauth {}, disc 0x{:04x}{} */",
            self.key.name(),
            self.diversity,
            if self.address_diversity {
                ", address-diversified"
            } else {
                ""
            }
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FixupTarget {
    /// The slot receives `target` (an unslid virtual address of this image)
    /// with `high8` in its top byte.
    Rebase { target: u64, high8: u8 },
    /// The slot receives the address of import `import` plus `addend`
    /// (the pointer's own addend; the import row may add its own).
    Bind { import: u32, addend: i64 },
    /// A kernel collection pointer into another image of the collection
    /// (`cacheLevel` != 0), at `offset` from that image's base.
    OtherImage { level: u8, offset: u64 },
    /// A `DYLD_CHAINED_PTR_32` element above `max_valid_pointer`: the slot
    /// receives the plain integer `value`, not a pointer.
    NonPointer { value: u64 },
}

/// One slot the loader writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Fixup {
    /// Unslid virtual address of the slot.
    pub location: u64,
    /// Bytes the loader writes: 4 or 8.
    pub width: u8,
    /// `DYLD_CHAINED_PTR_*`, or 0 for an opcode-described fixup.
    pub format: u16,
    pub target: FixupTarget,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auth: Option<PointerAuth>,
}

impl Fixup {
    /// The value static analysis can know for the slot: a rebase target
    /// with its top byte, or a non-pointer value. Binds depend on another
    /// image and are `None`.
    pub fn static_value(&self) -> Option<u64> {
        match self.target {
            FixupTarget::Rebase { target, high8 } => Some(target | (u64::from(high8) << 56)),
            FixupTarget::NonPointer { value } => Some(value),
            FixupTarget::Bind { .. } | FixupTarget::OtherImage { .. } => None,
        }
    }

    pub fn end(&self) -> u64 {
        self.location.saturating_add(u64::from(self.width))
    }
}

/// One row of the import table, or one distinct opcode bind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FixupImport {
    /// Two-level library ordinal: 1-based into the dylib load commands, or
    /// 0 self, -1 main executable, -2 flat lookup, -3 weak lookup.
    pub library_ordinal: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub library: Option<String>,
    /// `None` when the name pool could not be read.
    pub name: Option<String>,
    pub weak: bool,
    pub addend: i64,
    /// File offset, from the Mach-O header, of the record that declares
    /// the import: its `dyld_chained_import*` row, or the opcode of a bind
    /// stream that first set its name.
    #[serde(skip)]
    pub(crate) record_offset: Option<u64>,
    /// The `LC_DYLD_INFO` bind streams that bind the import:
    /// [`OPCODE_BIND`], [`OPCODE_WEAK_BIND`], [`OPCODE_LAZY_BIND`].
    #[serde(skip)]
    pub(crate) opcode_tables: u8,
}

/// Bits of [`FixupImport::opcode_tables`].
pub(crate) const OPCODE_BIND: u8 = 1;
pub(crate) const OPCODE_WEAK_BIND: u8 = 2;
pub(crate) const OPCODE_LAZY_BIND: u8 = 4;

#[derive(Debug, Clone, Serialize)]
pub struct FixupTable {
    pub status: FixupStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<FixupSource>,
    /// Virtual address of the Mach-O header (`__TEXT`): runtime offsets are
    /// relative to it.
    pub image_base: u64,
    /// Pointer formats the chains use, ascending.
    pub pointer_formats: Vec<u16>,
    /// Install names of the dylib load commands, by ordinal - 1.
    pub libraries: Vec<String>,
    /// One entry per dylib ordinal, from the underlying load command.
    #[serde(skip)]
    regular_library_loads: Vec<bool>,
    pub imports: Vec<FixupImport>,
    /// Sorted by `location`, one row per slot.
    pub fixups: Vec<Fixup>,
    pub warnings: Vec<String>,
    /// The sections the load commands declare, to name where a slot lies.
    #[serde(skip)]
    pub sections: Vec<FixupSection>,
    /// Bytes of names kept so far (see [`MAX_KEPT_NAME_BYTES`]).
    #[serde(skip)]
    name_bytes: u64,
    /// Chain walks started so far (see [`MAX_CHAIN_WALKS`]).
    #[serde(skip)]
    walks: usize,
}

/// A section as its load command declares it.
#[derive(Debug, Clone)]
pub struct FixupSection {
    pub segment: String,
    pub name: String,
    pub address: u64,
    pub size: u64,
    /// The section's `flags` field (type and attributes).
    pub flags: u32,
    /// Whether the containing segment carries `SG_READ_ONLY` (`0x10`).
    pub segment_read_only: bool,
}

/// `S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS`.
const SECTION_INSTRUCTIONS: u32 = 0x8000_0000 | 0x0000_0400;
/// `SG_READ_ONLY`: Mach-O segment flag marking `__DATA_CONST` as read-only
/// after dyld applies fixups.
const SG_READ_ONLY: u32 = 0x10;

impl FixupTable {
    fn empty(status: FixupStatus) -> Self {
        Self {
            status,
            source: None,
            image_base: 0,
            pointer_formats: Vec::new(),
            libraries: Vec::new(),
            regular_library_loads: Vec::new(),
            imports: Vec::new(),
            fixups: Vec::new(),
            warnings: Vec::new(),
            sections: Vec::new(),
            name_bytes: 0,
            walks: 0,
        }
    }

    /// Charge `bytes` of kept names to the name budget. `false` (with a
    /// warning, once) when the budget is spent.
    fn charge_names(&mut self, bytes: usize) -> bool {
        let spent = self.name_bytes.saturating_add(bytes as u64);
        if spent > MAX_KEPT_NAME_BYTES {
            if self.name_bytes <= MAX_KEPT_NAME_BYTES {
                self.name_bytes = u64::MAX;
                self.warn(format!(
                    "import names exceed {MAX_KEPT_NAME_BYTES} bytes; later names were not kept"
                ));
            }
            return false;
        }
        self.name_bytes = spent;
        true
    }

    /// Count one chain walk against [`MAX_CHAIN_WALKS`].
    fn start_walk(&mut self) -> Result<()> {
        ensure!(
            self.walks < MAX_CHAIN_WALKS,
            "more than {MAX_CHAIN_WALKS} chain starts; the rest were not walked"
        );
        self.walks += 1;
        Ok(())
    }

    fn failed(reason: String) -> Self {
        let mut table = Self::empty(FixupStatus::Failed);
        table.warnings.push(reason);
        table
    }

    fn warn(&mut self, warning: impl Into<String>) {
        if self.warnings.len() < MAX_WARNINGS {
            self.warnings.push(warning.into());
        }
        if self.status == FixupStatus::Complete {
            self.status = FixupStatus::Partial;
        }
    }

    /// The fixup of the slot that starts at `location`.
    pub fn at(&self, location: u64) -> Option<&Fixup> {
        self.fixups
            .binary_search_by_key(&location, |fixup| fixup.location)
            .ok()
            .map(|index| &self.fixups[index])
    }

    /// Every fixup whose written bytes intersect `range`.
    pub fn overlapping(&self, range: Range<u64>) -> impl Iterator<Item = &Fixup> {
        let first = self
            .fixups
            .partition_point(|fixup| fixup.location.saturating_add(8) <= range.start);
        self.fixups[first..]
            .iter()
            .take_while(move |fixup| fixup.location < range.end)
            .filter(move |fixup| fixup.end() > range.start)
    }

    pub fn import(&self, index: u32) -> Option<&FixupImport> {
        self.imports.get(index as usize)
    }

    /// Whether the positive two-level import ordinal names a regular
    /// LC_LOAD_DYLIB dependency with no weak or other special load mode.
    pub(crate) fn is_regular_library_load(&self, ordinal: i32) -> bool {
        ordinal
            .checked_sub(1)
            .and_then(|index| usize::try_from(index).ok())
            .and_then(|index| self.regular_library_loads.get(index))
            .copied()
            .unwrap_or(false)
    }

    /// Whether `address` lies in a section whose attributes declare
    /// instructions. An executable segment also maps strings and constants,
    /// which a pointer can name without naming code.
    pub fn is_instruction_address(&self, address: u64) -> bool {
        self.sections.iter().any(|section| {
            section.flags & SECTION_INSTRUCTIONS != 0
                && address >= section.address
                && address - section.address < section.size
        })
    }

    /// The section that holds `address`, as `(segment, section)`.
    pub fn section_of(&self, address: u64) -> Option<(&str, &str)> {
        self.sections
            .iter()
            .find(|section| address >= section.address && address - section.address < section.size)
            .map(|section| (section.segment.as_str(), section.name.as_str()))
    }

    /// Whether the table describes every write the loader makes, so a slot
    /// without a row is not written.
    pub fn is_exhaustive(&self) -> bool {
        matches!(self.status, FixupStatus::Absent | FixupStatus::Complete)
    }

    /// Counts by kind, format and key for summaries.
    pub fn summary(&self) -> FixupSummary {
        let mut summary = FixupSummary {
            status: self.status,
            source: self.source,
            imports: self.imports.len(),
            ..FixupSummary::default()
        };
        for fixup in &self.fixups {
            *summary.by_format.entry(fixup.format).or_default() += 1;
            match (fixup.target, fixup.auth) {
                (FixupTarget::Rebase { .. }, None) => summary.rebases += 1,
                (FixupTarget::Rebase { .. }, Some(_)) => summary.auth_rebases += 1,
                (FixupTarget::Bind { .. }, None) => summary.binds += 1,
                (FixupTarget::Bind { .. }, Some(_)) => summary.auth_binds += 1,
                (FixupTarget::OtherImage { .. }, _) => summary.other_image += 1,
                (FixupTarget::NonPointer { .. }, _) => summary.non_pointers += 1,
            }
            if let Some(auth) = fixup.auth {
                *summary.by_key.entry(auth.key).or_default() += 1;
            }
        }
        summary
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct FixupSummary {
    pub status: FixupStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<FixupSource>,
    pub rebases: usize,
    pub auth_rebases: usize,
    pub binds: usize,
    pub auth_binds: usize,
    pub other_image: usize,
    pub non_pointers: usize,
    pub imports: usize,
    pub by_format: BTreeMap<u16, usize>,
    pub by_key: BTreeMap<PacKey, usize>,
}

/// A segment as its load command declares it.
#[derive(Debug, Clone)]
struct SegmentCommand {
    name: String,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
}

#[derive(Debug, Clone)]
struct SectionCommand {
    segment: String,
    name: String,
    addr: u64,
    size: u64,
    offset: u32,
    flags: u32,
    segment_read_only: bool,
}

/// What the load commands say about fixups.
struct Commands {
    is_64: bool,
    segments: Vec<SegmentCommand>,
    sections: Vec<SectionCommand>,
    libraries: Vec<String>,
    regular_library_loads: Vec<bool>,
    chained: Option<(u32, u32)>,
    /// rebase, bind, weak bind, lazy bind: (offset, size).
    dyld_info: Option<[(u32, u32); 4]>,
}

/// Reads of the Mach-O file, relative to its header, within a budget.
struct Source<'a> {
    read: &'a dyn Fn(u64, &mut [u8]) -> Result<()>,
    len: u64,
    spent: Cell<u64>,
    max_read_bytes: u64,
}

impl Source<'_> {
    fn bytes(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        let end = offset.checked_add(len).context("read range overflows")?;
        ensure!(
            end <= self.len,
            "0x{offset:x}..0x{end:x} extends beyond the {}-byte image",
            self.len
        );
        let spent = self.spent.get().saturating_add(len);
        ensure!(spent <= self.max_read_bytes, "fixup read budget exhausted");
        self.spent.set(spent);
        let mut bytes = vec![0; usize::try_from(len).context("read length")?];
        (self.read)(offset, &mut bytes)?;
        Ok(bytes)
    }
}

fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        bytes.get(at..at.checked_add(2)?)?.try_into().ok()?,
    ))
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(at..at.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn u64_at(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes.get(at..at.checked_add(8)?)?.try_into().ok()?,
    ))
}

fn fixed_name(bytes: &[u8]) -> String {
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// A NUL-terminated name at `at`, at most [`MAX_NAME_BYTES`].
fn c_name(bytes: &[u8], at: usize) -> Option<String> {
    let tail = bytes.get(at..)?;
    let end = tail
        .iter()
        .take(MAX_NAME_BYTES + 1)
        .position(|&byte| byte == 0)?;
    Some(String::from_utf8_lossy(&tail[..end]).into_owned())
}

/// Decode the fixups of the little-endian Mach-O image whose header is at
/// offset 0 of `read`, which reads `len` bytes in all.
pub fn decode(read: &dyn Fn(u64, &mut [u8]) -> Result<()>, len: u64) -> FixupTable {
    decode_with_read_budget(read, len, MAX_READ_BYTES)
}

pub(crate) fn decode_with_read_budget(
    read: &dyn Fn(u64, &mut [u8]) -> Result<()>,
    len: u64,
    max_read_bytes: u64,
) -> FixupTable {
    let source = Source {
        read,
        len,
        spent: Cell::new(0),
        max_read_bytes: max_read_bytes.min(MAX_READ_BYTES),
    };
    let commands = match read_commands(&source) {
        Ok(commands) => commands,
        Err(error) => return FixupTable::failed(format!("Mach-O load commands: {error:#}")),
    };
    let mut table = FixupTable::empty(FixupStatus::Complete);
    table.libraries = commands.libraries.clone();
    table.regular_library_loads = commands.regular_library_loads.clone();
    table.sections = commands
        .sections
        .iter()
        .map(|section| FixupSection {
            segment: section.segment.clone(),
            name: section.name.clone(),
            address: section.addr,
            size: section.size,
            flags: section.flags,
            segment_read_only: section.segment_read_only,
        })
        .collect();
    table.image_base = image_base(&commands.segments);
    if let Some((offset, size)) = commands.chained {
        table.source = Some(FixupSource::ChainedFixups);
        if commands
            .dyld_info
            .is_some_and(|info| info.iter().any(|(_, size)| *size != 0))
        {
            table.warn(
                "the image declares both LC_DYLD_CHAINED_FIXUPS and LC_DYLD_INFO opcodes; \
                 only the chained fixups were decoded",
            );
        }
        if let Err(error) = chained(&source, &commands, offset, size, &mut table) {
            table.status = FixupStatus::Failed;
            table.warn(format!("LC_DYLD_CHAINED_FIXUPS: {error:#}"));
        }
    } else if let Some(section) = commands
        .sections
        .iter()
        .find(|section| section.segment == "__TEXT" && section.name == "__chain_starts")
    {
        table.source = Some(FixupSource::FirmwareChainStarts);
        let section = section.clone();
        if let Err(error) = firmware(&source, &commands, &section, &mut table) {
            table.status = FixupStatus::Failed;
            table.warn(format!("__TEXT,__chain_starts: {error:#}"));
        }
    } else if let Some(info) = commands
        .dyld_info
        .filter(|info| info.iter().any(|(_, size)| *size != 0))
    {
        table.source = Some(FixupSource::DyldInfoOpcodes);
        if let Err(error) = opcodes(&source, &commands, info, &mut table) {
            table.status = FixupStatus::Failed;
            table.warn(format!("LC_DYLD_INFO: {error:#}"));
        }
    } else {
        table.status = FixupStatus::Absent;
    }
    // One row per slot. A bind sorts before a rebase of the same slot and
    // is kept: an `LC_DYLD_INFO` image rebases every lazy pointer (to its
    // stub helper) and lazily binds it too, and the import is what the
    // slot holds once bound. Otherwise the earlier decoding (stable sort:
    // decoding order) is kept.
    table.fixups.sort_by_key(|fixup| {
        (
            fixup.location,
            !matches!(fixup.target, FixupTarget::Bind { .. }),
        )
    });
    let opcode_source = table.source == Some(FixupSource::DyldInfoOpcodes);
    let mut conflicts = 0_usize;
    table.fixups.dedup_by(|later, kept| {
        if later.location != kept.location {
            return false;
        }
        // Expected in opcode tables: a slot rebased and bound (lazy
        // pointers), bound by the bind and the weak bind tables, or the
        // same write described twice.
        let expected =
            opcode_source && (later == kept || matches!(kept.target, FixupTarget::Bind { .. }));
        if !expected {
            conflicts += 1;
        }
        true
    });
    if conflicts != 0 {
        table.warn(format!(
            "{conflicts} slots are reached by more than one chain or opcode; one decoding was kept"
        ));
    }
    if table
        .fixups
        .windows(2)
        .any(|pair| pair[0].end() > pair[1].location)
    {
        table.warn("fixup slots overlap one another");
    }
    let mut formats: Vec<u16> = table
        .fixups
        .iter()
        .map(|fixup| fixup.format)
        .filter(|&format| format != 0)
        .collect();
    formats.sort_unstable();
    formats.dedup();
    table.pointer_formats = formats;
    table
}

/// Decode from a whole Mach-O image in memory.
pub fn decode_bytes(bytes: &[u8]) -> FixupTable {
    decode(
        &|offset, buffer: &mut [u8]| {
            let start = usize::try_from(offset).context("offset")?;
            let source = bytes
                .get(start..start + buffer.len())
                .ok_or_else(|| anyhow!("read beyond the image"))?;
            buffer.copy_from_slice(source);
            Ok(())
        },
        bytes.len() as u64,
    )
}

/// The bytes of a static table at `address` as the loader leaves them:
/// every slot a plain rebase writes inside the table holds its target. A
/// table that a bind, an authenticated pointer (whose signature is not
/// static), or a slot crossing the table's edge writes is refused, as is a
/// table of an image whose fixups were not decoded exhaustively.
pub fn static_table_bytes(table: &FixupTable, address: u64, mut bytes: Vec<u8>) -> Result<Vec<u8>> {
    ensure!(
        table.is_exhaustive(),
        "Mach-O loader fixups are {:?}: the bytes dyld writes are not known",
        table.status
    );
    let end = address
        .checked_add(bytes.len() as u64)
        .context("table range overflows")?;
    for fixup in table.overlapping(address..end) {
        let value = match (fixup.static_value(), fixup.auth) {
            (Some(value), None) if fixup.location >= address && fixup.end() <= end => value,
            _ => bail!(
                "dyld writes a {} at 0x{:x} inside the table",
                match fixup.target {
                    FixupTarget::Bind { .. } => "bound import",
                    _ if fixup.auth.is_some() => "signed pointer",
                    _ => "pointer crossing the table edge",
                },
                fixup.location
            ),
        };
        let at = (fixup.location - address) as usize;
        let width = usize::from(fixup.width);
        bytes[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);
    }
    Ok(bytes)
}

/// What a static read of one pointer slot observes once the loader
/// fixups are applied.
#[derive(Debug, Clone, Serialize)]
pub struct FixedPointer {
    /// Unslid address of the slot.
    pub slot: u64,
    /// The bytes stored in the file, as a little-endian integer of the
    /// slot's width: chain bits for a chained fixup.
    pub raw: u64,
    /// Where the fixup was decoded from.
    pub provenance: FixupSource,
    pub fixup: Fixup,
    /// The unslid value dyld writes, when it does not depend on another
    /// image: the rebase target with its top byte. For a signed pointer it
    /// is the value before signing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<u64>,
    /// The import a bind writes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub import: Option<FixupImport>,
}

/// The fixed-up pointer at `slot`, when the loader writes one there.
/// `Ok(None)` when the image declares no fixup at the slot; an error when
/// the image is not a standalone Mach-O image or its slot bytes are not
/// file-backed.
pub fn fixed_pointer(image: &crate::image::Image, slot: u64) -> Result<Option<FixedPointer>> {
    let table = image
        .macho_fixups()
        .context("loader fixups are read for standalone Mach-O images only")?;
    let Some(fixup) = table.at(slot).copied() else {
        return Ok(None);
    };
    let read = image.read_mapped_bytes(slot, usize::from(fixup.width))?;
    let raw = if fixup.width == 8 {
        u64_at(&read.bytes, 0)
    } else {
        u32_at(&read.bytes, 0).map(u64::from)
    }
    .context("slot read")?;
    let import = match fixup.target {
        FixupTarget::Bind { import, .. } => table.import(import).cloned(),
        _ => None,
    };
    Ok(Some(FixedPointer {
        slot,
        raw,
        provenance: table.source.unwrap_or(FixupSource::ChainedFixups),
        value: fixup.static_value(),
        fixup,
        import,
    }))
}

/// A rebase whose target lies in file-backed executable memory: an
/// observed pointer to code. That the target starts a function is an
/// inference left to the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodePointer {
    pub slot: u64,
    pub target: u64,
    pub auth: Option<PointerAuth>,
}

/// Every rebase of the image whose target is executable, sorted by slot,
/// at most `limit`; the flag says the limit cut the list or the table is
/// not exhaustive.
pub fn code_pointers(image: &crate::image::Image, limit: usize) -> (Vec<CodePointer>, bool) {
    let Some(table) = image.macho_fixups() else {
        return (Vec::new(), false);
    };
    let mut pointers = Vec::new();
    let mut truncated = !table.is_exhaustive();
    for fixup in &table.fixups {
        let FixupTarget::Rebase { target, high8: 0 } = fixup.target else {
            continue;
        };
        if !table.is_instruction_address(target)
            || !image.is_executable_address(target)
            || (image.info.architecture == "aarch64" && target % 4 != 0)
        {
            continue;
        }
        if pointers.len() == limit {
            truncated = true;
            break;
        }
        pointers.push(CodePointer {
            slot: fixup.location,
            target,
            auth: fixup.auth,
        });
    }
    (pointers, truncated)
}

/// Import slots that chained or opcode binds name, as
/// `(slot, import name, library)`, sorted by slot, at most `limit`.
pub fn bound_slots(table: &FixupTable, limit: usize) -> Vec<(u64, &str, Option<&str>)> {
    table
        .fixups
        .iter()
        .filter_map(|fixup| {
            let FixupTarget::Bind { import, addend: 0 } = fixup.target else {
                return None;
            };
            let import = table.import(import)?;
            (import.addend == 0)
                .then_some(())
                .and(import.name.as_deref())
                .map(|name| (fixup.location, name, import.library.as_deref()))
        })
        .take(limit)
        .collect()
}

/// The preferred load address: the `__TEXT` segment, or the segment that
/// maps the header (file offset 0), or the lowest segment.
fn image_base(segments: &[SegmentCommand]) -> u64 {
    segments
        .iter()
        .find(|segment| segment.name == "__TEXT")
        .or_else(|| {
            segments
                .iter()
                .find(|segment| segment.fileoff == 0 && segment.filesize != 0)
        })
        .or_else(|| {
            segments
                .iter()
                .filter(|segment| segment.name != "__PAGEZERO")
                .min_by_key(|segment| segment.vmaddr)
        })
        .map_or(0, |segment| segment.vmaddr)
}

fn read_commands(source: &Source<'_>) -> Result<Commands> {
    let header = source.bytes(0, 28.min(source.len))?;
    let magic = u32_at(&header, 0).context("truncated Mach-O header")?;
    let is_64 = match magic {
        MH_MAGIC_64 => true,
        MH_MAGIC => false,
        _ => bail!("not a little-endian thin Mach-O image (magic 0x{magic:08x})"),
    };
    let header_size: u64 = if is_64 { 32 } else { 28 };
    let header = source.bytes(0, header_size)?;

    let ncmds = u32_at(&header, 16).context("header")?;
    let sizeofcmds = u64::from(u32_at(&header, 20).context("header")?);
    ensure!(
        sizeofcmds <= MAX_LOAD_COMMAND_BYTES,
        "load commands exceed {MAX_LOAD_COMMAND_BYTES} bytes"
    );
    let bytes = source.bytes(header_size, sizeofcmds)?;
    let mut commands = Commands {
        is_64,
        segments: Vec::new(),
        sections: Vec::new(),
        libraries: Vec::new(),
        regular_library_loads: Vec::new(),
        chained: None,
        dyld_info: None,
    };
    let mut at = 0_usize;
    for index in 0..ncmds {
        let cmd = u32_at(&bytes, at).with_context(|| format!("load command {index} truncated"))?;
        let size = u32_at(&bytes, at + 4).context("load command size")? as usize;
        ensure!(
            size >= 8 && at.checked_add(size).is_some_and(|end| end <= bytes.len()),
            "load command {index} has an invalid size {size}"
        );
        let body = &bytes[at..at + size];
        match cmd {
            LC_SEGMENT_64 | LC_SEGMENT => {
                let wide = cmd == LC_SEGMENT_64;
                let (fields, section_size) = if wide { (72, 80) } else { (56, 68) };
                ensure!(body.len() >= fields, "segment command {index} truncated");
                let word = |at: usize| -> u64 {
                    if wide {
                        u64_at(body, at).unwrap_or(0)
                    } else {
                        u64::from(u32_at(body, at).unwrap_or(0))
                    }
                };
                let step = if wide { 8 } else { 4 };
                let flags = u32_at(body, fields - 4).unwrap_or(0);
                let segment = SegmentCommand {
                    name: fixed_name(&body[8..24]),
                    vmaddr: word(24),
                    vmsize: word(24 + step),
                    fileoff: word(24 + 2 * step),
                    filesize: word(24 + 3 * step),
                };
                let segment_read_only = flags & SG_READ_ONLY != 0;
                let nsects = u32_at(body, fields - 8).unwrap_or(0) as usize;
                ensure!(
                    nsects
                        .checked_mul(section_size)
                        .and_then(|bytes| bytes.checked_add(fields))
                        .is_some_and(|end| end <= body.len()),
                    "segment command {index} declares more sections than it holds"
                );
                ensure!(
                    commands.segments.len() < MAX_SEGMENTS,
                    "more than {MAX_SEGMENTS} segments"
                );
                for row in 0..nsects {
                    let start = fields + row * section_size;
                    let section = &body[start..start + section_size];
                    let field = |at: usize| -> u64 {
                        if wide {
                            u64_at(section, at).unwrap_or(0)
                        } else {
                            u64::from(u32_at(section, at).unwrap_or(0))
                        }
                    };
                    ensure!(commands.sections.len() < MAX_SECTIONS, "too many sections");
                    commands.sections.push(SectionCommand {
                        name: fixed_name(&section[0..16]),
                        segment: fixed_name(&section[16..32]),
                        addr: field(32),
                        size: field(32 + step),
                        offset: u32_at(section, 32 + 2 * step).unwrap_or(0),
                        flags: u32_at(section, 48 + 2 * step).unwrap_or(0),
                        segment_read_only,
                    });
                }
                commands.segments.push(segment);
            }
            LC_LOAD_DYLIB | LC_LOAD_WEAK_DYLIB | LC_REEXPORT_DYLIB | LC_LAZY_LOAD_DYLIB
            | LC_LOAD_UPWARD_DYLIB => {
                let offset = u32_at(body, 8).unwrap_or(0) as usize;
                commands
                    .libraries
                    .push(c_name(body, offset).unwrap_or_else(|| "(unnamed)".to_owned()));
                // Newer toolchains can encode special dependency flags
                // under the ordinary load-command tag. Check the extended
                // layout as well as the tag before trusting a regular load.
                let extended =
                    offset == DYLIB_USE_COMMAND_SIZE && u32_at(body, 12) == Some(DYLIB_USE_MARKER);
                commands.regular_library_loads.push(
                    cmd == LC_LOAD_DYLIB
                        && offset >= DYLIB_COMMAND_SIZE
                        && (!extended || u32_at(body, 24) == Some(0)),
                );
            }
            LC_DYLD_CHAINED_FIXUPS => {
                ensure!(commands.chained.is_none(), "two LC_DYLD_CHAINED_FIXUPS");
                commands.chained = Some((
                    u32_at(body, 8).context("LC_DYLD_CHAINED_FIXUPS truncated")?,
                    u32_at(body, 12).context("LC_DYLD_CHAINED_FIXUPS truncated")?,
                ));
            }
            LC_DYLD_INFO | LC_DYLD_INFO_ONLY => {
                ensure!(body.len() >= 48, "LC_DYLD_INFO truncated");
                ensure!(commands.dyld_info.is_none(), "two LC_DYLD_INFO commands");
                let pair = |at: usize| {
                    (
                        u32_at(body, at).unwrap_or(0),
                        u32_at(body, at + 4).unwrap_or(0),
                    )
                };
                commands.dyld_info = Some([pair(8), pair(16), pair(24), pair(32)]);
            }
            _ => {}
        }
        at += size;
    }
    Ok(commands)
}

/// Where a chain element sits: its unslid address and file offset.
struct ChainContext<'a> {
    commands: &'a Commands,
    image_base: u64,
    imports: u32,
    max_valid_pointer: u32,
}

/// Decode one chain element. Returns the target, the authentication and
/// the `next` field.
fn decode_element(
    pointer_format: u16,
    raw: u64,
    context: &ChainContext<'_>,
) -> Result<(FixupTarget, Option<PointerAuth>, u64)> {
    let bits = |shift: u32, width: u32| (raw >> shift) & ((1_u64 << width) - 1);
    let base = context.image_base;
    let bind = |ordinal: u64, addend: i64| -> Result<FixupTarget> {
        ensure!(
            ordinal < u64::from(context.imports),
            "bind ordinal {ordinal} is outside the {}-row import table",
            context.imports
        );
        Ok(FixupTarget::Bind {
            import: ordinal as u32,
            addend,
        })
    };
    let auth = |diversity_shift: u32| PointerAuth {
        diversity: bits(diversity_shift, 16) as u16,
        address_diversity: bits(diversity_shift + 16, 1) == 1,
        key: PacKey::from_bits(bits(diversity_shift + 17, 2)),
    };
    Ok(match pointer_format {
        format::ARM64E
        | format::ARM64E_KERNEL
        | format::ARM64E_USERLAND
        | format::ARM64E_FIRMWARE
        | format::ARM64E_USERLAND24 => {
            let next = bits(51, 11);
            let is_bind = bits(62, 1) == 1;
            let is_auth = bits(63, 1) == 1;
            let wide = pointer_format == format::ARM64E_USERLAND24;
            if is_bind {
                let ordinal = if wide { bits(0, 24) } else { bits(0, 16) };
                if is_auth {
                    (bind(ordinal, 0)?, Some(auth(32)), next)
                } else {
                    let addend = ((bits(32, 19) << 45) as i64) >> 45;
                    (bind(ordinal, addend)?, None, next)
                }
            } else if is_auth {
                // Authenticated rebase targets are always runtime offsets.
                let target = base
                    .checked_add(bits(0, 32))
                    .context("rebase target overflows")?;
                (
                    FixupTarget::Rebase { target, high8: 0 },
                    Some(auth(32)),
                    next,
                )
            } else {
                let offset = bits(0, 43);
                let target = if matches!(pointer_format, format::ARM64E | format::ARM64E_FIRMWARE) {
                    offset
                } else {
                    base.checked_add(offset)
                        .context("rebase target overflows")?
                };
                (
                    FixupTarget::Rebase {
                        target,
                        high8: bits(43, 8) as u8,
                    },
                    None,
                    next,
                )
            }
        }
        format::ARM64E_SHARED_CACHE => {
            let next = bits(52, 11);
            let target = base
                .checked_add(bits(0, 34))
                .context("rebase target overflows")?;
            if bits(63, 1) == 1 {
                let key = if bits(51, 1) == 1 {
                    PacKey::Da
                } else {
                    PacKey::Ia
                };
                (
                    FixupTarget::Rebase { target, high8: 0 },
                    Some(PointerAuth {
                        key,
                        diversity: bits(34, 16) as u16,
                        address_diversity: bits(50, 1) == 1,
                    }),
                    next,
                )
            } else {
                (
                    FixupTarget::Rebase {
                        target,
                        high8: bits(34, 8) as u8,
                    },
                    None,
                    next,
                )
            }
        }
        format::ARM64E_SEGMENTED => {
            let next = bits(51, 12);
            let index = bits(28, 4) as usize;
            let segment = context.commands.segments.get(index).with_context(|| {
                format!("segmented rebase names segment {index}, which does not exist")
            })?;
            let target = segment
                .vmaddr
                .checked_add(bits(0, 28))
                .context("rebase target overflows")?;
            let auth = (bits(63, 1) == 1).then(|| auth(32));
            (FixupTarget::Rebase { target, high8: 0 }, auth, next)
        }
        format::PTR_64 | format::PTR_64_OFFSET => {
            let next = bits(51, 12);
            if bits(63, 1) == 1 {
                (bind(bits(0, 24), bits(24, 8) as i64)?, None, next)
            } else {
                let offset = bits(0, 36);
                let target = if pointer_format == format::PTR_64 {
                    offset
                } else {
                    base.checked_add(offset)
                        .context("rebase target overflows")?
                };
                (
                    FixupTarget::Rebase {
                        target,
                        high8: bits(36, 8) as u8,
                    },
                    None,
                    next,
                )
            }
        }
        format::PTR_64_KERNEL_CACHE | format::X86_64_KERNEL_CACHE => {
            let next = bits(51, 12);
            let offset = bits(0, 30);
            let level = bits(30, 2) as u8;
            let auth = (bits(63, 1) == 1).then(|| auth(32));
            let target = if level == 0 {
                FixupTarget::Rebase {
                    target: base
                        .checked_add(offset)
                        .context("rebase target overflows")?,
                    high8: 0,
                }
            } else {
                FixupTarget::OtherImage { level, offset }
            };
            (target, auth, next)
        }
        format::PTR_32 => {
            let next = bits(26, 5);
            if bits(31, 1) == 1 {
                (bind(bits(0, 20), bits(20, 6) as i64)?, None, next)
            } else {
                let target = bits(0, 26);
                if target > u64::from(context.max_valid_pointer) {
                    // dyld: a non-pointer stored biased in the chain.
                    let bias = (0x0400_0000 + u64::from(context.max_valid_pointer)) / 2;
                    (
                        FixupTarget::NonPointer {
                            value: target.wrapping_sub(bias) & 0xffff_ffff,
                        },
                        None,
                        next,
                    )
                } else {
                    (FixupTarget::Rebase { target, high8: 0 }, None, next)
                }
            }
        }
        format::PTR_32_CACHE => {
            let target = base
                .checked_add(bits(0, 30))
                .context("rebase target overflows")?;
            (FixupTarget::Rebase { target, high8: 0 }, None, bits(30, 2))
        }
        format::PTR_32_FIRMWARE => (
            FixupTarget::Rebase {
                target: bits(0, 26),
                high8: 0,
            },
            None,
            bits(26, 6),
        ),
        other => bail!("pointer format {other} is not defined"),
    })
}

/// Decode one `DYLD_CHAINED_PTR_ARM64E_SHARED_CACHE` pointer, the layout
/// of dyld shared cache slide info v5, with runtime offsets from `base`.
/// Returns the target, the authentication and the `next` field (8-byte
/// stride).
pub(crate) fn decode_shared_cache_pointer(
    raw: u64,
    base: u64,
) -> Result<(FixupTarget, Option<PointerAuth>, u64)> {
    let commands = Commands {
        is_64: true,
        segments: Vec::new(),
        sections: Vec::new(),
        libraries: Vec::new(),
        regular_library_loads: Vec::new(),
        chained: None,
        dyld_info: None,
    };
    let context = ChainContext {
        commands: &commands,
        image_base: base,
        imports: 0,
        max_valid_pointer: 0,
    };
    decode_element(format::ARM64E_SHARED_CACHE, raw, &context)
}

/// File offset of the `width` bytes at unslid address `address`, inside
/// the file-backed part of `segment`.
fn file_offset(segment: &SegmentCommand, address: u64, width: u64) -> Option<u64> {
    let delta = address.checked_sub(segment.vmaddr)?;
    (delta.checked_add(width)? <= segment.filesize.min(segment.vmsize))
        .then(|| segment.fileoff.checked_add(delta))
        .flatten()
}

/// Bytes of one segment read in windows of at most 64 KiB.
struct Window {
    address: u64,
    bytes: Vec<u8>,
}

/// Walk one chain from `start` (unslid address) inside `segment`. Every
/// element must lie in `bounds` (its page, or its segment for firmware
/// chains) and in the segment's file bytes. `next` only moves forward, so
/// the walk ends.
#[allow(clippy::too_many_arguments)]
fn walk_chain(
    source: &Source<'_>,
    segment: &SegmentCommand,
    pointer_format: u16,
    start: u64,
    bounds: Range<u64>,
    context: &ChainContext<'_>,
    window: &mut Option<Window>,
    table: &mut FixupTable,
) -> Result<()> {
    const WINDOW_BYTES: u64 = 64 * 1024;
    let (stride, width) =
        format_stride_and_width(pointer_format).context("undefined pointer format")?;
    let width64 = u64::from(width);
    table.start_walk()?;
    let backed_end = segment
        .vmaddr
        .checked_add(segment.filesize.min(segment.vmsize))
        .context("segment end overflows")?;
    let end = bounds.end.min(backed_end);
    let mut location = start;
    loop {
        ensure!(
            location >= bounds.start
                && location
                    .checked_add(width64)
                    .is_some_and(|slot_end| slot_end <= end),
            "chain element at 0x{location:x} leaves its page or the segment's file bytes"
        );
        let inside = window.as_ref().is_some_and(|window| {
            location >= window.address
                && location + width64 <= window.address + window.bytes.len() as u64
        });
        if !inside {
            let length = (end - location).min(WINDOW_BYTES);
            let offset = file_offset(segment, location, length)
                .with_context(|| format!("chain element at 0x{location:x} has no file bytes"))?;
            *window = Some(Window {
                address: location,
                bytes: source.bytes(offset, length)?,
            });
        }
        let current = window.as_ref().expect("window read above");
        let index = (location - current.address) as usize;
        let raw = if width == 8 {
            u64_at(&current.bytes, index)
        } else {
            u32_at(&current.bytes, index).map(u64::from)
        }
        .context("chain element read")?;
        let (target, auth, next) = decode_element(pointer_format, raw, context)
            .with_context(|| format!("chain element at 0x{location:x}"))?;
        ensure!(
            table.fixups.len() < MAX_FIXUPS,
            "more than {MAX_FIXUPS} fixups; the rest were not read"
        );
        table.fixups.push(Fixup {
            location,
            width,
            format: pointer_format,
            target,
            auth,
        });
        if next == 0 {
            return Ok(());
        }
        location = location
            .checked_add(next * stride)
            .context("chain address overflows")?;
    }
}
fn chained(
    source: &Source<'_>,
    commands: &Commands,
    offset: u32,
    size: u32,
    table: &mut FixupTable,
) -> Result<()> {
    ensure!(
        u64::from(size) <= MAX_METADATA_BYTES,
        "payload exceeds {MAX_METADATA_BYTES} bytes"
    );
    let blob = source.bytes(u64::from(offset), u64::from(size))?;
    let header = |at: usize| u32_at(&blob, at).context("header truncated");
    let version = header(0)?;
    ensure!(version == 0, "fixups_version {version} is not 0");
    let starts_offset = header(4)? as usize;
    let imports_offset = header(8)? as usize;
    let symbols_offset = header(12)? as usize;
    let imports_count = header(16)?;
    let imports_format = header(20)?;
    let symbols_format = header(24)?;
    read_imports(
        &blob,
        u64::from(offset),
        commands,
        imports_offset,
        imports_count,
        imports_format,
        symbols_offset,
        symbols_format,
        table,
    )?;
    let context_imports = table.imports.len() as u32;
    let seg_count = u32_at(&blob, starts_offset).context("starts_in_image truncated")? as usize;
    ensure!(
        seg_count <= MAX_SEGMENTS,
        "starts_in_image declares {seg_count} segments"
    );
    if seg_count != commands.segments.len() {
        table.warn(format!(
            "starts_in_image declares {seg_count} segments, the load commands {}",
            commands.segments.len()
        ));
    }
    for index in 0..seg_count {
        let info = u32_at(&blob, starts_offset + 4 + index * 4)
            .context("seg_info_offset truncated")? as usize;
        if info == 0 {
            continue;
        }
        let result = (|| -> Result<()> {
            let at = starts_offset
                .checked_add(info)
                .context("starts_in_segment offset overflows")?;
            let size = u32_at(&blob, at).context("starts_in_segment truncated")? as usize;
            ensure!(
                size >= 22 && at.checked_add(size).is_some_and(|end| end <= blob.len()),
                "starts_in_segment size {size} is outside the payload"
            );
            let record = &blob[at..at + size];
            let page_size = u64::from(u16_at(record, 4).unwrap_or(0));
            let pointer_format = u16_at(record, 6).unwrap_or(0);
            let segment_offset = u64_at(record, 8).unwrap_or(0);
            let max_valid_pointer = u32_at(record, 16).unwrap_or(0);
            let page_count = usize::from(u16_at(record, 20).unwrap_or(0));
            let slots = (size - 22) / 2;
            ensure!(page_size != 0, "page_size is 0");
            ensure!(
                page_count <= slots,
                "page_count {page_count} exceeds the {slots} page_start entries"
            );
            let (stride, _) = format_stride_and_width(pointer_format)
                .with_context(|| format!("pointer_format {pointer_format} is not defined"))?;
            let segment = commands.segments.get(index).with_context(|| {
                format!("chained starts name segment {index}, which has no load command")
            })?;
            let segment_start = table
                .image_base
                .checked_add(segment_offset)
                .context("segment_offset overflows")?;
            if segment_start != segment.vmaddr {
                bail!(
                    "segment_offset 0x{segment_offset:x} disagrees with {} at 0x{:x}",
                    segment.name,
                    segment.vmaddr
                );
            }
            let context = ChainContext {
                commands,
                image_base: table.image_base,
                imports: context_imports,
                max_valid_pointer,
            };
            let entry = |slot: usize| u16_at(record, 22 + slot * 2).unwrap_or(START_NONE);
            let mut window = None;
            for page in 0..page_count {
                let start = entry(page);
                if start == START_NONE {
                    continue;
                }
                let page_address = segment_start
                    .checked_add(page as u64 * page_size)
                    .context("page address overflows")?;
                let page_end = page_address.saturating_add(page_size);
                let mut starts = Vec::new();
                if start & START_MULTI != 0 {
                    let mut overflow = usize::from(start & !START_MULTI);
                    loop {
                        ensure!(
                            overflow < slots,
                            "multi-start index {overflow} is outside the page_start array"
                        );
                        // Distinct chains start at distinct slots of the
                        // page: more starts than slots is a damaged list.
                        ensure!(
                            (starts.len() as u64) < page_size.div_ceil(stride),
                            "page {page} lists more chain starts than the page holds slots"
                        );
                        let value = entry(overflow);
                        starts.push(u64::from(value & !START_MULTI));
                        if value & START_MULTI != 0 {
                            break;
                        }
                        overflow += 1;
                    }
                } else {
                    starts.push(u64::from(start));
                }
                for offset in starts {
                    let result = walk_chain(
                        source,
                        segment,
                        pointer_format,
                        page_address + offset,
                        page_address..page_end,
                        &context,
                        &mut window,
                        table,
                    );
                    if let Err(error) = result {
                        if exhausted(table) {
                            return Err(error);
                        }
                        table.warn(format!("{} page {page}: {error:#}", segment.name));
                    }
                }
            }
            Ok(())
        })();
        if let Err(error) = result {
            table.warn(format!("chained starts of segment {index}: {error:#}"));
            if exhausted(table) {
                break;
            }
        }
    }
    Ok(())
}

/// Whether a bound on the rows or the walks of one image was reached, so
/// decoding stops.
fn exhausted(table: &FixupTable) -> bool {
    table.fixups.len() >= MAX_FIXUPS || table.walks >= MAX_CHAIN_WALKS
}

fn library_ordinal(raw: u64, bits: u32) -> i32 {
    // dyld: values above 0xF0 (0xFFF0) are the negative special ordinals.
    let max = (1_u64 << bits) - 1;
    if raw > max - 15 {
        raw as i32 - (max as i32 + 1)
    } else {
        raw as i32
    }
}

fn library_name(commands: &Commands, ordinal: i32) -> Option<String> {
    Some(match ordinal {
        0 => "(self)".to_owned(),
        -1 => "(main executable)".to_owned(),
        -2 => "(dynamic lookup)".to_owned(),
        -3 => "(weak lookup)".to_owned(),
        ordinal if ordinal > 0 => commands.libraries.get(ordinal as usize - 1)?.clone(),
        _ => return None,
    })
}

#[allow(clippy::too_many_arguments)]
fn read_imports(
    blob: &[u8],
    blob_offset: u64,
    commands: &Commands,
    imports_offset: usize,
    count: u32,
    imports_format: u32,
    symbols_offset: usize,
    symbols_format: u32,
    table: &mut FixupTable,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    ensure!(
        (count as usize) <= MAX_IMPORTS,
        "{count} imports exceed the {MAX_IMPORTS}-row bound"
    );
    let row = match imports_format {
        1 => 4,
        2 => 8,
        3 => 16,
        other => bail!("imports_format {other} is not defined"),
    };
    ensure!(
        imports_offset
            .checked_add(count as usize * row)
            .is_some_and(|end| end <= blob.len()),
        "the import table extends beyond the payload"
    );
    let pool = blob.get(symbols_offset..).unwrap_or(&[]);
    let names: Option<std::borrow::Cow<'_, [u8]>> = match symbols_format {
        0 => Some(pool.into()),
        1 => {
            let mut decoder = flate2::read::ZlibDecoder::new(pool).take(MAX_SYMBOL_POOL_BYTES + 1);
            let mut names = Vec::new();
            match decoder.read_to_end(&mut names) {
                Ok(_) if names.len() as u64 <= MAX_SYMBOL_POOL_BYTES => Some(names.into()),
                Ok(_) => {
                    table.warn("zlib-compressed import names exceed the decompression bound");
                    None
                }
                Err(error) => {
                    table.warn(format!("zlib-compressed import names: {error}"));
                    None
                }
            }
        }
        other => {
            table.status = FixupStatus::Partial;
            table.warn(format!(
                "symbols_format {other} is not defined: import names are unsupported"
            ));
            None
        }
    };
    let mut unnamed = 0_usize;
    for index in 0..count as usize {
        let at = imports_offset + index * row;
        let (ordinal, weak, name_offset, addend) = match imports_format {
            1 | 2 => {
                let raw = u64::from(u32_at(blob, at).context("import")?);
                let addend = if imports_format == 2 {
                    i64::from(u32_at(blob, at + 4).context("import")? as i32)
                } else {
                    0
                };
                (
                    library_ordinal(raw & 0xff, 8),
                    raw >> 8 & 1 == 1,
                    (raw >> 9) as usize,
                    addend,
                )
            }
            _ => {
                let raw = u64_at(blob, at).context("import")?;
                let addend = u64_at(blob, at + 8).context("import")? as i64;
                (
                    library_ordinal(raw & 0xffff, 16),
                    raw >> 16 & 1 == 1,
                    (raw >> 32) as usize,
                    addend,
                )
            }
        };
        let name = names
            .as_deref()
            .and_then(|names| c_name(names, name_offset));
        if name.is_none() && names.is_some() {
            unnamed += 1;
        }
        let library = library_name(commands, ordinal);
        let kept = name.as_ref().map_or(0, String::len) + library.as_ref().map_or(0, String::len);
        let (name, library) = if table.charge_names(kept) {
            (name, library)
        } else {
            (None, None)
        };
        table.imports.push(FixupImport {
            library_ordinal: ordinal,
            library,
            name,
            weak,
            addend,
            record_offset: blob_offset.checked_add(at as u64),
            opcode_tables: 0,
        });
    }
    if unnamed != 0 {
        table.warn(format!(
            "{unnamed} import names lie outside the name pool or are unterminated"
        ));
    }
    Ok(())
}

fn firmware(
    source: &Source<'_>,
    commands: &Commands,
    section: &SectionCommand,
    table: &mut FixupTable,
) -> Result<()> {
    ensure!(
        section.size >= 8 && section.size <= MAX_METADATA_BYTES,
        "section size {} is invalid",
        section.size
    );
    let bytes = source.bytes(u64::from(section.offset), section.size)?;
    let pointer_format = u32_at(&bytes, 0).context("truncated")?;
    let count = u32_at(&bytes, 4).context("truncated")?;
    ensure!(
        count <= MAX_FIRMWARE_STARTS && 8 + u64::from(count) * 4 <= bytes.len() as u64,
        "starts_count {count} exceeds the section"
    );
    let pointer_format = u16::try_from(pointer_format)
        .ok()
        .filter(|&format| format_stride_and_width(format).is_some())
        .with_context(|| format!("pointer_format {pointer_format} is not defined"))?;
    let context = ChainContext {
        commands,
        image_base: table.image_base,
        imports: 0,
        max_valid_pointer: u32::MAX,
    };
    let mut window = None;
    for index in 0..count as usize {
        let offset = u64::from(u32_at(&bytes, 8 + index * 4).context("truncated")?);
        let result = (|| -> Result<()> {
            let start = table
                .image_base
                .checked_add(offset)
                .context("chain start overflows")?;
            let segment = commands
                .segments
                .iter()
                .find(|segment| file_offset(segment, start, 1).is_some())
                .with_context(|| {
                    format!("chain start 0x{start:x} is outside file-backed segments")
                })?;
            // A firmware chain may cross pages: bound it by its segment.
            let end = segment.vmaddr + segment.filesize.min(segment.vmsize);
            walk_chain(
                source,
                segment,
                pointer_format,
                start,
                segment.vmaddr..end,
                &context,
                &mut window,
                table,
            )
        })();
        if let Err(error) = result {
            table.warn(format!("chain start {index}: {error:#}"));
            if exhausted(table) {
                break;
            }
        }
    }
    Ok(())
}

struct Opcodes<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Opcodes<'_> {
    fn byte(&mut self) -> Option<u8> {
        let byte = *self.bytes.get(self.at)?;
        self.at += 1;
        Some(byte)
    }

    fn uleb(&mut self) -> Result<u64> {
        use crate::leb128::LebError;
        let tail = self.bytes.get(self.at..).unwrap_or_default();
        match crate::leb128::uleb64(tail) {
            Ok((value, length)) => {
                self.at += length;
                Ok(value)
            }
            Err(LebError::Truncated) => bail!("truncated ULEB128"),
            Err(LebError::Overflow) => bail!("ULEB128 overflows 64 bits"),
        }
    }

    /// A signed LEB128 integer. One that does not fit 64 bits is an error:
    /// the shared reader refuses it, where this one used to cut the tenth
    /// byte down to its lowest bit.
    fn sleb(&mut self) -> Result<i64> {
        use crate::leb128::LebError;
        let tail = self.bytes.get(self.at..).unwrap_or_default();
        match crate::leb128::sleb64(tail) {
            Ok((value, length)) => {
                self.at += length;
                Ok(value)
            }
            Err(LebError::Truncated) => bail!("truncated SLEB128"),
            Err(LebError::Overflow) => bail!("SLEB128 overflows 64 bits"),
        }
    }

    fn c_string(&mut self) -> Result<String> {
        let tail = &self.bytes[self.at..];
        let end = tail
            .iter()
            .position(|&byte| byte == 0)
            .context("unterminated symbol name")?;
        self.at += end + 1;
        Ok(String::from_utf8_lossy(&tail[..end.min(MAX_NAME_BYTES)]).into_owned())
    }
}

fn opcodes(
    source: &Source<'_>,
    commands: &Commands,
    info: [(u32, u32); 4],
    table: &mut FixupTable,
) -> Result<()> {
    let pointer = if commands.is_64 { 8_u64 } else { 4 };
    let mut imports: BTreeMap<(i32, String, bool, i64), u32> = BTreeMap::new();
    for (index, (offset, size)) in info.into_iter().enumerate() {
        if size == 0 {
            continue;
        }
        let name = ["rebase", "bind", "weak bind", "lazy bind"][index];
        ensure!(
            u64::from(size) <= MAX_METADATA_BYTES,
            "{name} opcodes exceed {MAX_METADATA_BYTES} bytes"
        );
        let bytes = match source.bytes(u64::from(offset), u64::from(size)) {
            Ok(bytes) => bytes,
            Err(error) => {
                table.warn(format!("{name} opcodes: {error:#}"));
                continue;
            }
        };
        let result = if index == 0 {
            rebase_opcodes(source, commands, &bytes, pointer, table)
        } else {
            bind_opcodes(
                commands,
                &bytes,
                u64::from(offset),
                pointer,
                index,
                &mut imports,
                table,
            )
        };
        if let Err(error) = result {
            table.warn(format!("{name} opcodes: {error:#}"));
        }
    }
    Ok(())
}

fn opcode_location(
    commands: &Commands,
    segment: Option<usize>,
    offset: u64,
    width: u64,
) -> Result<u64> {
    let index = segment.context("no segment was set")?;
    let segment = commands
        .segments
        .get(index)
        .with_context(|| format!("segment {index} does not exist"))?;
    ensure!(
        offset
            .checked_add(width)
            .is_some_and(|end| end <= segment.vmsize),
        "offset 0x{offset:x} is outside segment {}",
        segment.name
    );
    // A segment may declare an address at the top of the address space;
    // the sum then wraps, and a wrapped location is no address.
    segment.vmaddr.checked_add(offset).with_context(|| {
        format!(
            "offset 0x{offset:x} in segment {} wraps the address space",
            segment.name
        )
    })
}

fn push_fixup(table: &mut FixupTable, fixup: Fixup) -> Result<()> {
    ensure!(
        table.fixups.len() < MAX_FIXUPS,
        "more than {MAX_FIXUPS} fixups; the rest were not read"
    );
    table.fixups.push(fixup);
    Ok(())
}

fn rebase_opcodes(
    source: &Source<'_>,
    commands: &Commands,
    bytes: &[u8],
    pointer: u64,
    table: &mut FixupTable,
) -> Result<()> {
    let mut stream = Opcodes { bytes, at: 0 };
    let mut kind = 0_u8;
    let mut segment = None;
    let mut offset = 0_u64;
    let mut steps = 0_usize;
    let rebase =
        |table: &mut FixupTable, segment: Option<usize>, offset: u64, kind: u8| -> Result<()> {
            let width = if kind == 1 { pointer } else { 4 };
            ensure!(matches!(kind, 1..=3), "rebase type {kind} is not defined");
            let location = opcode_location(commands, segment, offset, width)?;
            let index = segment.expect("checked by opcode_location");
            let segment = &commands.segments[index];
            // The stored bytes are the unslid pointer.
            let file = file_offset(segment, location, width)
                .with_context(|| format!("rebase slot 0x{location:x} has no file bytes"))?;
            let raw = source.bytes(file, width)?;
            let value = if width == 8 {
                u64_at(&raw, 0)
            } else {
                u32_at(&raw, 0).map(u64::from)
            }
            .context("rebase slot read")?;
            push_fixup(
                table,
                Fixup {
                    location,
                    width: width as u8,
                    format: 0,
                    target: FixupTarget::Rebase {
                        target: value,
                        high8: 0,
                    },
                    auth: None,
                },
            )
        };
    while let Some(byte) = stream.byte() {
        steps += 1;
        ensure!(
            steps <= MAX_OPCODE_STEPS,
            "more than {MAX_OPCODE_STEPS} opcodes"
        );
        let immediate = byte & 0x0f;
        match byte & 0xf0 {
            0x00 => return Ok(()),
            0x10 => kind = immediate,
            0x20 => {
                segment = Some(usize::from(immediate));
                offset = stream.uleb()?;
            }
            0x30 => offset = offset.wrapping_add(stream.uleb()?),
            0x40 => offset = offset.wrapping_add(u64::from(immediate) * pointer),
            0x50 | 0x60 => {
                let count = if byte & 0xf0 == 0x50 {
                    u64::from(immediate)
                } else {
                    stream.uleb()?
                };
                for _ in 0..count {
                    rebase(table, segment, offset, kind)?;
                    offset = offset.wrapping_add(pointer);
                }
            }
            0x70 => {
                rebase(table, segment, offset, kind)?;
                offset = offset.wrapping_add(stream.uleb()?).wrapping_add(pointer);
            }
            0x80 => {
                let count = stream.uleb()?;
                let skip = stream.uleb()?;
                for _ in 0..count {
                    rebase(table, segment, offset, kind)?;
                    offset = offset.wrapping_add(skip).wrapping_add(pointer);
                }
            }
            other => bail!("rebase opcode 0x{other:02x} is not defined"),
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bind_opcodes(
    commands: &Commands,
    bytes: &[u8],
    stream_offset: u64,
    pointer: u64,
    table_index: usize,
    imports: &mut BTreeMap<(i32, String, bool, i64), u32>,
    table: &mut FixupTable,
) -> Result<()> {
    let lazy = table_index == 3;
    let weak_table = table_index == 2;
    let stream_bit = [0, OPCODE_BIND, OPCODE_WEAK_BIND, OPCODE_LAZY_BIND][table_index];
    let mut stream = Opcodes { bytes, at: 0 };
    // Where the opcode that set the current symbol name starts.
    let mut symbol_at = 0_usize;
    let mut ordinal = if weak_table { -3 } else { 0_i32 };
    let mut symbol: Option<String> = None;
    let mut weak_import = false;
    let mut addend = 0_i64;
    let mut segment = None;
    let mut offset = 0_u64;
    let mut steps = 0_usize;
    let mut bind = |table: &mut FixupTable,
                    segment: Option<usize>,
                    offset: u64,
                    ordinal: i32,
                    symbol: &Option<String>,
                    symbol_at: usize,
                    weak: bool,
                    addend: i64|
     -> Result<()> {
        let name = symbol.clone().context("bind before a symbol name")?;
        let location = opcode_location(commands, segment, offset, pointer)?;
        let key = (ordinal, name.clone(), weak, addend);
        let import = match imports.get(&key) {
            Some(&index) => {
                if let Some(import) = table.imports.get_mut(index as usize) {
                    import.opcode_tables |= stream_bit;
                }
                index
            }
            None => {
                ensure!(table.imports.len() < MAX_IMPORTS, "too many distinct binds");
                // The name is held twice (row and map key), with the
                // library name: charged against the name budget.
                let library = library_name(commands, ordinal);
                ensure!(
                    table.charge_names(2 * name.len() + library.as_ref().map_or(0, String::len)),
                    "bound import names exceed {MAX_KEPT_NAME_BYTES} bytes"
                );
                let index = table.imports.len() as u32;
                table.imports.push(FixupImport {
                    library_ordinal: ordinal,
                    library,
                    name: Some(name),
                    weak,
                    addend,
                    record_offset: stream_offset.checked_add(symbol_at as u64),
                    opcode_tables: stream_bit,
                });
                imports.insert(key, index);
                index
            }
        };
        push_fixup(
            table,
            Fixup {
                location,
                width: pointer as u8,
                format: 0,
                target: FixupTarget::Bind { import, addend: 0 },
                auth: None,
            },
        )
    };
    while let Some(byte) = stream.byte() {
        steps += 1;
        ensure!(
            steps <= MAX_OPCODE_STEPS,
            "more than {MAX_OPCODE_STEPS} opcodes"
        );
        let immediate = byte & 0x0f;
        match byte & 0xf0 {
            // DONE ends a regular table; the lazy table separates entries with it.
            0x00 if lazy => continue,
            0x00 => return Ok(()),
            0x10 => ordinal = i32::from(immediate),
            0x20 => {
                ordinal = i32::try_from(stream.uleb()?).context("library ordinal")?;
            }
            0x30 => {
                ordinal = if immediate == 0 {
                    0
                } else {
                    i32::from((0xf0 | immediate) as i8)
                };
            }
            0x40 => {
                symbol_at = stream.at - 1;
                symbol = Some(stream.c_string()?);
                weak_import = immediate & 1 != 0;
            }
            0x50 => {
                ensure!(immediate == 1, "bind type {immediate} is not a pointer");
            }
            0x60 => addend = stream.sleb()?,
            0x70 => {
                segment = Some(usize::from(immediate));
                offset = stream.uleb()?;
            }
            0x80 => offset = offset.wrapping_add(stream.uleb()?),
            0x90 => {
                bind(
                    table,
                    segment,
                    offset,
                    ordinal,
                    &symbol,
                    symbol_at,
                    weak_import,
                    addend,
                )?;
                offset = offset.wrapping_add(pointer);
            }
            0xa0 => {
                bind(
                    table,
                    segment,
                    offset,
                    ordinal,
                    &symbol,
                    symbol_at,
                    weak_import,
                    addend,
                )?;
                offset = offset.wrapping_add(stream.uleb()?).wrapping_add(pointer);
            }
            0xb0 => {
                bind(
                    table,
                    segment,
                    offset,
                    ordinal,
                    &symbol,
                    symbol_at,
                    weak_import,
                    addend,
                )?;
                offset = offset
                    .wrapping_add(u64::from(immediate) * pointer)
                    .wrapping_add(pointer);
            }
            0xc0 => {
                let count = stream.uleb()?;
                let skip = stream.uleb()?;
                for _ in 0..count {
                    bind(
                        table,
                        segment,
                        offset,
                        ordinal,
                        &symbol,
                        symbol_at,
                        weak_import,
                        addend,
                    )?;
                    offset = offset.wrapping_add(skip).wrapping_add(pointer);
                }
            }
            0xd0 => {
                table.status = FixupStatus::Unsupported;
                bail!("BIND_OPCODE_THREADED (pre-chained-fixup arm64e binds) is unsupported");
            }
            other => bail!("bind opcode 0x{other:02x} is not defined"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod leb_tests {
    use super::Opcodes;

    #[test]
    fn a_sleb_that_does_not_fit_64_bits_is_refused() {
        // Finding 2-L12: the tenth byte carries bit 63 and the sign; 0x41
        // there used to be cut down to its lowest bit and returned.
        let bytes = [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x41];
        assert!(
            Opcodes {
                bytes: &bytes,
                at: 0
            }
            .sleb()
            .is_err()
        );
        let min = [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x7f];
        assert_eq!(Opcodes { bytes: &min, at: 0 }.sleb().unwrap(), i64::MIN);
        assert_eq!(
            Opcodes {
                bytes: &[0x7f],
                at: 0
            }
            .sleb()
            .unwrap(),
            -1
        );
        assert!(
            Opcodes {
                bytes: &[0x80],
                at: 0
            }
            .sleb()
            .is_err()
        );
        assert!(
            Opcodes {
                bytes: &[0x80; 11],
                at: 0
            }
            .sleb()
            .is_err()
        );
    }
}

#[cfg(test)]
#[path = "../tests/fixtures/macho_fixups/builder.rs"]
mod test_builder;

#[cfg(test)]
mod tests {
    use super::test_builder::{self as builder, Fixups, Import, SegmentStarts};
    use crate::image::Image;

    const BASE: u64 = 0x1_0000_0000;

    /// The static table reads of the image module: the legacy read keeps
    /// refusing every image with chained fixups; the read of unreleased
    /// profiles accepts a table the decoded fixups prove dyld leaves alone.
    #[test]
    fn dispatch_tables_of_chained_fixup_images_are_readable() {
        let starts = SegmentStarts {
            page_size: 0x4000,
            pointer_format: super::format::ARM64E_USERLAND24,
            segment_offset: builder::DATA,
            max_valid_pointer: 0,
            page_count: 1,
            page_starts: vec![0],
        };
        let blob = builder::chained(
            &[None, Some(starts), None],
            1,
            &[Import::Plain(1, false, 1)],
            0,
            b"\0_first\0",
        );
        // A rebase (dyld_chained_ptr_arm64e_rebase: target 0x1000) in the
        // data segment, and a four-row table of 32-bit offsets in
        // __TEXT,__const.
        let mut slots = vec![builder::slot64(builder::DATA, 0x1000)];
        for (row, value) in [0x10_u32, 0x20, 0x30, 0x40].into_iter().enumerate() {
            slots.push(builder::slot32(builder::TEXT_CONST + 4 * row as u64, value));
        }
        let bytes = builder::image(
            builder::CPU_TYPE_ARM64,
            builder::ARM64E_PAC00,
            BASE,
            Fixups::Chained(blob),
            &slots,
        );
        let directory =
            std::env::temp_dir().join(format!("zword-fixup-table-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("table.dylib");
        std::fs::write(&path, &bytes).unwrap();
        let image = Image::open(&path).unwrap();
        let table = BASE + builder::TEXT_CONST;
        let legacy = image.read_static_jump_table(table, 16).unwrap_err();
        assert!(
            format!("{legacy:#}").contains("chained fixups"),
            "{legacy:#}"
        );
        let (offset, read) = image.read_static_dispatch_table(table, 16).unwrap();
        assert_eq!(offset, builder::TEXT_CONST);
        assert_eq!(read, bytes[0x2000..0x2010]);
        // A table inside the instruction section, where clang places
        // arm64e's hardened jump tables: a dispatch read only.
        let in_code = BASE + builder::CODE + 0x100;
        assert!(image.read_static_jump_table(in_code, 8).is_err());
        let (offset, read) = image.read_static_dispatch_table(in_code, 8).unwrap();
        assert_eq!(offset, builder::CODE + 0x100);
        assert_eq!(read, bytes[0x1100..0x1108]);
        // The data segment is writable: still refused.
        assert!(
            image
                .read_static_dispatch_table(BASE + builder::DATA, 8)
                .is_err()
        );
        drop(image);
        let _ = std::fs::remove_dir_all(&directory);
    }

    /// A dynamic linker image (`MH_DYLINKER`, dyld itself) has its dispatch
    /// tables read only under a Mach-O arm64 analysis of
    /// `AnalysisProfile::Current` (`callee_keeps::Setting::dylinker_tables`,
    /// sweeps from v178), with the same checks as any image: a table in
    /// read-only code is read, one in the writable data segment is not.
    #[test]
    fn dispatch_tables_of_a_dynamic_linker_need_the_dylinker_setting() {
        use crate::analysis::{AnalysisProfile, callee_keeps};
        let starts = SegmentStarts {
            page_size: 0x4000,
            pointer_format: super::format::ARM64E_USERLAND24,
            segment_offset: builder::DATA,
            max_valid_pointer: 0,
            page_count: 1,
            page_starts: vec![0],
        };
        let blob = builder::chained(
            &[None, Some(starts), None],
            1,
            &[Import::Plain(1, false, 1)],
            0,
            b"\0_first\0",
        );
        let mut bytes = builder::image(
            builder::CPU_TYPE_ARM64,
            builder::ARM64E_PAC00,
            BASE,
            Fixups::Chained(blob),
            &[builder::slot64(builder::DATA, 0x1000)],
        );
        // MH_DYLINKER in place of the builder's MH_DYLIB.
        assert_eq!(bytes[12..16], 6_u32.to_le_bytes());
        bytes[12..16].copy_from_slice(&7_u32.to_le_bytes());
        let directory =
            std::env::temp_dir().join(format!("zword-fixup-dylinker-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("dyld");
        std::fs::write(&path, &bytes).unwrap();
        let image = Image::open(&path).unwrap();
        let in_code = BASE + builder::CODE + 0x100;
        let setting = |dylinker_tables| callee_keeps::Setting {
            profile: AnalysisProfile::Current,
            system_summaries: true,
            auth_slots: true,
            dylinker_tables,
        };
        assert!(image.read_static_dispatch_table(in_code, 8).is_err());
        {
            let _scope = callee_keeps::enter(Some(setting(false)));
            assert!(image.read_static_dispatch_table(in_code, 8).is_err());
        }
        {
            let _scope = callee_keeps::enter(Some(setting(true)));
            let (offset, read) = image.read_static_dispatch_table(in_code, 8).unwrap();
            assert_eq!(offset, builder::CODE + 0x100);
            assert_eq!(read, bytes[0x1100..0x1108]);
            assert!(
                image
                    .read_static_dispatch_table(BASE + builder::DATA, 8)
                    .is_err()
            );
            // The legacy read never accepts it.
            assert!(image.read_static_jump_table(in_code, 8).is_err());
        }
        assert!(image.read_static_dispatch_table(in_code, 8).is_err());
        drop(image);
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn fixup_section_tracks_sg_read_only_flag() {
        let mut bytes = vec![0u8; 4096];
        // Mach-O 64 header (MH_MAGIC_64, CPU_TYPE_ARM64, ncmds = 2, sizeofcmds = 2 * 152)
        bytes[0..4].copy_from_slice(&0xfeed_facf_u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&0x0100_000c_u32.to_le_bytes());
        bytes[12..16].copy_from_slice(&6_u32.to_le_bytes());
        bytes[16..20].copy_from_slice(&2_u32.to_le_bytes());
        bytes[20..24].copy_from_slice(&(2_u32 * 152).to_le_bytes());

        let write_seg_sect = |buf: &mut [u8], seg: &[u8], sect: &[u8], vm: u64, flags: u32| {
            buf[0..4].copy_from_slice(&0x19_u32.to_le_bytes()); // LC_SEGMENT_64
            buf[4..8].copy_from_slice(&152_u32.to_le_bytes());
            buf[8..8 + seg.len()].copy_from_slice(seg);
            buf[24..32].copy_from_slice(&vm.to_le_bytes());
            buf[32..40].copy_from_slice(&0x1000_u64.to_le_bytes());
            buf[56..60].copy_from_slice(&3_u32.to_le_bytes()); // maxprot
            buf[60..64].copy_from_slice(&3_u32.to_le_bytes()); // initprot
            buf[64..68].copy_from_slice(&1_u32.to_le_bytes()); // nsects
            buf[68..72].copy_from_slice(&flags.to_le_bytes());

            let s = &mut buf[72..152];
            s[0..sect.len()].copy_from_slice(sect);
            s[16..16 + seg.len()].copy_from_slice(seg);
            s[32..40].copy_from_slice(&vm.to_le_bytes());
            s[40..48].copy_from_slice(&0x100_u64.to_le_bytes());
        };
        write_seg_sect(
            &mut bytes[32..32 + 152],
            b"__DATA_CONST",
            b"__const",
            0x1_0000_4000,
            super::SG_READ_ONLY,
        );
        write_seg_sect(
            &mut bytes[32 + 152..32 + 304],
            b"__DATA",
            b"__data",
            0x1_0000_8000,
            0,
        );

        let table = super::decode_bytes(&bytes);
        let const_sect = table
            .sections
            .iter()
            .find(|s| s.segment == "__DATA_CONST" && s.name == "__const")
            .expect("__DATA_CONST,__const");
        assert!(const_sect.segment_read_only);
        let data_sect = table
            .sections
            .iter()
            .find(|s| s.segment == "__DATA" && s.name == "__data")
            .expect("__DATA,__data");
        assert!(!data_sect.segment_read_only);
    }
}
