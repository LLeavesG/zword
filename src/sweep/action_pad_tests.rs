//! Mach-O arm64 landing pads with catch actions: sweep profiles v93 and v94
//! decode them, v87 and v90 keep the cleanup-only traversal, and both stay
//! readable and resumable in one store.
//!
//! The fixture is linked by a real toolchain from
//! `tests/fixtures/macho_catch/lld-arm64-catch.cpp`:
//!
//! ```text
//! _only_from_catch   0x100000518   called at 0x10000055c (catch of _guarded)
//!                                  and 0x100000614 (catch of _both)
//! _guarded           0x100000530   landing pad 0x100000554, action: catch
//! _cleaned           0x10000056c   landing pad 0x1000005a4, no action
//! __ZN5GuardD1Ev     0x1000005b8   called at 0x1000005ac (cleanup of _cleaned)
//!                                  and 0x100000628 (cleanup path of _both's pad)
//! _both              0x1000005bc   landing pad 0x1000005f8, action: catch, cleanup
//! ```

use std::collections::BTreeMap;

use super::*;
use crate::references::{self, ReferenceKind, ReferenceStatus};
use crate::store::{read_function_page_artifact, snapshot_input};

const FIXTURE: &[u8] = include_bytes!("../../tests/fixtures/macho_catch/lld-arm64-catch");
const ONLY_FROM_CATCH: u64 = 0x1_0000_0518;
const GUARDED: u64 = 0x1_0000_0530;
const GUARDED_PAD: u64 = 0x1_0000_0554;
const GUARDED_CATCH_CALL: u64 = 0x1_0000_055c;
const CLEANED: u64 = 0x1_0000_056c;
const GUARD_DESTRUCTOR: u64 = 0x1_0000_05b8;
const BOTH: u64 = 0x1_0000_05bc;
const BOTH_PAD: u64 = 0x1_0000_05f8;
const BOTH_CATCH_CALL: u64 = 0x1_0000_0614;
const BOTH_CLEANUP_CALL: u64 = 0x1_0000_0628;
const V27: &str = concat!(identity_version!(), "+reachable-disassembly-v27");
const V32: &str = concat!(identity_version!(), "+reachable-disassembly-v32");

struct Store {
    root: PathBuf,
    binary_id: String,
    snapshot: PathBuf,
}

impl Store {
    fn import(bytes: &[u8]) -> Self {
        let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        #[cfg(windows)]
        let base = std::path::PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap());
        #[cfg(not(windows))]
        let base = std::env::temp_dir();
        let root = base.join(format!(
            "zword-action-pads-{}-{now}-{serial}",
            std::process::id()
        ));
        #[cfg(windows)]
        crate::windows_path_trust::windows_profile::preflight_confidential_directory(&root)
            .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
        }
        #[cfg(not(unix))]
        fs::create_dir(&root).unwrap();
        #[cfg(windows)]
        crate::windows_path_trust::windows_profile::admit_or_protect_empty_confidential_directory(
            &root,
        )
        .unwrap();
        let source = root.join("fixture");
        fs::write(&source, bytes).unwrap();
        let snapshot = snapshot_input(&source, &root, 1 << 20).unwrap();
        Self {
            root,
            binary_id: snapshot.binary_id,
            snapshot: snapshot.path,
        }
    }

    fn prepare_as(&self, name: &str) -> Result<SweepProgress> {
        prepare_sweep_profile(
            &self.root,
            &self.binary_id,
            DiscoveryLimits::default(),
            profile(name),
            Some(&self.snapshot),
            || {
                ImageSource::resolve_in_store(&self.root, &self.snapshot)
                    .map(SweepPlanImage::Stored)
            },
        )
    }

    /// A plan of `name`'s newest key, as new sweeps planned it.
    fn prepare_newest(&self, name: &str) -> Result<SweepProgress> {
        prepare_sweep_profile(
            &self.root,
            &self.binary_id,
            DiscoveryLimits::default(),
            newest_key(profile(name)),
            Some(&self.snapshot),
            || {
                ImageSource::resolve_in_store(&self.root, &self.snapshot)
                    .map(SweepPlanImage::Stored)
            },
        )
    }

    fn finish(&self, sweep: &str) -> Result<SweepProgress> {
        loop {
            let progress = run_sweep_slice(&self.root, &self.binary_id, sweep, 32)?;
            if progress.pending == 0 {
                return Ok(progress);
            }
        }
    }

    fn rows(&self, sweep: &str) -> Result<BTreeMap<u64, SweepResult>> {
        Ok(read_sweep_page(&self.root, &self.binary_id, sweep, 0, 64)?
            .entries
            .into_iter()
            .filter_map(|row| Some((row.candidate.address, row.result?)))
            .collect())
    }

    fn graph(&self, row: &SweepResult) -> Result<crate::store::FunctionPage> {
        read_function_page_artifact(
            &self.root,
            &self.binary_id,
            row.address,
            0,
            64,
            row.graph_artifact_id.as_deref(),
        )
    }

    fn references(&self, index: &str, target: u64) -> Result<references::ReferencePage> {
        references::page(&self.root, &self.binary_id, index, target, 0, 16)
    }

    fn make_writable(&self) {
        if let Ok(metadata) = self.snapshot.metadata() {
            let mut permissions = metadata.permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            permissions.set_readonly(false);
            let _ = fs::set_permissions(&self.snapshot, permissions);
        }
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        self.make_writable();
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// The fixture with its `LC_BUILD_VERSION` platform changed from macOS to
/// iOS: not a desktop executable, so it takes the v87 and v93 profiles.
fn mobile_fixture() -> Vec<u8> {
    let mut bytes = FIXTURE.to_vec();
    let commands = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let mut at = 32;
    for _ in 0..commands {
        let command = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let size = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        if command == object::macho::LC_BUILD_VERSION.0 {
            assert_eq!(bytes[at + 8..at + 12], 1_u32.to_le_bytes());
            bytes[at + 8..at + 12].copy_from_slice(&2_u32.to_le_bytes());
            return bytes;
        }
        at += size;
    }
    panic!("the fixture has no LC_BUILD_VERSION");
}

fn sources(page: &references::ReferencePage) -> Vec<(u64, u64)> {
    page.references
        .iter()
        .map(|row| {
            assert_eq!(row.kind, ReferenceKind::Call);
            (row.source, row.function_address)
        })
        .collect()
}

/// One class of Mach-O arm64 input: the profile it took before, and the one
/// that decodes action pads.
fn check_class(bytes: &[u8], earlier: &str, action_pads: &str, default: &str) -> Result<()> {
    let store = Store::import(bytes);
    let limits = DiscoveryLimits::default();
    let (root, binary) = (&store.root, &store.binary_id);

    // An earlier sweep, interrupted after two functions.
    let old = store.prepare_as(earlier)?;
    assert_eq!(old.sweep_id, profile_id_for(limits, &profile(earlier))?);
    let interrupted = run_sweep_slice(root, binary, &old.sweep_id, 2)?;
    assert!(interrupted.pending > 0);

    // The latest sweep is separate from the action-pad profile in the same
    // store.
    let default_id = profile_id_for(limits, &profile(default))?;
    assert_ne!(default_id, profile_id_for(limits, &profile(action_pads))?);
    let new = store.prepare_as(action_pads)?;
    assert_eq!(new.sweep_id, profile_id_for(limits, &profile(action_pads))?);
    assert_ne!(new.sweep_id, old.sweep_id);
    assert_eq!(new.candidate_count, old.candidate_count);
    let finished = store.finish(&new.sweep_id)?;
    assert_eq!(finished.failed, 0);

    // The earlier sweep resumes under its own profile, and its rows are the
    // ones an uninterrupted earlier sweep stores.
    assert_eq!(store.prepare_as(earlier)?.sweep_id, old.sweep_id);
    let resumed = store.finish(&old.sweep_id)?;
    assert_eq!(resumed.failed, 0);
    let alone = Store::import(bytes);
    let alone_sweep = alone.prepare_as(earlier)?;
    assert_eq!(alone_sweep.sweep_id, old.sweep_id);
    alone.finish(&alone_sweep.sweep_id)?;
    let old_rows = store.rows(&old.sweep_id)?;
    let alone_rows = alone.rows(&alone_sweep.sweep_id)?;
    assert_eq!(old_rows.len(), alone_rows.len());
    for (address, row) in &old_rows {
        let other = &alone_rows[address];
        assert_eq!(row.status, other.status, "0x{address:x}");
        assert_eq!(
            row.graph_artifact_id, other.graph_artifact_id,
            "0x{address:x}"
        );
        assert_eq!(
            row.decompilation_artifact_id, other.decompilation_artifact_id,
            "0x{address:x}"
        );
    }

    let new_rows = store.rows(&new.sweep_id)?;
    assert_eq!(new_rows.len(), old_rows.len());
    for (address, row) in &new_rows {
        // No function changes its state because its handlers are decoded.
        assert_eq!(row.status, old_rows[address].status, "0x{address:x}");
        // Every graph is pinned under its own analyzer, and both pins read.
        assert_ne!(row.graph_artifact_id, old_rows[address].graph_artifact_id);
        assert_eq!(store.graph(row)?.analyzer_version, V32);
        assert_eq!(store.graph(&old_rows[address])?.analyzer_version, V27);
    }

    // The earlier graph of `guarded`: the catch row is evidence, its pad is
    // not decoded, and the evidence says the detached blocks are partial.
    let old_guarded = store.graph(&old_rows[&GUARDED])?;
    let old_evidence = old_guarded.exception_cleanup.as_ref().unwrap();
    assert_eq!(old_guarded.block_count, old_evidence.ordinary_block_count);
    assert_eq!(old_evidence.status, AnalysisStatus::Partial);
    assert!(old_evidence.call_targets.is_empty());

    // The new graph: the same observed rows, and the handler as detached
    // blocks after the ordinary ones.
    let guarded = store.graph(&new_rows[&GUARDED])?;
    let evidence = guarded.exception_cleanup.as_ref().unwrap();
    assert_eq!(evidence.call_sites, old_evidence.call_sites);
    assert_eq!(evidence.lsda_file_offset, old_evidence.lsda_file_offset);
    assert_eq!(evidence.descriptor_bytes, old_evidence.descriptor_bytes);
    assert_eq!(
        evidence.macho_lsda_type_table,
        old_evidence.macho_lsda_type_table
    );
    let personality = &evidence.macho_lsda_type_table.as_ref().unwrap().personality;
    assert_eq!(personality.name, "___gxx_personality_v0");
    let catch_row = evidence
        .call_sites
        .iter()
        .find(|row| row.landing_pad == Some(GUARDED_PAD))
        .context("the catch row of guarded")?;
    assert!(catch_row.action.is_some());
    // The row's bytes are the file's, at the offset the evidence names.
    let at = catch_row.file_offset as usize;
    let raw = &bytes[at..at + catch_row.bytes.len() / 2];
    let hex: String = raw.iter().map(|byte| format!("{byte:02x}")).collect();
    assert_eq!(hex, catch_row.bytes);
    assert_eq!(evidence.status, AnalysisStatus::Complete);
    assert!(evidence.call_targets.contains(&ONLY_FROM_CATCH));
    assert_eq!(evidence.ordinary_block_count, old_guarded.block_count);
    assert_eq!(
        guarded.blocks[..evidence.ordinary_block_count]
            .iter()
            .map(|block| block.start)
            .collect::<Vec<_>>(),
        old_guarded
            .blocks
            .iter()
            .map(|block| block.start)
            .collect::<Vec<_>>()
    );
    let detached = &guarded.blocks[evidence.ordinary_block_count..];
    assert_eq!(detached[0].start, GUARDED_PAD);
    assert!(detached.iter().any(|block| {
        block
            .instructions
            .iter()
            .any(|record| record.address == GUARDED_CATCH_CALL && record.flow == "call")
    }));
    // The function is partial for the reason it was partial before.
    for page in [&old_guarded, &guarded] {
        assert_eq!(page.status, "partial");
        assert_eq!(
            page.warnings,
            ["Mach-O exception catch and filter actions are unmodeled"]
        );
    }
    // A function with a cleanup-only pad has the same blocks under both.
    let old_cleaned = store.graph(&old_rows[&CLEANED])?;
    let cleaned = store.graph(&new_rows[&CLEANED])?;
    assert_eq!(
        serde_json::to_value(&old_cleaned.blocks)?,
        serde_json::to_value(&cleaned.blocks)?
    );
    assert_eq!(old_cleaned.warnings, cleaned.warnings);
    assert_eq!(
        serde_json::to_value(&old_cleaned.exception_cleanup)?,
        serde_json::to_value(&cleaned.exception_cleanup)?
    );

    // The index of the earlier sweep has no caller of the function only the
    // handlers call, and its answer says that this proves nothing.
    let old_index = references::build(root, binary, &old.sweep_id)?;
    let missing = store.references(&old_index.index_id, ONLY_FROM_CATCH)?;
    assert_eq!(missing.total, 0);
    assert!(matches!(missing.status, ReferenceStatus::Partial));
    assert!(
        missing
            .incomplete
            .iter()
            .any(|reason| reason.contains("partial"))
    );
    assert!(missing.note.unwrap().contains("not evidence"));
    assert_eq!(
        sources(&store.references(&old_index.index_id, GUARD_DESTRUCTOR)?),
        [
            (0x1_0000_058c, CLEANED),
            (0x1_0000_05ac, CLEANED),
            (0x1_0000_05e0, BOTH)
        ]
    );

    // The index of the new sweep has both handler calls, each pinned to the
    // graph that holds the handler and its LSDA rows.
    let index = references::build(root, binary, &new.sweep_id)?;
    assert_ne!(index.index_id, old_index.index_id);
    let callers = store.references(&index.index_id, ONLY_FROM_CATCH)?;
    assert_eq!(
        sources(&callers),
        [(GUARDED_CATCH_CALL, GUARDED), (BOTH_CATCH_CALL, BOTH)]
    );
    assert_eq!(
        callers.references[0].graph_artifact_id,
        new_rows[&GUARDED].graph_artifact_id.clone().unwrap()
    );
    assert_eq!(callers.references[0].bytes, "efffff97");
    let both = store.graph(&new_rows[&BOTH])?;
    let both_evidence = both.exception_cleanup.as_ref().unwrap();
    assert!(
        both_evidence
            .call_sites
            .iter()
            .any(|row| row.landing_pad == Some(BOTH_PAD) && row.action.is_some())
    );
    // The cleanup path behind the same pad is indexed with it.
    assert_eq!(
        sources(&store.references(&index.index_id, GUARD_DESTRUCTOR)?),
        [
            (0x1_0000_058c, CLEANED),
            (0x1_0000_05ac, CLEANED),
            (0x1_0000_05e0, BOTH),
            (BOTH_CLEANUP_CALL, BOTH)
        ]
    );
    // Still partial, and the answer says why even when it has rows.
    assert!(matches!(callers.status, ReferenceStatus::Partial));
    assert!(!callers.incomplete.is_empty());
    assert!(callers.note.unwrap().contains("there may be more"));

    // With the input withdrawn, the store reopens the newer plan, and the
    // earlier one still reads and resumes by its own ID.
    store.make_writable();
    fs::remove_file(&store.snapshot)?;
    assert!(open_snapshot(root, binary).is_err());
    assert_eq!(prepare_sweep(root, binary, limits)?.sweep_id, new.sweep_id);
    assert_eq!(store.rows(&old.sweep_id)?.len(), old_rows.len());
    assert_eq!(sweep_progress(root, binary, &old.sweep_id)?.pending, 0);
    assert_eq!(store.graph(&old_rows[&GUARDED])?.analyzer_version, V27);
    Ok(())
}

#[test]
fn desktop_macho_action_pads_are_decoded_from_v94_and_v90_stays_as_it_was() -> Result<()> {
    assert!(thin_macho_aes_sweep_header(FIXTURE));
    // v99 keeps v94's graphs and renders v94's dispatcher's readable twin;
    // v97 added readable and system semantics for this class.
    check_class(
        FIXTURE,
        MACHO_AARCH64_AES_SWEEP_PROFILE,
        MACHO_READABLE_SWEEP_PROFILE,
        THIN_MACHO_AARCH64_SYSTEM_SWEEP_PROFILE,
    )
}

#[test]
fn v99_keeps_the_key_of_v94_but_its_semantics() {
    let v94 = profile(MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE);
    let v99 = profile(MACHO_READABLE_SWEEP_PROFILE);
    assert!(MACHO_READABLE_SWEEP_PROFILE.ends_with("+image-sweep-v99"));
    assert!(is_sealed_profile(MACHO_READABLE_SWEEP_PROFILE));
    let readable = semantic_profiles::profile(v99.semantic_profile).unwrap();
    assert!(readable.is_readable());
    assert_eq!(
        semantic_profiles::without_readable(readable).id,
        v94.semantic_profile
    );
    let mut expected = v94;
    expected.name = v99.name.clone();
    expected.semantic_profile = v99.semantic_profile;
    assert_eq!(v99, expected);
}

#[test]
fn other_macho_action_pads_are_decoded_from_v93_and_v87_stays_as_it_was() -> Result<()> {
    let bytes = mobile_fixture();
    assert!(!thin_macho_aes_sweep_header(&bytes));
    check_class(
        &bytes,
        MACHO_DARWIN_STACK_CHECK_X12_SWEEP_PROFILE,
        MACHO_ACTION_PAD_SWEEP_PROFILE,
        MACHO_AARCH64_SYSTEM_SWEEP_PROFILE,
    )
}

#[test]
fn action_pad_profiles_keep_the_keys_of_the_profiles_they_follow() {
    for (earlier, action_pads) in [
        (
            MACHO_DARWIN_STACK_CHECK_X12_SWEEP_PROFILE,
            MACHO_ACTION_PAD_SWEEP_PROFILE,
        ),
        (
            MACHO_AARCH64_AES_SWEEP_PROFILE,
            MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE,
        ),
    ] {
        let mut expected = profile(earlier);
        expected.name = action_pads.to_owned();
        assert_eq!(profile(action_pads), expected);
        assert!(is_sealed_profile(action_pads));
    }
    assert!(MACHO_ACTION_PAD_SWEEP_PROFILE.ends_with("+image-sweep-v93"));
    assert!(MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE.ends_with("+image-sweep-v94"));
}

#[test]
fn current_profiles_keep_system_semantics_and_use_new_analyzer_pins() -> Result<()> {
    let limits = DiscoveryLimits::default();
    for (bytes, action_pads, system, current) in [
        (
            FIXTURE.to_vec(),
            MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE,
            THIN_MACHO_AARCH64_SYSTEM_SWEEP_PROFILE,
            THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
        ),
        (
            mobile_fixture(),
            MACHO_ACTION_PAD_SWEEP_PROFILE,
            MACHO_AARCH64_SYSTEM_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
        ),
    ] {
        let earlier = profile(action_pads);
        let system_key = profile(system);
        let current_key = profile(current);
        assert_eq!(
            system_key.ir_schema_version,
            crate::ir::AARCH64_SYSTEM_IR_SCHEMA_VERSION
        );
        assert_ne!(system_key.semantic_profile, earlier.semantic_profile);
        assert_eq!(system_key.function_limits, earlier.function_limits);
        assert_eq!(system_key.ssa_schema_version, earlier.ssa_schema_version);
        let mut expected_current = system_key.clone();
        expected_current.name = current.to_owned();
        assert_eq!(current_key, expected_current);
        assert!(is_sealed_profile(system) && is_sealed_profile(current));

        let store = Store::import(&bytes);
        let old = store.prepare_as(system)?;
        let default = prepare_sweep(&store.root, &store.binary_id, limits)?;
        // Both plan v183 now (v181 and earlier sweeps before), with the
        // discovery of v143; those keep their ids.
        assert_eq!(
            default.sweep_id,
            profile_id_for(
                limits,
                &with_native_cleanups(with_frame_arrays(with_table_literals(with_slot_types(
                    with_tail_jumps(with_arm_operands(with_expressions(newest_key(profile(
                        MACHO_BRANCH_PROOFS_SWEEP_PROFILE
                    )))))
                ))))
            )?
        );
        assert_ne!(
            default.sweep_id,
            profile_id_for(limits, &latest_semantic_key(current_key))?
        );
        let interrupted = run_sweep_slice(&store.root, &store.binary_id, &old.sweep_id, 2)?;
        assert!(interrupted.pending > 0);
        let previous = store.prepare_newest(MACHO_SIMD_CONVERSIONS_SWEEP_PROFILE)?;
        assert_ne!(previous.sweep_id, default.sweep_id);
        assert_eq!(store.finish(&previous.sweep_id)?.failed, 0);
        assert_eq!(store.finish(&default.sweep_id)?.failed, 0);
        assert_eq!(store.finish(&old.sweep_id)?.failed, 0);
        let old_rows = store.rows(&old.sweep_id)?;
        let current_rows = store.rows(&default.sweep_id)?;
        let old_row = &old_rows[&GUARDED];
        let previous_rows = store.rows(&previous.sweep_id)?;
        let previous_row = &previous_rows[&GUARDED];
        let current_row = &current_rows[&GUARDED];
        assert_ne!(
            previous_row.graph_artifact_id,
            current_row.graph_artifact_id
        );
        assert_ne!(old_row.graph_artifact_id, current_row.graph_artifact_id);

        store.make_writable();
        fs::remove_file(&store.snapshot)?;
        batch_pack::clear_caches();
        assert_eq!(store.graph(old_row)?.analyzer_version, V32);
        assert_eq!(
            store.graph(previous_row)?.analyzer_version,
            concat!(
                identity_version!(),
                "+reachable-disassembly-dylinker-tables-v1"
            )
        );
        assert_eq!(
            store.graph(current_row)?.analyzer_version,
            concat!(
                identity_version!(),
                "+reachable-disassembly-branch-proofs-v1"
            )
        );
        let offline = prepare_sweep(&store.root, &store.binary_id, limits)?;
        assert_eq!(offline.sweep_id, default.sweep_id);
    }
    assert!(MACHO_AARCH64_SYSTEM_SWEEP_PROFILE.ends_with("+image-sweep-v96"));
    assert!(THIN_MACHO_AARCH64_SYSTEM_SWEEP_PROFILE.ends_with("+image-sweep-v97"));
    Ok(())
}

/// The fixture with its second compact unwind row (`_only_from_catch`,
/// frame encoding) moved onto the first row's function offset: a run of
/// two rows at `_main`, as a linker writes for an alias, of which the last
/// governs.
fn aliased_unwind_rows() -> Vec<u8> {
    let mut bytes = FIXTURE.to_vec();
    let word = |bytes: &[u8], at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let half = |bytes: &[u8], at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]) as usize;
    // `__TEXT,__unwind_info` at file offset 0x70c; its one second-level
    // page is compressed, at 0x5c in the section, for functions from 0x4e0.
    let section = 0x70c;
    assert_eq!(word(&bytes, section), 1);
    assert_eq!(word(&bytes, section + 0x2c + 4), 0x5c);
    let page = section + 0x5c;
    assert_eq!(word(&bytes, page), 3);
    let row = page + half(&bytes, page + 4) + 4;
    assert_eq!(word(&bytes, row), (2 << 24) | (0x518 - 0x4e0));
    bytes[row..row + 4].copy_from_slice(&(2_u32 << 24).to_le_bytes());
    bytes
}

/// v148 reads a compact unwind run as libunwind does, where v117 refused
/// the whole index and left every function partial; an index without runs
/// gives both profiles the same graphs under their own analyzer names.
#[test]
fn v148_reads_aliased_unwind_rows_and_v117_keeps_its_partial_graphs() -> Result<()> {
    let strict = "Mach-O exception cleanup metadata: invalid compact-unwind function ordering \
                  or personality index";
    let summary = |page: &crate::store::FunctionPage| {
        (
            page.status.clone(),
            page.warnings.clone(),
            page.instruction_count,
            page.block_count,
            serde_json::to_value(&page.blocks).unwrap(),
            serde_json::to_value(&page.exception_cleanup).unwrap(),
        )
    };
    let mut graphs = Vec::new();
    for bytes in [FIXTURE.to_vec(), aliased_unwind_rows()] {
        let store = Store::import(&bytes);
        let earlier = store.prepare_newest(MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE)?;
        let current = store.prepare_newest(MACHO_UNWIND_ROWS_SWEEP_PROFILE)?;
        assert_eq!(store.finish(&earlier.sweep_id)?.failed, 0);
        assert_eq!(store.finish(&current.sweep_id)?.failed, 0);
        let earlier_rows = store.rows(&earlier.sweep_id)?;
        let current_rows = store.rows(&current.sweep_id)?;
        let mut pair = Vec::new();
        for (rows, analyzer) in [
            (&earlier_rows, "+reachable-disassembly-v43"),
            (&current_rows, "+reachable-disassembly-macho-unwind-rows-v1"),
        ] {
            let page = store.graph(&rows[&GUARDED])?;
            assert!(page.analyzer_version.ends_with(analyzer));
            pair.push(summary(&page));
        }
        graphs.push((pair, earlier_rows, current_rows));
    }
    let (plain, aliased) = (&graphs[0], &graphs[1]);
    // Without runs, v117 and v148 make the same graph.
    assert_eq!(plain.0[0], plain.0[1]);
    assert!(!plain.0[1].1.iter().any(|warning| warning == strict));
    // With the run, v117 refuses the index: `_guarded` loses its cleanup
    // evidence and is partial; v148 keeps the graph it makes without the
    // run, `_guarded`'s own rows being unchanged.
    assert!(aliased.0[0].1.iter().any(|warning| warning == strict));
    assert_eq!(aliased.0[0].0, serde_json::json!("partial"));
    assert_eq!(aliased.0[1], plain.0[1]);
    // Every function v117 found keeps a row under v148, and none of
    // v148's rows carries the refusal.
    for address in aliased.1.keys() {
        assert!(aliased.2.contains_key(address), "{address:#x}");
    }
    let store = Store::import(&aliased_unwind_rows());
    let current = store.prepare_newest(MACHO_UNWIND_ROWS_SWEEP_PROFILE)?;
    store.finish(&current.sweep_id)?;
    for row in store.rows(&current.sweep_id)?.values() {
        let page = store.graph(row)?;
        assert!(
            !page.warnings.iter().any(|warning| warning == strict),
            "{:#x}",
            row.address
        );
    }
    Ok(())
}
