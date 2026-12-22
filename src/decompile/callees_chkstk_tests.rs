// Authored positive and negative Mach-O import proof fixtures.
use crate::macho_fixups::{decode_bytes, format};

use super::{LIBSYSTEM, SYMBOL as IMPORT, exact_system_binding, inline_slot, valid_header};

#[path = "../../tests/fixtures/macho_fixups/builder.rs"]
mod fixture;

const BASE: u64 = 0x1_0000_0000;
const ENTRY: u64 = BASE + fixture::CODE;
const SLOT: u64 = BASE + fixture::DATA;
const BLRAA_X16_X17: u32 = 0xd73f_0a11;
const LOAD_X16_AT_X17: u32 = 0xf940_0230;
const AUTH_BIND: u64 = 0xc001_0000_0000_0000;
const INLINE_WORDS: [u32; 4] = [0xf000_0011, 0x9100_0231, LOAD_X16_AT_X17, BLRAA_X16_X17];

fn fixture_bytes(library: &str, name: &str, weak: bool, raw: u64) -> Vec<u8> {
    let starts = fixture::SegmentStarts {
        page_size: 0x4000,
        pointer_format: format::ARM64E_USERLAND24,
        segment_offset: fixture::DATA,
        max_valid_pointer: 0,
        page_count: 1,
        page_starts: vec![0],
    };
    let symbol_pool = format!("\0{name}\0");
    let blob = fixture::chained(
        &[None, Some(starts), None],
        1,
        &[fixture::Import::Plain(2, weak, 1)],
        0,
        symbol_pool.as_bytes(),
    );
    let mut slots = vec![fixture::slot64(fixture::DATA, raw)];
    for (index, word) in INLINE_WORDS.into_iter().enumerate() {
        slots.push(fixture::slot32(fixture::CODE + index as u64 * 4, word));
    }
    let mut bytes = fixture::image(
        fixture::CPU_TYPE_ARM64,
        fixture::ARM64E_PAC00,
        BASE,
        fixture::Fixups::Chained(blob),
        &slots,
    );
    let old_library = fixture::LIBRARIES[1].as_bytes();
    let library_offset = bytes
        .windows(old_library.len())
        .position(|window| window == old_library)
        .unwrap();
    let library_field = &mut bytes[library_offset..library_offset + old_library.len()];
    library_field.fill(0);
    library_field[..library.len()].copy_from_slice(library.as_bytes());

    let old_section = b"__const\0\0\0\0\0\0\0\0\0__DATA_CONST\0\0\0\0";
    let section_offset = bytes
        .windows(old_section.len())
        .position(|window| window == old_section)
        .unwrap();
    bytes[section_offset..section_offset + b"__auth_ptr".len()].copy_from_slice(b"__auth_ptr");
    bytes
}

#[test]
fn stack_check_proof_reads_the_original_authenticated_slot_and_import() {
    let bytes = fixture_bytes(LIBSYSTEM, IMPORT, false, AUTH_BIND);
    let words = std::array::from_fn(|index| {
        let offset = fixture::CODE as usize + index * 4;
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    });
    assert!(valid_header(&bytes));
    assert_eq!(inline_slot(ENTRY, words), Some(SLOT));
    assert!(exact_system_binding(&decode_bytes(&bytes), SLOT));
}

fn classic_load_offset(bytes: &[u8], path: &str) -> usize {
    // The authored builder places the name at byte 24 of a classic
    // dylib command. Check that layout before editing the fixture.
    let name_offset = bytes
        .windows(path.len())
        .position(|window| window == path.as_bytes())
        .expect("authored load command");
    let start = name_offset - 24;
    assert_eq!(&bytes[start..start + 4], &0xc_u32.to_le_bytes());
    assert_eq!(&bytes[start + 8..start + 12], &24_u32.to_le_bytes());
    start
}

#[test]
fn stack_check_proof_accepts_only_the_bound_ordinals_regular_load() {
    const WEAK_LOAD: u32 = 0x8000_0018;
    let bytes = fixture_bytes(LIBSYSTEM, IMPORT, false, AUTH_BIND);
    let system_command = classic_load_offset(&bytes, LIBSYSTEM);
    let other_command = classic_load_offset(&bytes, fixture::LIBRARIES[0]);

    let mut unrelated_weak = bytes.clone();
    unrelated_weak[other_command..other_command + 4].copy_from_slice(&WEAK_LOAD.to_le_bytes());
    let table = decode_bytes(&unrelated_weak);
    assert!(!table.is_regular_library_load(1));
    assert!(table.is_regular_library_load(2));
    assert!(exact_system_binding(&table, SLOT));

    for command in [WEAK_LOAD, 0x20, 0x8000_001f, 0x8000_0023] {
        let mut special_load = bytes.clone();
        special_load[system_command..system_command + 4].copy_from_slice(&command.to_le_bytes());
        let table = decode_bytes(&special_load);
        let import = table.import(0).expect("same chained import row");
        assert_eq!(import.library_ordinal, 2);
        assert_eq!(import.library.as_deref(), Some(LIBSYSTEM));
        assert!(!import.weak);
        assert!(table.is_regular_library_load(1));
        assert!(!table.is_regular_library_load(2));
        assert!(!exact_system_binding(&table, SLOT));
    }

    let mut extended = bytes;
    extended[system_command + 8..system_command + 12].copy_from_slice(&28_u32.to_le_bytes());
    extended[system_command + 12..system_command + 16]
        .copy_from_slice(&0x1a74_1800_u32.to_le_bytes());
    extended[system_command + 28..system_command + 28 + LIBSYSTEM.len()]
        .copy_from_slice(LIBSYSTEM.as_bytes());
    // The original longer test name gave the command sufficient padding.
    assert_eq!(extended[system_command + 28 + LIBSYSTEM.len()], 0);
    for flags in [0_u32, 1, 2, 4, 8, 16] {
        extended[system_command + 24..system_command + 28].copy_from_slice(&flags.to_le_bytes());
        let table = decode_bytes(&extended);
        assert_eq!(
            table.import(0).and_then(|import| import.library.as_deref()),
            Some(LIBSYSTEM)
        );
        assert_eq!(table.is_regular_library_load(2), flags == 0);
        assert_eq!(exact_system_binding(&table, SLOT), flags == 0);
    }
}

#[test]
fn stack_check_proof_rejects_unauthenticated_or_mismatched_calls() {
    let words = INLINE_WORDS;
    for (index, replacement) in [
        (0, 0xf000_0010), // wrong slot base
        (1, 0x9140_0231), // shifted ADD
        (2, 0xf940_0630), // authenticated modifier is no longer the loaded address
        (3, 0xd63f_0200), // ordinary BLR
        (3, 0xd73f_0a10), // different modifier register
    ] {
        let mut altered = words;
        altered[index] = replacement;
        assert_eq!(inline_slot(ENTRY, altered), None);
    }

    for (library, name, weak, raw) in [
        ("/usr/lib/libOther.dylib", IMPORT, false, AUTH_BIND),
        (LIBSYSTEM, "_chkstk_darwin", false, AUTH_BIND),
        (LIBSYSTEM, IMPORT, true, AUTH_BIND),
        (LIBSYSTEM, IMPORT, false, 0x4000_0000_0000_0000), // unauthenticated bind
        (LIBSYSTEM, IMPORT, false, AUTH_BIND ^ (1 << 48)), // no address diversity
        (LIBSYSTEM, IMPORT, false, AUTH_BIND | (1 << 49)), // IB instead of IA
        (LIBSYSTEM, IMPORT, false, AUTH_BIND | (1 << 32)), // nonzero diversity
    ] {
        let bytes = fixture_bytes(library, name, weak, raw);
        assert!(!exact_system_binding(&decode_bytes(&bytes), SLOT));
    }

    let mut bytes = fixture_bytes(LIBSYSTEM, IMPORT, false, AUTH_BIND);
    bytes[24..28].copy_from_slice(&0x180_u32.to_le_bytes());
    assert!(!valid_header(&bytes));
    bytes[24..28].copy_from_slice(&0x80_u32.to_le_bytes());
    bytes[8..12].copy_from_slice(&0_u32.to_le_bytes());
    assert!(!valid_header(&bytes));
    // arm64e.x1 (cpusubtype 0x8000000c) reads like arm64e.
    bytes[8..12].copy_from_slice(&0x8000_000c_u32.to_le_bytes());
    assert!(valid_header(&bytes));
    bytes[8..12].copy_from_slice(&0x8000_0001_u32.to_le_bytes());
    assert!(!valid_header(&bytes));
}

#[test]
fn stack_check_evidence_and_profile_are_replayable_without_the_image() {
    use crate::analysis::{
        AnalysisStatus, Block, BoundaryConfidence, FunctionGraph, InstructionRecord, Limits,
    };
    use crate::decomp_store::{CalleeLog, Recording};
    use crate::decompile::calls::{CalleeSource, NoCallees};
    use crate::decompile::hir::{ArgLoc, Op, RetLoc, Target, Terminator};
    use crate::decompile::{pipeline, profile};

    // Keep a caller return address in x19, compute the size, and use x8
    // after the verified helper to form the return value.
    let words = [
        (0xaa1e_03f3, "next"), // mov x19, x30
        (0xf940_2009, "next"), // ldr x9, [x0,#0x40]
        (0x9100_3d28, "next"), // add x8, x9, #15
        (0x927c_ed08, "next"), // and x8, x8, #~15
        (INLINE_WORDS[0], "next"),
        (INLINE_WORDS[1], "next"),
        (INLINE_WORDS[2], "next"),
        (INLINE_WORDS[3], "indirect_call"),
        (0x9100_03e9, "next"),   // mov x9, sp
        (0xcb08_0120, "next"),   // sub x0, x9, x8
        (0xd65f_0260, "return"), // ret x19
    ];
    let call_pc = ENTRY + 28;
    let instructions = words
        .into_iter()
        .enumerate()
        .map(|(index, (word, flow))| {
            let address = ENTRY + index as u64 * 4;
            InstructionRecord {
                address,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex(&format!(
                    "{:08x}",
                    word.swap_bytes()
                ))
                .unwrap(),
                text: String::new(),
                flow: flow.to_owned().into(),
                successors: if flow == "return" {
                    smallvec::SmallVec::new()
                } else {
                    smallvec::smallvec![address + 4]
                },
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            }
        })
        .collect();
    let graph = FunctionGraph {
        schema_version: 1,
        stage: String::new(),
        format: "macho".to_owned(),
        architecture: "aarch64".to_owned(),
        arm_mode: None,
        entry: ENTRY,
        limits: Limits {
            max_instructions: 64,
            max_blocks: 8,
        },
        status: AnalysisStatus::Partial,
        boundary_confidence: BoundaryConfidence::Verified,
        instruction_count: words.len(),
        blocks: vec![Block {
            start: ENTRY,
            instructions,
            successors: smallvec::SmallVec::new(),
        }],
        exception_cleanup: None,
        call_targets: Vec::new(),
        warnings: vec![format!("unresolved indirect call at 0x{call_pc:x}")],
    };
    struct Imports;
    impl CalleeSource for Imports {
        fn darwin_stack_check_slot(&self, slot: u64) -> bool {
            slot == SLOT
        }

        fn slot_name(&self, slot: u64) -> Option<String> {
            (slot == SLOT).then(|| "__chkstk_darwin".to_owned())
        }
    }
    let context = pipeline::Context::for_profile(profile::macho_darwin_stack_check_dispatch());
    let recording = Recording::new(&Imports);
    let selected = pipeline::run_with(&graph, &context, &recording);
    assert_eq!(
        selected.profile.id,
        profile::MACHO_DARWIN_STACK_CHECK_PROFILE
    );
    let function = selected.ssa.hir().expect("native HIR");
    let (call, site) = function
        .values
        .iter()
        .enumerate()
        .find_map(|(id, value)| {
            if let Op::Call(site) = &value.op {
                Some((id, site))
            } else {
                None
            }
        })
        .expect("retained call");
    assert!(matches!(site.target, Target::Indirect { .. }));
    assert_eq!(site.darwin_stack_check(function), Some(SLOT));
    let [argument] = site.args.as_slice() else {
        panic!("one measured ABI input");
    };
    let ArgLoc::Register(argument) = argument.loc;
    assert_eq!(function.var_name(argument), "x9");
    assert!(!function.values.iter().any(|value| {
        matches!(value.op, Op::CallResult { call: id, loc: RetLoc::Integer(_) } if id as usize == call)
    }));
    assert!(!function.values.iter().any(|value| {
        matches!(value.op, Op::Unknown { var, cause }
            if function.var_name(var) == "x8" && function.insns[cause as usize].address == call_pc)
    }));
    let encoded = recording.into_log().encode(ENTRY).unwrap();
    assert_eq!(encoded[0], 5);
    assert_eq!(CalleeLog::default().encode(ENTRY).unwrap()[0], 4);
    let decoded = CalleeLog::decode(&encoded, ENTRY).unwrap();
    assert!(decoded.darwin_stack_check_slot(SLOT));
    let replay = pipeline::run_with(&graph, &context, &decoded);
    assert_eq!(replay.profile, selected.profile);
    assert_eq!(replay.decompilation.text(), selected.decompilation.text());

    let older = pipeline::Context::for_profile(profile::profile(59).unwrap());
    let archived = pipeline::run_with(&graph, &older, &Imports);
    let missing = pipeline::run_with(&graph, &context, &NoCallees);

    // The warm lookup shortcut checks the stored IR status. Even with a
    // complete graph and no direct call targets, BLRAA makes the base
    // artifact partial and keeps it eligible for the verified variant.
    let mut complete_graph = graph.clone();
    complete_graph.status = AnalysisStatus::Complete;
    complete_graph.warnings.clear();
    assert!(complete_graph.call_targets.is_empty());
    let base = crate::ir::lift_function_for_schema(&complete_graph, profile::native().ir_schema);
    assert_eq!(base.status, AnalysisStatus::Partial);
    assert!(
        base.blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|instruction| {
                instruction.address == call_pc
                    && instruction.status == crate::ir::LiftStatus::Partial
            })
    );
    assert_eq!(archived.profile, profile::native());
    assert_eq!(missing.profile, archived.profile);
    assert!(
        archived
            .decompilation
            .text()
            .contains(&format!("unknown_x8_{call_pc:x}"))
    );

    // Prove preservation of an actual reaching definition, independently of
    // the frame-size expression. Leave x0 at 0x123 upon entering the call
    // and remove the later x0 write so the return observes that value.
    let mut saved_x0 = graph.clone();
    saved_x0.blocks[0].instructions[1].bytes =
        crate::analysis::RecordBytes::from_hex("602480d2").unwrap(); // movz x0, #0x123
    saved_x0.blocks[0].instructions[9].bytes =
        crate::analysis::RecordBytes::from_hex("1f2003d5").unwrap(); // nop
    let returned_x0_is = |output: &pipeline::Output, predicate: fn(&Op) -> bool| {
        let function = output.ssa.hir().expect("native HIR");
        function.blocks.iter().any(|block| {
            let Terminator::Return { values, .. } = &block.term else {
                return false;
            };
            values.iter().any(|(location, value)| {
                matches!(location, RetLoc::Integer(var) if function.var_name(*var) == "x0")
                    && predicate(&function.value(*value).op)
            })
        })
    };
    assert!(returned_x0_is(
        &pipeline::run_with(&saved_x0, &context, &Imports),
        |op| matches!(op, Op::Const(constant) if constant.get() == 0x123)
    ));
    assert!(returned_x0_is(
        &pipeline::run_with(&saved_x0, &older, &Imports),
        |op| matches!(
            op,
            Op::CallResult {
                loc: RetLoc::Integer(_),
                ..
            }
        )
    ));

    let current = pipeline::Context::current();
    let mut saved_x12 = graph.clone();
    let instructions = &mut saved_x12.blocks[0].instructions;
    instructions[1].bytes = crate::analysis::RecordBytes::from_hex("6c2480d2").unwrap(); // movz x12, #0x123
    instructions[9].bytes = crate::analysis::RecordBytes::from_hex("e0030caa").unwrap(); // mov x0, x12

    let recording = Recording::new(&Imports);
    let current_output = pipeline::run_with(&saved_x12, &current, &recording);
    assert_eq!(profile::base_profile_id(current_output.profile.id), 63);
    assert!(current_output.profile.has_call_site_evidence());
    assert_eq!(current_output.profile.ir_schema, selected.profile.ir_schema);
    assert!(returned_x0_is(&current_output, |op| matches!(
        op,
        Op::Const(constant) if constant.get() == 0x123
    )));
    let encoded = recording.into_log().encode(ENTRY).unwrap();
    let decoded = CalleeLog::decode(&encoded, ENTRY).unwrap();
    let replay = pipeline::run_with(&saved_x12, &current, &decoded);
    assert_eq!(replay.profile, current_output.profile);
    assert_eq!(
        replay.decompilation.text(),
        current_output.decompilation.text()
    );

    let unknown_at = |output: &pipeline::Output, register: &str, pc: u64| {
        let function = output.ssa.hir().expect("native HIR");
        function.values.iter().any(|value| {
            matches!(value.op, Op::Unknown { var, cause }
                if function.var_name(var) == register && function.insns[cause as usize].address == pc)
        })
    };
    let v86 = pipeline::run_with(&saved_x12, &context, &Imports);
    assert_eq!(v86.profile.id, 60);
    assert!(unknown_at(&v86, "x12", call_pc));
    let unverified = pipeline::run_with(&saved_x12, &current, &NoCallees);
    let previous = pipeline::run_with(
        &saved_x12,
        &pipeline::Context::for_profile(profile::before_code_addresses()),
        &NoCallees,
    );
    assert_eq!(
        unverified.profile,
        profile::with_native_cleanups(profile::with_frame_arrays(profile::with_table_literals(
            profile::with_objc_stub_arguments(profile::with_slot_layers(profile::with_tail_jumps(
                profile::with_arm_operands(profile::with_expressions(previous.profile))
            )))
        )))
    );
    assert_eq!(
        unverified.decompilation.text(),
        previous.decompilation.text()
    );
    assert_eq!(
        profile::without_arm32_tail_entries(previous.profile),
        // A Mach-O graph: the Objective-C message, constant-literal,
        // library-types, readable-text, inferred-types, readable-structure
        // readable-declarations, named-types, exact-casts, struct-types and
        // propagated-types, callee-types, array-types, cast-types, names
        // and return-types twins of the selection.
        profile::with_same_callee_answers(profile::with_source_conditions(profile::with_floats_and_saves(profile::with_current_signature_reads(profile::with_call_boundaries(profile::with_unwind_parts(profile::with_source_expressions(profile::with_entry_spill_types(profile::with_called_starts(profile::with_explicit_operands(profile::with_loads_read_once(profile::with_mba_carry_add(profile::with_unoptimized_switches(profile::with_source_returns(profile::with_source_structure(profile::with_valid_c(profile::with_pair_results(profile::with_mba_add(profile::with_use_types(
            profile::with_return_types(profile::with_names(profile::with_cast_types(
                profile::with_array_types(profile::with_callee_types(
                    profile::with_propagated_types(profile::with_struct_types(
                        profile::with_exact_casts(profile::with_named_types(
                            profile::with_readable_declarations(profile::with_readable_structure(
                                profile::with_inferred_types(profile::with_readable_text(
                                    profile::with_library_types(profile::with_constant_literals(
                                        profile::with_objc_messages(
                                            profile::with_qualified_abi_header(
                                                profile::with_terminal_noreturn_abi(
                                                    profile::with_objc_arc_contracts(
                                                        profile::with_explicit_call_arguments(
                                                            profile::with_readable(
                                                                profile::with_call_site_evidence(
                                                                    profile::system_float_values()
                                                                )
                                                            ),
                                                        )
                                                    ),
                                                )
                                            ),
                                        )
                                    ),)
                                ))
                            ))
                        ))
                    ))
                )))
            )))
        ))))))))))))))))))
    );
    assert!(unknown_at(&unverified, "x12", call_pc));

    // A generic indirect call in the same proved function still kills x12.
    let mut generic_call = saved_x12;
    let ordinary = &mut generic_call.blocks[0].instructions[2];
    ordinary.bytes = crate::analysis::RecordBytes::from_hex("20003fd6").unwrap(); // blr x1
    ordinary.flow = "indirect_call".into();
    let ordinary_pc = ordinary.address;
    let generic_output = pipeline::run_with(&generic_call, &current, &Imports);
    assert_eq!(generic_output.profile, current_output.profile);
    assert!(unknown_at(&generic_output, "x12", ordinary_pc));
    assert!(!unknown_at(&generic_output, "x12", call_pc));

    // x9 remains an ABI input with unknown post-call state.
    let instructions = &mut generic_call.blocks[0].instructions;
    instructions[8].bytes = crate::analysis::RecordBytes::from_hex("1f2003d5").unwrap(); // nop
    instructions[9].bytes = crate::analysis::RecordBytes::from_hex("e00309aa").unwrap(); // mov x0, x9
    let x9 = pipeline::run_with(&generic_call, &current, &Imports);
    assert!(unknown_at(&x9, "x9", call_pc));

    let mut wrong_format = graph;
    wrong_format.format = "elf".to_owned();
    assert_eq!(
        pipeline::run_with(&wrong_format, &context, &Imports).profile,
        profile::native()
    );
}

#[test]
fn a_stored_graph_selects_the_stack_check_profile_the_image_names_select() {
    use crate::analysis::AnalysisProfile;
    use crate::decompile::calls::{CalleeSource, NoCallees};
    use crate::decompile::{callees, pipeline, profile};

    for (bytes, verified) in [
        (fixture_bytes(LIBSYSTEM, IMPORT, false, AUTH_BIND), true),
        (
            fixture_bytes("/usr/lib/libOther.dylib", IMPORT, false, AUTH_BIND),
            false,
        ),
        (fixture_bytes(LIBSYSTEM, IMPORT, true, AUTH_BIND), false),
    ] {
        let root = crate::strings::fixtures::Scratch::new("stack-check-profile");
        let binary_id = crate::strings::import_fixture(&root.0, &bytes);
        let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
        let image = crate::image::Image::open(&snapshot).unwrap();
        let graph = crate::analysis::analyze_function_with_profile(
            &image,
            ENTRY,
            crate::callee_effects::SUMMARY_LIMITS,
            AnalysisProfile::Current,
            None,
        )
        .unwrap();
        assert!(profile::has_darwin_stack_check_candidates(&graph));
        // The selection-only source, before the process has the names.
        let selected = pipeline::current_profile_for_pinned_graph(&root.0, &binary_id, &graph);
        let selection = callees::for_profile(&root.0, &binary_id);
        assert_eq!(selection.darwin_stack_check_slot(SLOT), verified);
        let names = callees::for_binary(&root.0, &binary_id, None);
        assert_eq!(names.darwin_stack_check_slot(SLOT), verified);
        assert_eq!(
            selected,
            profile::for_graph_with_callees(profile::current(), &graph, names.as_ref())
        );
        let without = profile::for_graph_with_callees(profile::current(), &graph, &NoCallees);
        assert_eq!(selected != without, verified);
    }
}

#[test]
fn plain_arm64_inline_stack_check_recovers_contract_only_with_native_cleanups() {
    use crate::analysis::{
        AnalysisStatus, Block, BoundaryConfidence, FunctionGraph, InstructionRecord, Limits,
    };
    use crate::decompile::calls::CalleeSource;
    use crate::decompile::hir::{ArgLoc, Op, RetLoc, Target, Terminator};
    use crate::decompile::{pipeline, profile};

    const ENTRY: u64 = 0x10025c258;
    const SLOT: u64 = 0x100300010;
    // adrp x16, #0x100300000 (from 0x10025c268: pages = 0xa4 -> adrp x16, 0xa4000 = 0x9000_0530)
    // ldr x16, [x16, #0x10] -> imm12 = 2 -> 0xf940_0a10
    // blr x16 -> 0xd63f_0200
    let plain_words: [u32; 3] = [0x9000_0530, 0xf940_0a10, 0xd63f_0200];
    let words = [
        (0xaa1e_03f3_u32, "next"), // mov x19, x30
        (0xf940_2009_u32, "next"), // ldr x9, [x0,#0x40]
        (0x9100_3d28_u32, "next"), // add x8, x9, #15
        (0x927c_ed08_u32, "next"), // and x8, x8, #~15
        (plain_words[0], "next"),
        (plain_words[1], "next"),
        (plain_words[2], "indirect_call"),
        (0x9100_03e9_u32, "next"),   // mov x9, sp
        (0xcb08_0120_u32, "next"),   // sub x0, x9, x8
        (0xd65f_0260_u32, "return"), // ret x19
    ];
    let call_pc = ENTRY + 24;
    let instructions = words
        .into_iter()
        .enumerate()
        .map(|(index, (word, flow))| {
            let address = ENTRY + index as u64 * 4;
            InstructionRecord {
                address,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex(&format!(
                    "{:08x}",
                    word.swap_bytes()
                ))
                .unwrap(),
                text: String::new(),
                flow: flow.to_owned().into(),
                successors: if flow == "return" {
                    smallvec::SmallVec::new()
                } else {
                    smallvec::smallvec![address + 4]
                },
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            }
        })
        .collect();
    let graph = FunctionGraph {
        schema_version: 1,
        stage: String::new(),
        format: "macho".to_owned(),
        architecture: "aarch64".to_owned(),
        arm_mode: None,
        entry: ENTRY,
        limits: Limits {
            max_instructions: 64,
            max_blocks: 8,
        },
        status: AnalysisStatus::Partial,
        boundary_confidence: BoundaryConfidence::Verified,
        instruction_count: words.len(),
        blocks: vec![Block {
            start: ENTRY,
            instructions,
            successors: smallvec::SmallVec::new(),
        }],
        exception_cleanup: None,
        call_targets: Vec::new(),
        warnings: vec![format!("unresolved indirect call at 0x{call_pc:x}")],
    };
    struct PlainImports;
    impl CalleeSource for PlainImports {
        fn plain_darwin_stack_check_slot(&self, slot: u64) -> bool {
            slot == SLOT
        }

        fn slot_name(&self, slot: u64) -> Option<String> {
            (slot == SLOT).then(|| "___chkstk_darwin".to_owned())
        }
    }
    // Without NATIVE_CLEANUPS, plain arm64 inline ___chkstk_darwin stays unverified.
    let legacy_ctx = pipeline::Context::for_profile(profile::before_native_cleanups());
    let legacy_out = pipeline::run_with(&graph, &legacy_ctx, &PlainImports);
    let legacy_fn = legacy_out.ssa.hir().expect("legacy HIR");
    assert!(legacy_fn.values.iter().all(|v| match &v.op {
        Op::Call(site) => site.darwin_stack_check(legacy_fn).is_none(),
        _ => true,
    }));

    // With NATIVE_CLEANUPS, ___chkstk_darwin contract applies and preserves x8.
    let clean_ctx = pipeline::Context::for_profile(profile::with_native_cleanups(profile::current()));
    let clean_out = pipeline::run_with(&graph, &clean_ctx, &PlainImports);
    let function = clean_out.ssa.hir().expect("clean HIR");
    let site = function
        .values
        .iter()
        .find_map(|v| match &v.op {
            Op::Call(site) => Some(site),
            _ => None,
        })
        .expect("call site");
    assert!(matches!(site.target, Target::Indirect { .. }));
    assert_eq!(site.darwin_stack_check(function), Some(SLOT));
    let [arg] = site.args.as_slice() else {
        panic!("expected single x9 argument, got {:?}", site.args);
    };
    assert_eq!(arg.loc, ArgLoc::Register(
        function.vars.iter().position(|v| function.var_is(0, "") || matches!(&v.variable, crate::ssa::Variable::Register { root } if root == "x9")).unwrap() as u16
    ));
    let Terminator::Return { values, .. } = &function.blocks[0].term else {
        panic!("expected return terminator");
    };
    assert!(values.iter().any(|(loc, _)| matches!(loc, RetLoc::Integer(_))));
}
