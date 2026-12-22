//! Names of the PLT stubs of an ELF image's own exports (issue #25).
//!
//! An ELF shared object calls its own default-visibility functions through
//! the PLT, like an import: the stub jumps through a slot whose relocation
//! names a symbol the same object defines. The callee table names a stub
//! after an import only, so such a call printed as `sub_<stub>(...)` beside
//! `malloc(...)` and `strdup(...)`.
//!
//! The graph of a function says which of its direct calls and jumps go to
//! such a stub (`analysis::PLT_EXPORT_WARNING_PREFIX`: the stub's jump and
//! the relocation are observed, and the symbol's definition in the image).
//! [`ElfPltExports`] shows the call under the symbol's name. The call is a
//! call to the symbol: where the symbol has default visibility, another
//! object's definition may answer it at run time, and the graph's evidence
//! says so.
//!
//! Only graphs made under `AnalysisProfile::Current` for ELF x86-64 and
//! AArch64 carry that evidence (sweep profiles v132 and v133, one-function
//! commands), so every earlier sweep keeps its text byte for byte.

use super::calls::{Callee, CalleeSource, ObjcArcRegister, Pe32ImportThunk, Prototype, Start};
use super::profile::SemanticProfile;
use crate::analysis::FunctionGraph;
use crate::ir::CallConvention;

/// A callee source that also names the PLT stubs of the image's own
/// exports that the graph's evidence lists. An address the inner source
/// already names keeps its name.
pub(crate) struct ElfPltExports<'a> {
    inner: &'a dyn CalleeSource,
    /// `(stub, symbol)` in stub order.
    stubs: Vec<(u64, String)>,
    /// Also consult `CalleeSource::arm32_plt_name` (`PassSet::NATIVE_CLEANUPS`
    /// on ARM32 ELF).
    arm32_plt: bool,
}

impl<'a> ElfPltExports<'a> {
    /// The wrapper, for a graph with evidence of such stubs.
    #[cfg(test)]
    pub(crate) fn for_graph(graph: &FunctionGraph, inner: &'a dyn CalleeSource) -> Option<Self> {
        Self::for_graph_demangled(graph, inner, false)
    }

    /// As [`Self::for_graph`], demangling C++ ELF export names into readable
    /// identifiers and enabling ARM32 `.plt` stub resolution when `demangle`
    /// is true (`PassSet::NATIVE_CLEANUPS`).
    pub(crate) fn for_graph_demangled(
        graph: &FunctionGraph,
        inner: &'a dyn CalleeSource,
        demangle: bool,
    ) -> Option<Self> {
        let mut stubs: Vec<(u64, String)> = graph
            .warnings
            .iter()
            .filter_map(|warning| crate::analysis::parse_plt_export(warning))
            .map(|export| {
                let name = if demangle {
                    super::callees::display_name(export.name, &graph.format)
                } else {
                    export.name.to_owned()
                };
                (export.stub, name)
            })
            .collect();
        stubs.sort();
        stubs.dedup_by_key(|stub| stub.0);
        let arm32_plt = demangle && graph.format == "elf" && graph.architecture == "arm";
        (!stubs.is_empty() || arm32_plt).then_some(Self {
            inner,
            stubs,
            arm32_plt,
        })
    }

    /// The symbol of the stub at `address`, when the inner source gives
    /// the address no name of its own.
    fn export(&self, address: u64) -> Option<&str> {
        let index = self
            .stubs
            .binary_search_by_key(&address, |stub| stub.0)
            .ok()?;
        if self.inner.name(address).is_some() || self.inner.inferred_name(address).is_some() {
            return None;
        }
        Some(&self.stubs[index].1)
    }

    fn arm32_stub(&self, address: u64) -> Option<String> {
        if !self.arm32_plt
            || self.inner.name(address).is_some()
            || self.inner.inferred_name(address).is_some()
        {
            return None;
        }
        self.inner.arm32_plt_name(address)
    }
}

impl CalleeSource for ElfPltExports<'_> {
    fn arm32_vfp_arguments(&self) -> bool {
        self.inner.arm32_vfp_arguments()
    }

    fn name(&self, address: u64) -> Option<String> {
        self.inner
            .name(address)
            .or_else(|| self.export(address).map(str::to_owned))
            .or_else(|| self.arm32_stub(address))
    }

    fn inferred_name(&self, address: u64) -> Option<String> {
        self.inner.inferred_name(address)
    }

    fn slot_name(&self, slot: u64) -> Option<String> {
        self.inner.slot_name(slot)
    }

    fn arm32_plt_name(&self, address: u64) -> Option<String> {
        self.inner.arm32_plt_name(address)
    }

    fn guard_dispatch_start(&self, address: u64) -> bool {
        self.inner.guard_dispatch_start(address)
    }

    fn guard_dispatch_slot(&self, slot: u64) -> bool {
        self.inner.guard_dispatch_slot(slot)
    }

    fn pe32_import_thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
        self.inner.pe32_import_thunk(address)
    }

    fn darwin_stack_check_slot(&self, slot: u64) -> bool {
        self.inner.darwin_stack_check_slot(slot)
    }

    fn plain_darwin_stack_check_slot(&self, slot: u64) -> bool {
        self.inner.plain_darwin_stack_check_slot(slot)
    }

    fn name_evidence(&self, address: u64) -> Option<String> {
        self.inner.name_evidence(address)
    }

    fn defined_name(&self, address: u64) -> Option<String> {
        // A stub's name is the symbol's, not the stub's own.
        self.inner.defined_name(address)
    }

    fn delay_target(&self, merge: u64, row: u64) -> Option<String> {
        self.inner.delay_target(merge, row)
    }

    fn delay_thunk(&self, entry: u64) -> Option<(u64, u64)> {
        self.inner.delay_thunk(entry)
    }

    fn data_slot_name(&self, slot: u64) -> Option<String> {
        self.inner.data_slot_name(slot)
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        self.inner.prototype(callee)
    }

    fn returns_void(&self, callee: &Callee<'_>) -> bool {
        self.inner.returns_void(callee)
    }

    fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
        self.inner.objc_arc_register(address)
    }

    fn start(&self, address: u64) -> Option<Start> {
        self.inner
            .start(address)
            .or_else(|| self.export(address).map(|_| Start::Function))
            .or_else(|| self.arm32_stub(address).map(|_| Start::Function))
    }

    fn called_start(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
        self.inner.called_start(address, mode)
    }

    fn discovered_arm32_tail_entry(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
        self.inner.discovered_arm32_tail_entry(address, mode)
    }

    fn unwind_entry(&self, entry: u64) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        self.inner.unwind_entry(entry)
    }

    fn unwind_entry_for(
        &self,
        entry: u64,
        x64_evidence: bool,
    ) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        self.inner.unwind_entry_for(entry, x64_evidence)
    }

    fn unwind_entry_with(
        &self,
        entry: u64,
        x64_evidence: bool,
        branch_owner: bool,
    ) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        self.inner
            .unwind_entry_with(entry, x64_evidence, branch_owner)
    }

    fn unwind_owner(&self, address: u64) -> Option<super::unwind_parts::OwnerRow> {
        self.inner.unwind_owner(address)
    }

    fn exported_entry(&self, entry: u64) -> bool {
        self.inner.exported_entry(entry)
    }

    fn stack_argument_reads(
        &self,
        address: u64,
        convention: CallConvention,
    ) -> Option<super::stack_arguments::StackReads> {
        self.inner.stack_argument_reads(address, convention)
    }

    fn stack_argument_reads_for(
        &self,
        address: u64,
        convention: CallConvention,
        cover_stores: bool,
    ) -> Option<super::stack_arguments::StackReads> {
        self.inner
            .stack_argument_reads_for(address, convention, cover_stores)
    }

    fn stack_argument_widths(
        &self,
        address: u64,
        convention: CallConvention,
    ) -> Option<super::stack_arguments::StackWidths> {
        self.inner.stack_argument_widths(address, convention)
    }

    fn float_argument_reads(&self, address: u64, convention: CallConvention) -> Option<u8> {
        self.inner.float_argument_reads(address, convention)
    }

    fn saved_vector_registers(&self, entry: u64) -> Option<u16> {
        self.inner.saved_vector_registers(entry)
    }

    fn landing_pad_graph(
        &self,
        pad: u64,
    ) -> Option<std::sync::Arc<crate::analysis::FunctionGraph>> {
        self.inner.landing_pad_graph(pad)
    }

    fn objc_selector(&self, slot: u64) -> Option<String> {
        self.inner.objc_selector(slot)
    }

    fn objc_class_ref(&self, slot: u64) -> Option<String> {
        self.inner.objc_class_ref(slot)
    }

    fn argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
        self.inner.argument_reads(address, convention)
    }

    fn call_pointers(&self, address: u64) -> u16 {
        self.inner.call_pointers(address)
    }

    fn call_widths(&self, address: u64) -> u16 {
        self.inner.call_widths(address)
    }

    fn body_signature(
        &self,
        address: u64,
        profile: &'static SemanticProfile,
    ) -> Option<std::sync::Arc<super::library_types::BodySignature>> {
        self.inner.body_signature(address, profile)
    }

    fn unread_result(
        &self,
        address: u64,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result(address)
    }

    fn unread_result_viewed(
        &self,
        address: u64,
        view: super::return_uses::UnreadView,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result_viewed(address, view)
    }

    fn second_result(
        &self,
        address: u64,
        view: super::pair_results::SecondResultView,
    ) -> Option<std::sync::Arc<super::pair_results::SecondResult>> {
        // The PLT wrapper historically supplied no second-register
        // answers. Only expose RDX forwarding for the bit 52 export check.
        if !view.call_boundaries {
            return None;
        }
        self.inner.second_result(address, view)
    }

    fn string_at(&self, address: u64) -> Option<(String, bool)> {
        self.inner.string_at(address)
    }

    fn data_name(&self, address: u64) -> Option<String> {
        self.inner.data_name(address)
    }

    fn function_start(&self, address: u64) -> Option<(String, bool)> {
        self.inner.function_start(address)
    }

    fn constant_literals(&self) -> Option<&dyn super::literals::LiteralSource> {
        self.inner.constant_literals()
    }

    fn address_name(&self, address: u64) -> Option<super::names::AddressName> {
        self.inner.address_name(address)
    }

    fn resource_note(&self, query: u64) -> Option<String> {
        self.inner.resource_note(query)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, BoundaryConfidence, Limits};
    use crate::decompile::calls::NoCallees;

    fn graph(warnings: &[&str]) -> FunctionGraph {
        FunctionGraph {
            schema_version: 2,
            stage: "reachable_disassembly".to_owned(),
            format: "elf".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x10c0,
            limits: Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 0,
            blocks: Vec::new(),
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: warnings.iter().map(|text| (*text).to_owned()).collect(),
        }
    }

    /// A source that names 0x1050 itself.
    struct Named;

    impl CalleeSource for Named {
        fn name(&self, address: u64) -> Option<String> {
            (address == 0x1050).then(|| "malloc".to_owned())
        }
    }

    #[test]
    fn a_stub_the_graph_lists_takes_the_symbol_name_and_nothing_else_changes() {
        let evidence = "plt export: stub 0x1060 jumps through slot 0x4008, bound to the symbol \
                        obj_release, which this image defines at 0x1090; the call is a call to \
                        the symbol: another object's definition may answer it at run time";
        let listed = graph(&[
            "unresolved indirect call at 0x10d0",
            evidence,
            // The inner source's own name wins over the evidence.
            "plt export: stub 0x1050 jumps through slot 0x4000, bound to the symbol other, \
             which this image defines at 0x2000; the symbol's visibility binds the call to \
             that definition",
        ]);
        let names = ElfPltExports::for_graph(&listed, &Named).expect("the graph has evidence");
        assert_eq!(names.name(0x1060).as_deref(), Some("obj_release"));
        assert_eq!(names.start(0x1060), Some(Start::Function));
        assert_eq!(names.defined_name(0x1060), None);
        assert_eq!(names.prototype(&Callee::Address(0x1060)), None);
        assert_eq!(names.name(0x1050).as_deref(), Some("malloc"));
        assert_eq!(names.name(0x1090), None);
        assert_eq!(names.start(0x1090), None);
        // A graph without the evidence gets no wrapper: every earlier
        // sweep's graph, whatever profile renders it.
        assert!(ElfPltExports::for_graph(&graph(&[]), &NoCallees).is_none());
        assert!(
            ElfPltExports::for_graph(&graph(&["noreturn: call at 0x10d0 to 0x1060"]), &NoCallees)
                .is_none()
        );
        let parsed = crate::analysis::parse_plt_export(evidence).unwrap();
        assert_eq!(
            (parsed.stub, parsed.slot, parsed.name, parsed.definition),
            (0x1060, 0x4008, "obj_release", 0x1090)
        );
    }

    /// Only `AnalysisProfile::Current` graphs carry the evidence, on both
    /// architectures: the profiles of sweeps v130 and v131 and of every
    /// earlier sweep analyze the same function without it, so their text
    /// keeps `sub_<stub>`.
    #[test]
    fn only_current_graphs_carry_the_evidence() {
        use crate::analysis::{AnalysisProfile, analyze_function_with_profile};
        use crate::strings::{fixtures, import_fixture};

        // `obj_new` of the fixtures of issue #25, its stub, slot and the
        // definition of `obj_release`.
        let cases: [(&str, &[u8], u64, u64, u64, u64); 2] = [
            (
                "x64",
                include_bytes!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/elf_plt/libplt-gcc-O2.x64.so"
                )),
                0x10d0,
                0x1060,
                0x4008,
                0x1090,
            ),
            (
                "a64",
                include_bytes!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/elf_plt/libplt-clang-O2.a64.so"
                )),
                0x103bc,
                0x10480,
                0x30598,
                0x10378,
            ),
        ];
        for (name, bytes, obj_new, stub, slot, definition) in cases {
            let root = fixtures::Scratch::new(&format!("plt-export-profiles-{name}"));
            let binary_id = import_fixture(&root.0, bytes);
            let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
            let image = crate::image::Image::open(&snapshot).unwrap();
            let exports = |profile| -> Vec<(u64, u64, String, u64)> {
                let graph = analyze_function_with_profile(
                    &image,
                    obj_new,
                    Limits {
                        max_instructions: 256,
                        max_blocks: 64,
                    },
                    profile,
                    None,
                )
                .unwrap();
                graph
                    .warnings
                    .iter()
                    .filter_map(|warning| crate::analysis::parse_plt_export(warning))
                    .map(|export| {
                        (
                            export.stub,
                            export.slot,
                            export.name.to_owned(),
                            export.definition,
                        )
                    })
                    .collect()
            };
            assert_eq!(
                exports(AnalysisProfile::Current),
                [(stub, slot, "obj_release".to_owned(), definition)],
                "{name}"
            );
            for earlier in [
                AnalysisProfile::PreElfPltExports,
                AnalysisProfile::PreXbeKernelImports,
                AnalysisProfile::PrePeUnwindInCode,
            ] {
                assert!(exports(earlier).is_empty(), "{name}");
            }
        }
    }

    /// Under the current-signature-reads layer the callee-types layer reads
    /// a callee from its `Current` graph, the graph a sweep of `Current`
    /// makes: a run of `obj_new`, whose graph names the PLT stub of the
    /// image's own `obj_release`, answers the read of its own signature
    /// with the read's answer (`pipeline::SignatureFork`). Before the layer
    /// the read's graph names no stub, so the run answers nothing.
    #[test]
    fn a_run_naming_its_own_exports_answers_the_current_signature_read() {
        use crate::analysis::{AnalysisProfile, analyze_function_with_profile};
        use crate::decompile::{callee_reads, callees, pipeline, profile};
        use crate::strings::{fixtures, import_fixture};

        let root = fixtures::Scratch::new("plt-export-signature-fork");
        let binary_id = import_fixture(
            &root.0,
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/elf_plt/libplt-gcc-O2.x64.so"
            )),
        );
        let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
        let image = crate::image::Image::open(&snapshot).unwrap();
        let names = callees::for_binary(&root.0, &binary_id, Some(&image));
        let obj_new = 0x10d0;
        let graph = analyze_function_with_profile(
            &image,
            obj_new,
            callee_reads::SIGNATURE_LIMITS,
            AnalysisProfile::Current,
            None,
        )
        .unwrap();
        assert!(
            graph
                .warnings
                .iter()
                .any(|warning| crate::analysis::parse_plt_export(warning).is_some())
        );
        for (requested, answers) in [
            (profile::current(), true),
            (profile::before_current_signature_reads(), false),
        ] {
            let selected = profile::for_graph_with_callees(requested, &graph, names.as_ref());
            let shadow = profile::without_callee_types(selected);
            assert_eq!(shadow.has_current_signature_reads(), answers);
            // `AnalysisProfile` has no `Debug`.
            assert!(
                callee_reads::signature_analysis_profile(&image, shadow)
                    == if answers {
                        AnalysisProfile::Current
                    } else {
                        callee_reads::pinned_analysis_profile(&image)
                    }
            );
            let context = pipeline::Context::for_profile(selected);
            let plain = pipeline::run_owned_with(graph.clone(), &context, names.as_ref());
            let mut fork = pipeline::SignatureFork::new(shadow, names.as_ref());
            let forked = pipeline::run_owned_with_signature(
                graph.clone(),
                &context,
                names.as_ref(),
                Some(&mut fork),
            );
            // The run's own output is the same with or without the fork.
            assert_eq!(format!("{forked:?}"), format!("{plain:?}"));
            let read = callee_reads::body_signature(&image, obj_new, shadow, names.as_ref());
            match fork.answer() {
                Some(answer) => {
                    assert!(answers);
                    assert_eq!(answer, read);
                    assert!(read.is_some());
                }
                None => assert!(!answers),
            }
        }
    }

    #[test]
    fn plt_export_names_demangle_only_when_requested() {
        let mut g = graph(&[
            "plt export: stub 0x1060 jumps through slot 0x4008, bound to the symbol _ZN9ReportApi10ExecuteSqlEPKcS1_, which this image defines at 0x2000; the call is a call to the symbol",
        ]);
        g.architecture = "aarch64".to_owned();
        let raw = ElfPltExports::for_graph_demangled(&g, &NoCallees, false).expect("raw");
        assert_eq!(raw.name(0x1060).as_deref(), Some("_ZN9ReportApi10ExecuteSqlEPKcS1_"));
        let dem = ElfPltExports::for_graph_demangled(&g, &NoCallees, true).expect("demangled");
        assert_eq!(dem.name(0x1060).as_deref(), Some("ReportApi::ExecuteSql"));
    }

    struct Arm32Stub;
    impl CalleeSource for Arm32Stub {
        fn arm32_plt_name(&self, address: u64) -> Option<String> {
            (address == 0xc770).then(|| "srtp_crypto_alloc".to_owned())
        }
    }

    #[test]
    fn arm32_plt_names_gate_on_native_cleanups() {
        let mut g = graph(&[]);
        g.architecture = "arm".to_owned();
        assert!(ElfPltExports::for_graph_demangled(&g, &Arm32Stub, false).is_none());
        let wrapped = ElfPltExports::for_graph_demangled(&g, &Arm32Stub, true).expect("wrapped");
        assert_eq!(wrapped.name(0xc770).as_deref(), Some("srtp_crypto_alloc"));
        assert_eq!(wrapped.start(0xc770), Some(Start::Function));
    }
}
