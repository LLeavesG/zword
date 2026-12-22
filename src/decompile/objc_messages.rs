//! Objective-C message sends of one decompiled function: the selector and,
//! where it is soundly known, the class of the receiver at each call to
//! `objc_msgSend`, its super, struct-return and floating-point variants, and
//! the `objc_msgSend$<selector>` stubs of newer toolchains.
//!
//! What each fact rests on is kept with it:
//!
//! * the selector is observed when the selector argument (x1 / rsi; rdx for
//!   the x86-64 `_stret` entry points) is a load from a slot the image's
//!   metadata lists as a selector reference, or when the callee is a
//!   selector stub whose name the metadata (or a symbol) gives; it is
//!   inferred when SSA data flow joins loads of selector references that all
//!   hold the same selector;
//! * the receiver is a class object when the receiver argument is a load
//!   from a class reference (observed slot, the class the metadata names);
//!   `self` when it is the entry value of the receiver register in a
//!   function the name tables call `-[Class selector]` or `+[Class
//!   selector]` (the runtime calls an IMP with its receiver there, so the
//!   class is the method's class or a subclass of it); `super` at a call to
//!   `objc_msgSendSuper2` / `objc_msgSendSuper` in such a method (lookup
//!   starts at the method's class's superclass). Anything else is unknown:
//!   no class is guessed.
//!
//! [`annotate`] prints each send as a comment on its call's line, after the
//! call, which is printed as before (see `docs/pseudocode-semantics.md`),
//! and names the method a function implements above its definition.

use super::calls::{ArgPlace, CallTable, CalleeSource, RecoveredCall};
use super::hir::{ArgLoc, CallSite, Function, Op, Terminator, ValueId, VarId};
use super::id_hash::IdMap;
use super::origin::InsnIx;
use crate::ssa::Variable;

/// Phi inputs followed back for one selector or receiver.
const MAX_PHI_VISITS: usize = 32;
/// Longest selector or class name printed in a comment.
const MAX_PRINTED_NAME: usize = 256;

/// The runtime entry point a send calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Entry {
    /// `objc_msgSend`, `objc_msgSend_fpret`, `objc_msgSend_fp2ret`.
    Send,
    /// `objc_msgSend_stret` (x86-64: the struct return pointer comes first).
    SendStret,
    /// `objc_msgSendSuper2` / `objc_msgSendSuper` (and their `_stret`
    /// forms): the first argument is a `struct objc_super *`.
    Super,
    SuperStret,
    /// An `objc_msgSend$<selector>` stub at this address.
    Stub(u64),
}

impl Entry {
    fn of(name: &str) -> Option<Self> {
        match name {
            "objc_msgSend" | "objc_msgSend_fpret" | "objc_msgSend_fp2ret" => Some(Self::Send),
            "objc_msgSend_stret" => Some(Self::SendStret),
            "objc_msgSendSuper2" | "objc_msgSendSuper" => Some(Self::Super),
            "objc_msgSendSuper2_stret" | "objc_msgSendSuper_stret" => Some(Self::SuperStret),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Send => "objc_msgSend",
            Self::SendStret => "objc_msgSend_stret",
            Self::Super => "objc_msgSendSuper2",
            Self::SuperStret => "objc_msgSendSuper2_stret",
            Self::Stub(_) => "objc_msgSend_stub",
        }
    }

    fn is_super(self) -> bool {
        matches!(self, Self::Super | Self::SuperStret)
    }
}

/// What the selector of a send rests on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectorBasis {
    /// Observed: the argument is a load from this selector reference.
    SelectorReference(u64),
    /// Observed: the name of the selector stub the call reaches.
    StubName(u64),
    /// Inferred: SSA joins loads of these selector references, which all
    /// hold the selector.
    Dataflow(Vec<u64>),
}

impl SelectorBasis {
    pub fn observed(&self) -> bool {
        !matches!(self, Self::Dataflow(_))
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::SelectorReference(_) => "selector_reference",
            Self::StubName(_) => "stub_name",
            Self::Dataflow(_) => "dataflow",
        }
    }
}

/// What is known of the receiver of a send.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Receiver {
    /// The class object itself, loaded from this class reference: the
    /// lookup is the class's class methods.
    ClassObject {
        class: String,
        slot: u64,
    },
    /// The result of `objc_alloc` / `objc_allocWithZone` / `objc_alloc_init`
    /// / `objc_opt_new` on a class loaded from this class reference: an
    /// instance of exactly that class, unless the class overrides `+alloc`
    /// (which the caller checks against the class tables).
    Allocated {
        class: String,
        slot: u64,
        allocator: String,
    },
    /// `self` of a method of `class`: an instance (an instance method) or
    /// the class object (a class method) of the class or of a subclass.
    SelfOf {
        class: String,
        class_method: bool,
    },
    /// `super` in a method of `class`: lookup starts at its superclass.
    Super {
        class: String,
        class_method: bool,
    },
    Unknown,
}

impl Receiver {
    pub fn label(&self) -> &'static str {
        match self {
            Self::ClassObject { .. } => "class_reference",
            Self::Allocated { .. } => "allocated_instance",
            Self::SelfOf { .. } => "self",
            Self::Super { .. } => "super",
            Self::Unknown => "unknown",
        }
    }

    pub fn class(&self) -> Option<&str> {
        match self {
            Self::ClassObject { class, .. }
            | Self::Allocated { class, .. }
            | Self::SelfOf { class, .. }
            | Self::Super { class, .. } => Some(class),
            Self::Unknown => None,
        }
    }
}

/// One message send.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MessageSend {
    /// Address of the call (or tail jump) instruction.
    pub address: u64,
    /// The call instruction in the function's instruction table.
    pub instruction: InsnIx,
    pub entry: Entry,
    pub selector: String,
    pub selector_basis: SelectorBasis,
    pub receiver: Receiver,
    pub tail: bool,
}

/// The method a function implements, by the name the tables give its
/// entry: `(class, class_method, selector)` of `-[Class sel]`,
/// `+[Class sel]` or `-[Class(Category) sel]`.
///
/// The name source answers this through `objc_class_ref` at the IMP's
/// address (see `callees::Builder::objc`), so the answer is recorded in a
/// decompilation's callee log like every other.
pub fn method_of(callees: &dyn CalleeSource, entry: u64) -> Option<(String, bool, String)> {
    let name = callees.objc_class_ref(entry)?;
    let (class_method, class, _, selector) = crate::macho_meta_query::parse_method_name(&name)?;
    (!class.is_empty() && !selector.is_empty())
        .then(|| (class.to_owned(), class_method, selector.to_owned()))
}

/// The runtime entry point and, for a stub, the selector its name carries.
fn entry_of(call: &RecoveredCall, callees: &dyn CalleeSource) -> Option<(Entry, Option<String>)> {
    if let Some(entry) = call.name.as_deref().and_then(Entry::of) {
        return Some((entry, None));
    }
    // A selector stub is printed as `objc_msgSend_<selector as identifier>`;
    // the selector itself is the name source's answer for the stub's
    // address (see `callees::Builder::objc`).
    if !call.name.as_deref()?.starts_with("objc_msgSend_") {
        return None;
    }
    let target = call.target?;
    let selector = callees.objc_selector(target)?;
    (!selector.is_empty()).then_some((Entry::Stub(target), Some(selector)))
}

fn root_of(function: &Function, var: VarId) -> Option<&str> {
    match &function.vars.get(var as usize)?.variable {
        Variable::Register { root } => Some(root.as_str()),
        _ => None,
    }
}

/// The recorded call site of every call and tail call, by the instruction
/// call recovery gives it (`calls::recover`).
fn call_sites(function: &Function) -> IdMap<InsnIx, &CallSite> {
    let mut out = IdMap::default();
    for block in &function.blocks {
        for &id in &block.body {
            let value = function.value(id);
            if let Op::Call(site) = &value.op
                && let Some(&instruction) = function.origins.members(value.origin).first()
            {
                out.insert(instruction, site.as_ref());
            }
        }
        if let Terminator::TailCall { site, .. } = &block.term
            && block.insn_count > 0
        {
            out.insert(block.first_insn + block.insn_count - 1, site.as_ref());
        }
    }
    out
}

/// The value register `arm` / `x86` holds at the call: the recorded
/// candidate argument (the runtime's entry points always read the receiver
/// and selector registers), else the recovered argument.
fn argument(
    function: &Function,
    call: &RecoveredCall,
    site: Option<&CallSite>,
    arm: &str,
    x86: &str,
) -> Option<ValueId> {
    let named = |var: VarId| root_of(function, var).is_some_and(|root| root == arm || root == x86);
    if !call.variadic_spill_stores.is_empty()
        && let Some(value) = call.args.iter().find_map(|arg| match arg.place {
            ArgPlace::Register(var) if named(var) => Some(arg.value),
            _ => None,
        })
    {
        return Some(value);
    }
    site.and_then(|site| {
        site.args.iter().find_map(|arg| {
            let ArgLoc::Register(var) = arg.loc;
            named(var).then_some(arg.value)
        })
    })
    .or_else(|| {
        call.args.iter().find_map(|arg| match arg.place {
            ArgPlace::Register(var) if named(var) => Some(arg.value),
            _ => None,
        })
    })
}

/// The constant slot a value is loaded from.
fn slot_of(function: &Function, value: ValueId) -> Option<u64> {
    let Op::Load { addr, .. } = function.values.get(value as usize)?.op else {
        return None;
    };
    match function.values.get(addr as usize)?.op {
        Op::Const(address) => u64::try_from(address.get()).ok(),
        _ => None,
    }
}

/// The selector a value holds: one load of a selector reference
/// (observed), or a join whose every input resolves to the same selector
/// (inferred).
fn selector_of(
    function: &Function,
    value: ValueId,
    callees: &dyn CalleeSource,
) -> Option<(String, SelectorBasis)> {
    if let Some(slot) = slot_of(function, value) {
        return callees
            .objc_selector(slot)
            .map(|selector| (selector, SelectorBasis::SelectorReference(slot)));
    }
    let mut pending = vec![value];
    let mut seen = Vec::new();
    let mut slots = Vec::new();
    let mut found: Option<String> = None;
    while let Some(next) = pending.pop() {
        if seen.contains(&next) {
            continue;
        }
        if seen.len() >= MAX_PHI_VISITS {
            return None;
        }
        seen.push(next);
        match &function.values.get(next as usize)?.op {
            Op::Phi { inputs, .. } => pending.extend(inputs.iter().map(|(_, input)| *input)),
            _ => {
                let slot = slot_of(function, next)?;
                let selector = callees.objc_selector(slot)?;
                if found.as_ref().is_some_and(|known| *known != selector) {
                    return None;
                }
                found = Some(selector);
                if !slots.contains(&slot) {
                    slots.push(slot);
                }
            }
        }
    }
    let selector = found?;
    slots.sort_unstable();
    Some((selector, SelectorBasis::Dataflow(slots)))
}

/// Runtime allocators whose result is an instance of the class passed in
/// the first argument (`objc/objc-internal.h`, `NSObject.mm`).
const ALLOCATORS: [&str; 4] = [
    "objc_alloc",
    "objc_allocWithZone",
    "objc_alloc_init",
    "objc_opt_new",
];

/// The class a value was allocated from: the result of an allocator call
/// whose first argument is a load from a class reference.
fn allocated_from(
    function: &Function,
    calls: &CallTable,
    value: ValueId,
    callees: &dyn CalleeSource,
) -> Option<Receiver> {
    let Op::CallResult { call, .. } = function.values.get(value as usize)?.op else {
        return None;
    };
    let recovered = calls.of_value(call)?;
    let allocator = recovered
        .name
        .as_deref()
        .filter(|name| ALLOCATORS.contains(name))?;
    let site = match &function.values.get(call as usize)?.op {
        Op::Call(site) => Some(site.as_ref()),
        _ => None,
    };
    let class_arg = argument(function, recovered, site, "x0", "rdi")?;
    let slot = slot_of(function, class_arg)?;
    let class = callees.objc_class_ref(slot)?;
    Some(Receiver::Allocated {
        class,
        slot,
        allocator: allocator.to_owned(),
    })
}

/// Whether a value is the entry value of the receiver register (x0 / rdi),
/// directly or through joins of that value only.
fn is_entry_receiver(function: &Function, value: ValueId) -> bool {
    let mut pending = vec![value];
    let mut seen = Vec::new();
    while let Some(next) = pending.pop() {
        if seen.contains(&next) {
            continue;
        }
        if seen.len() >= MAX_PHI_VISITS {
            return false;
        }
        seen.push(next);
        let Some(found) = function.values.get(next as usize) else {
            return false;
        };
        match &found.op {
            Op::Phi { inputs, .. } => pending.extend(inputs.iter().map(|(_, input)| *input)),
            Op::LiveIn(var) => match function.vars.get(*var as usize).map(|var| &var.variable) {
                Some(Variable::Register { root }) if root == "x0" || root == "rdi" => {}
                _ => return false,
            },
            _ => return false,
        }
    }
    !seen.is_empty()
}

/// Every message send of a function whose selector is recovered, in call
/// table order, and how many sends had none.
pub fn sends(
    function: &Function,
    calls: &CallTable,
    callees: &dyn CalleeSource,
) -> (Vec<MessageSend>, usize) {
    let owner = method_of(callees, function.entry);
    let sites = call_sites(function);
    let mut out = Vec::new();
    let mut unresolved = 0;
    for call in &calls.calls {
        let Some((entry, stub_selector)) = entry_of(call, callees) else {
            continue;
        };
        let Some(address) = function
            .insns
            .get(call.instruction as usize)
            .map(|insn| insn.address)
        else {
            continue;
        };
        let site = sites.get(&call.instruction).copied();
        let stret = matches!(entry, Entry::SendStret | Entry::SuperStret);
        let (receiver_arg, selector_arg) = if stret {
            (
                argument(function, call, site, "x1", "rsi"),
                argument(function, call, site, "x2", "rdx"),
            )
        } else {
            (
                argument(function, call, site, "x0", "rdi"),
                argument(function, call, site, "x1", "rsi"),
            )
        };
        let selector = match (entry, stub_selector) {
            (Entry::Stub(stub), Some(selector)) => Some((selector, SelectorBasis::StubName(stub))),
            _ => selector_arg.and_then(|value| selector_of(function, value, callees)),
        };
        let Some((selector, selector_basis)) = selector else {
            unresolved += 1;
            continue;
        };
        let receiver = if entry.is_super() {
            match &owner {
                Some((class, class_method, _)) => Receiver::Super {
                    class: class.clone(),
                    class_method: *class_method,
                },
                None => Receiver::Unknown,
            }
        } else {
            receiver_arg.map_or(Receiver::Unknown, |value| {
                if let Some(slot) = slot_of(function, value)
                    && let Some(class) = callees.objc_class_ref(slot)
                {
                    Receiver::ClassObject { class, slot }
                } else if let Some(allocated) = allocated_from(function, calls, value, callees) {
                    allocated
                } else if let Some((class, class_method, _)) = &owner
                    && is_entry_receiver(function, value)
                {
                    Receiver::SelfOf {
                        class: class.clone(),
                        class_method: *class_method,
                    }
                } else {
                    Receiver::Unknown
                }
            })
        };
        out.push(MessageSend {
            address,
            instruction: call.instruction,
            entry,
            selector,
            selector_basis,
            receiver,
            tail: call.tail,
        });
    }
    (out, unresolved)
}

/// A name from the image as it may appear inside a C comment: printable
/// ASCII without `*/`, cut to a bound.
pub fn comment_safe(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        if out.len() >= MAX_PRINTED_NAME {
            out.push_str("...");
            break;
        }
        if c.is_ascii_graphic() && c != '*' && c != '\\' {
            out.push(c);
        } else {
            out.push('?');
        }
    }
    out
}

/// The comment printed after a send's call.
pub fn comment(send: &MessageSend) -> String {
    let selector = comment_safe(&send.selector);
    let mut text = match &send.receiver {
        Receiver::ClassObject { class, .. } => format!("[{} {selector}]", comment_safe(class)),
        Receiver::Allocated {
            class, allocator, ..
        } => format!(
            "[({} instance) {selector}] receiver from {allocator}",
            comment_safe(class)
        ),
        Receiver::SelfOf {
            class,
            class_method,
        } => format!(
            "[self {selector}] self: {} {} or a subclass",
            if *class_method {
                "class"
            } else {
                "instance of"
            },
            comment_safe(class)
        ),
        Receiver::Super { class, .. } => {
            format!(
                "[super {selector}] lookup from the superclass of {}",
                comment_safe(class)
            )
        }
        Receiver::Unknown => format!("[? {selector}] receiver class unknown"),
    };
    if !send.selector_basis.observed() {
        text.push_str("; selector inferred");
    }
    format!("/* objc: {text} */")
}

/// Print every send of the function as a comment at the end of the line
/// that holds its call (lines that cite the call instruction), and name the
/// Objective-C method the function implements above its definition.
/// Returns how many sends were annotated.
pub fn annotate(
    function: &Function,
    calls: &CallTable,
    callees: &dyn CalleeSource,
    decompilation: &mut crate::decompile::Decompilation,
) -> usize {
    let (found, _) = sends(function, calls, callees);
    let mut annotated = 0;
    // The line of each send: the first that cites its call instruction's
    // bytes (profiles with call-site evidence), else the first whose callee
    // name token was derived from the call instruction.
    let names_call = |line: &crate::decompile::SourceLine, send: &MessageSend| {
        line.tokens.iter().any(|token| {
            matches!(
                token.kind,
                super::tokens::TokenKind::Function | super::tokens::TokenKind::Import
            ) && function
                .origins
                .members(token.origin)
                .contains(&send.instruction)
        })
    };
    let mut at: Vec<(usize, usize)> = Vec::new();
    for (index, send) in found.iter().enumerate() {
        let lines = &decompilation.lines;
        let line = lines
            .iter()
            .position(|line| {
                line.call_sites
                    .iter()
                    .any(|site| site.source.address == send.address)
            })
            .or_else(|| lines.iter().position(|line| names_call(line, send)));
        if let Some(line) = line {
            at.push((line, index));
        }
    }
    at.sort_unstable();
    for (line, index) in at {
        let line = &mut decompilation.lines[line];
        line.text.push(' ');
        line.text.push_str(&comment(&found[index]));
        annotated += 1;
    }
    if let Some((class, class_method, selector)) = method_of(callees, function.entry) {
        let name = format!(
            "// Objective-C method: {}[{} {}]",
            if class_method { '+' } else { '-' },
            comment_safe(&class),
            comment_safe(&selector)
        );
        let definition = calls
            .definition_name
            .clone()
            .unwrap_or_else(|| format!("sub_{:x}", function.entry));
        let call = format!(" {definition}(");
        let at = decompilation
            .lines
            .iter()
            .position(|line| line.text.contains(&call))
            .unwrap_or(0);
        decompilation.lines.insert(
            at,
            crate::decompile::SourceLine {
                text: name,
                source: None,
                call_sites: Vec::new(),
                stack_accesses: Vec::new(),
                tokens: Vec::new(),
            },
        );
    }
    annotated
}
