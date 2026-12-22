//! Stack canary checks of x86-64 code built with a stack protector.
//!
//! GCC and Clang (`-fstack-protector`) protect a frame on x86-64 System V
//! by copying the thread's guard word, which the ABI keeps at `fs:0x28`,
//! into a slot of the frame in the prologue, and comparing the slot with
//! the guard again before each return; a difference calls
//! `__stack_chk_fail`, which does not return. The comparison is a `cmp` or
//! `sub` (`xor` in older compilers) of the reloaded slot with a fresh load
//! of `fs:0x28`, whose result decides the branch and, after `sub` or
//! `xor`, stays in the register.
//!
//! The pass recognises that pairing and nothing else: one 64-bit store of
//! the 64-bit load of `fs_base + 0x28` into a frame slot that no other
//! store overlaps and whose address no value uses, and a comparison
//! (equality), subtraction or exclusive or of a 64-bit reload of exactly
//! that slot, in a block the store's block dominates (after the store in
//! its own block), with a load of `fs_base + 0x28`. Under one stated
//! assumption, that the canary is intact when it is checked (the frame
//! slot still holds what the prologue stored and the guard word did not
//! change), the comparison is known: equal. The pass replaces the
//! comparison by its constant and the subtraction or exclusive or by zero,
//! with an assumed basis; simplification then folds the branch to
//! `__stack_chk_fail` away and drops the loads nothing reads any more.
//! Nothing else changes: the store into the frame stays in the function
//! (the printer leaves it out of the text and says so, see `condense`),
//! and the IR and the SSA keep the check whole.
//!
//! A run in which the assumption fails (a write past a buffer of the
//! frame) is the run the protector stops; the text describes the others.
//! The native replay of the gate compares exactly those: a run whose
//! canary changed never completes in the original.
//!
//! Darwin keeps the guard in a variable of libSystem, `___stack_chk_guard`,
//! which code reaches through its `__got` entry: the guard is the 64-bit
//! load at the address the entry holds, and the frame slot is relative to
//! `sp` on AArch64. The use-types layer (`PassSet::USE_TYPES`) recognises
//! that form too, by the entry's binding (`LiteralSource::import_pointer`:
//! an unauthenticated bind of the slot to `___stack_chk_guard` of
//! `/usr/lib/libSystem.B.dylib`), under the same assumption and with the
//! same all-or-nothing rule, except that a read of the reloaded copy in a
//! block only the failing arm of a folded check reaches is no read: AArch64
//! keeps the copy in a register up to the call of `__stack_chk_fail`, whose
//! candidate arguments read it, and that block does not run under the
//! assumption. Earlier profiles keep the check in the text.

use super::calls::{Frame, entry_stack_offset};
use super::hir::{Function, IntrinsicDef, Op, Pred, Terminator, ValueId, VarId};
use super::literals::LiteralSource;
use super::origin::Basis;
use super::simplify;
use crate::ir::BinaryOp;
use crate::ssa::Variable;

/// The ABI's offset of the stack guard in the thread control block.
const GUARD_OFFSET: u128 = 0x28;
/// Copies of the guard into the frame a function may make for the pass to
/// look at it: a protected frame has one. With more, nothing is folded, so
/// that the work stays linear in the size of the function.
const MAX_GUARD_COPIES: usize = 4;

fn var_of(function: &Function, wanted: impl Fn(&Variable) -> bool) -> Option<VarId> {
    function
        .vars
        .iter()
        .position(|var| wanted(&var.variable))
        .and_then(|index| VarId::try_from(index).ok())
}

/// The variable of the `fs` segment base, when the function reads it.
fn fs_base(function: &Function) -> Option<VarId> {
    var_of(
        function,
        |variable| matches!(variable, Variable::SegmentBase { segment } if segment == "fs"),
    )
}

fn rsp(function: &Function) -> Option<VarId> {
    var_of(
        function,
        |variable| matches!(variable, Variable::Register { root } if root == "rsp"),
    )
}

/// The stack pointer of a function that reads Darwin's guard: `rsp`, or
/// AArch64's `sp`.
pub fn darwin_stack_pointer(function: &Function) -> Option<VarId> {
    rsp(function).or_else(|| {
        var_of(
            function,
            |variable| matches!(variable, Variable::Register { root } if root == "sp"),
        )
    })
}

/// Where a function finds the stack guard.
#[derive(Clone, Copy)]
enum Guard<'a> {
    /// At `fs_base + 0x28` (x86-64 System V).
    Fs(VarId),
    /// At `tpidr_el0 + 0x28` (Android/Linux AArch64, `PassSet::NATIVE_CLEANUPS`).
    Aarch64Tpidr,
    /// At the address a `__got` entry bound to `___stack_chk_guard` holds
    /// (Darwin, the use-types layer).
    Darwin(&'a dyn LiteralSource),
}

impl Guard<'_> {
    /// Whether `id` is the 64-bit load of the stack guard.
    fn loads(self, function: &Function, id: ValueId) -> bool {
        match self {
            Guard::Fs(fs) => guard_load(function, fs, id),
            Guard::Aarch64Tpidr => aarch64_tls_guard_load(function, id),
            Guard::Darwin(source) => darwin_guard_load(function, source, id),
        }
    }
}

/// The `Op::Intrinsic` tuple id if `id` is the result of reading AArch64's
/// `tpidr_el0` system register.
pub fn aarch64_tpidr_read(function: &Function, id: ValueId) -> Option<ValueId> {
    let Op::Result {
        of: tuple,
        index: 0,
    } = function.values.get(id as usize)?.op
    else {
        return None;
    };
    let Op::Intrinsic { name, .. } = function.values.get(tuple as usize)?.op else {
        return None;
    };
    let Some(IntrinsicDef::Effect { effect, .. }) = function.intrinsics.get(name as usize)
    else {
        return None;
    };
    matches!(
        &**effect,
        crate::ir::Effect::Aarch64System {
            op: crate::ir::Aarch64SystemOp::ReadRegister,
            name,
            ..
        } if name == "tpidr_el0"
    )
    .then_some(tuple)
}

/// `(res_id, tuple_id)` if `id` is the 64-bit load of `*(tpidr_el0 + 0x28)`.
pub fn aarch64_tls_guard_tpidr(function: &Function, id: ValueId) -> Option<(ValueId, ValueId)> {
    let value = function.values.get(id as usize)?;
    let Op::Load { addr, .. } = value.op else {
        return None;
    };
    if value.bits != 64 {
        return None;
    }
    let Op::Bin(BinaryOp::Add, a, b) = function.value(addr).op else {
        return None;
    };
    let is_offset = |v: ValueId| matches!(function.value(v).op, Op::Const(c) if c == GUARD_OFFSET);
    if is_offset(b) {
        return aarch64_tpidr_read(function, a).map(|tuple| (a, tuple));
    }
    if is_offset(a) {
        return aarch64_tpidr_read(function, b).map(|tuple| (b, tuple));
    }
    None
}

/// Whether `id` is the 64-bit load of AArch64's TLS stack guard `*(tpidr_el0 + 0x28)`.
pub fn aarch64_tls_guard_load(function: &Function, id: ValueId) -> bool {
    aarch64_tls_guard_tpidr(function, id).is_some()
}

/// The guard source of `function` and its stack pointer: the `fs` form
/// when the function reads `fs`, AArch64 `tpidr_el0 + 0x28` when enabled,
/// else Darwin's when `source` is given.
fn guard_of_with<'a>(
    function: &Function,
    source: Option<&'a dyn LiteralSource>,
    aarch64_tls: bool,
) -> Option<(Guard<'a>, VarId)> {
    if let (Some(fs), Some(sp)) = (fs_base(function), rsp(function)) {
        return Some((Guard::Fs(fs), sp));
    }
    if aarch64_tls
        && let Some(sp) = darwin_stack_pointer(function)
        && (0..function.values.len() as ValueId).any(|id| aarch64_tls_guard_load(function, id))
    {
        return Some((Guard::Aarch64Tpidr, sp));
    }
    Some((Guard::Darwin(source?), darwin_stack_pointer(function)?))
}

/// Whether `id` is the 64-bit load of the stack guard at `fs_base + 0x28`.
pub fn is_guard_load(function: &Function, id: ValueId) -> bool {
    let Some(fs) = fs_base(function) else {
        return false;
    };
    guard_load(function, fs, id)
}

/// Whether `id` is the 64-bit load of Darwin's stack guard: a load at the
/// address a 64-bit load of a constant slot gives, the slot a `__got` entry
/// the loader binds to `___stack_chk_guard` of libSystem.
pub fn darwin_guard_load(function: &Function, source: &dyn LiteralSource, id: ValueId) -> bool {
    let Some(value) = function.values.get(id as usize) else {
        return false;
    };
    let Op::Load { addr, .. } = value.op else {
        return false;
    };
    let pointer = function.value(addr);
    let Op::Load { addr: slot, .. } = pointer.op else {
        return false;
    };
    if value.bits != 64 || pointer.bits != 64 {
        return false;
    }
    let Op::Const(slot) = function.value(slot).op else {
        return false;
    };
    u64::try_from(slot.get())
        .ok()
        .and_then(|slot| source.import_pointer(slot))
        .is_some_and(|import| {
            import.raw == super::literals::DARWIN_STACK_GUARD
                && import.library.as_deref() == Some(super::darwin_stack_check::LIBSYSTEM)
        })
}

fn guard_load(function: &Function, fs: VarId, id: ValueId) -> bool {
    let Some(value) = function.values.get(id as usize) else {
        return false;
    };
    let Op::Load { addr, .. } = value.op else {
        return false;
    };
    if value.bits != 64 {
        return false;
    }
    let Op::Bin(BinaryOp::Add, a, b) = function.value(addr).op else {
        return false;
    };
    let is_fs = |id: ValueId| matches!(function.value(id).op, Op::LiveIn(var) if var == fs);
    let is_offset =
        |id: ValueId| matches!(function.value(id).op, Op::Const(c) if c == GUARD_OFFSET);
    (is_fs(a) && is_offset(b)) || (is_offset(a) && is_fs(b))
}

/// Frame slots, by entry-relative offset, that hold the stack guard: one
/// store of the guard there, no other store overlapping the slot, and no
/// value using an address in it.
pub fn guard_slots(function: &Function) -> Vec<(ValueId, i64)> {
    guard_slots_from(function, None)
}

/// As `guard_slots`; with `source` (the use-types layer) Darwin's guard is
/// one too.
pub fn guard_slots_from(
    function: &Function,
    source: Option<&dyn LiteralSource>,
) -> Vec<(ValueId, i64)> {
    guard_slots_from_with(function, source, false)
}

/// As `guard_slots_from`, optionally including AArch64 `*(tpidr_el0 + 0x28)`
/// (`PassSet::NATIVE_CLEANUPS`).
pub fn guard_slots_from_with(
    function: &Function,
    source: Option<&dyn LiteralSource>,
    aarch64_tls: bool,
) -> Vec<(ValueId, i64)> {
    let Some((guard, sp)) = guard_of_with(function, source, aarch64_tls) else {
        return Vec::new();
    };
    let mut slots: Vec<(ValueId, i64)> = Vec::new();
    for block in &function.blocks {
        for &id in &block.body {
            if let Op::Store { addr, v, .. } = function.value(id).op
                && guard.loads(function, v)
                && let Some(offset) = entry_stack_offset(function, addr, sp)
            {
                slots.push((id, offset));
            }
        }
    }
    if slots.is_empty() || slots.len() > MAX_GUARD_COPIES {
        return Vec::new();
    }
    let frame = Frame::new(function, sp);
    let overlaps =
        |a: i64, a_bytes: i64, b: i64| a < b.saturating_add(8) && b < a.saturating_add(a_bytes);
    slots.retain(|&(store, offset)| {
        !frame.escapes(offset)
            && function.values.iter().enumerate().all(|(id, value)| {
                let Op::Store { addr, v, .. } = value.op else {
                    return true;
                };
                id as ValueId == store
                    || entry_stack_offset(function, addr, sp).is_none_or(|other| {
                        !overlaps(other, i64::from(function.value(v).bits.div_ceil(8)), offset)
                    })
            })
    });
    // A slot stored twice is not one guard copy.
    let offsets: Vec<i64> = slots.iter().map(|&(_, offset)| offset).collect();
    slots.retain(|&(_, offset)| offsets.iter().filter(|&&o| o == offset).count() == 1);
    slots
}

/// Fold the canary checks of the function under the assumption that the
/// canary is intact. Returns whether anything changed.
pub fn run(function: &mut Function) -> bool {
    run_from(function, None)
}

/// The use-types layer: fold the checks of Darwin's canary only, where the
/// function's guard is not the one at `fs:0x28` (see `run_from`).
pub fn run_darwin(function: &mut Function, source: &dyn LiteralSource) -> bool {
    // A function that reads `fs` on x86-64 has the other guard, which
    // `run` folds where it always has.
    !(fs_base(function).is_some() && rsp(function).is_some()) && run_from(function, Some(source))
}

/// `PassSet::NATIVE_CLEANUPS`: fold AArch64 `*(tpidr_el0 + 0x28)` canary checks.
pub fn run_aarch64_tls(function: &mut Function) -> bool {
    !(fs_base(function).is_some() && rsp(function).is_some()) && run_with_guard(function, None, true)
}

/// As `run`; with `source` (the use-types layer) the checks of Darwin's
/// guard are folded too.
pub fn run_from(function: &mut Function, source: Option<&dyn LiteralSource>) -> bool {
    run_with_guard(function, source, false)
}

fn run_with_guard(
    function: &mut Function,
    source: Option<&dyn LiteralSource>,
    aarch64_tls: bool,
) -> bool {
    let Some((guard, sp)) = guard_of_with(function, source, aarch64_tls) else {
        return false;
    };
    let slots = guard_slots_from_with(function, source, aarch64_tls);
    if slots.is_empty() {
        return false;
    }
    // Where each placed value is: block and position.
    let mut place: Vec<Option<(usize, usize)>> = vec![None; function.values.len()];
    for (index, block) in function.blocks.iter().enumerate() {
        for (position, &id) in block.body.iter().enumerate() {
            if let Some(slot) = place.get_mut(id as usize) {
                *slot = Some((index, position));
            }
        }
    }
    // The blocks each slot's store block dominates, along the immediate
    // dominators: each block is decided once per slot.
    let dominated: Vec<Vec<bool>> = slots
        .iter()
        .map(|&(store, _)| match place[store as usize] {
            Some((stored, _)) => dominated_by(function, stored),
            None => vec![false; function.blocks.len()],
        })
        .collect();
    // The reloads of a guard slot that the guard's store comes before on
    // every path, by value.
    let mut reloads = vec![false; function.values.len()];
    for (id, value) in function.values.iter().enumerate() {
        let Op::Load { addr, .. } = value.op else {
            continue;
        };
        reloads[id] = value.bits == 64
            && entry_stack_offset(function, addr, sp).is_some_and(|offset| {
                slots
                    .iter()
                    .zip(&dominated)
                    .any(|(&(store, at), dominated)| {
                        at == offset
                            && match (place[store as usize], place[id]) {
                                (Some((stored, before)), Some((loaded, after))) => {
                                    if stored == loaded {
                                        before < after
                                    } else {
                                        dominated[loaded]
                                    }
                                }
                                _ => false,
                            }
                    })
            });
    }
    let reload = |id: ValueId| reloads.get(id as usize).copied().unwrap_or(false);
    let pair = |a: ValueId, b: ValueId| {
        (reload(a) && guard.loads(function, b)) || (reload(b) && guard.loads(function, a))
    };
    let mut folded: Vec<(ValueId, u128)> = Vec::new();
    for block in &function.blocks {
        for &id in &block.body {
            match function.value(id).op {
                Op::Cmp {
                    pred: Pred::Eq,
                    a,
                    b,
                } if pair(a, b) => folded.push((id, 1)),
                Op::Cmp {
                    pred: Pred::Ne,
                    a,
                    b,
                } if pair(a, b) => folded.push((id, 0)),
                Op::Bin(BinaryOp::Subtract | BinaryOp::Xor, a, b) if pair(a, b) => {
                    folded.push((id, 0))
                }
                _ => {}
            }
        }
    }
    // All or nothing: a reload read by anything but a folded check keeps
    // every check, so that the text either shows the canary or says that
    // it rests on it.
    let mut reads_reload = false;
    let mut is_folded_value = vec![false; function.values.len()];
    for &(id, _) in &folded {
        is_folded_value[id as usize] = true;
    }
    let is_folded = |id: ValueId| is_folded_value[id as usize];
    // Darwin's form: a reader in a block that only the failing arm of a
    // folded check reaches is no reader, since the block does not run
    // under the assumption (AArch64 keeps the reload in a register up to
    // the call of `__stack_chk_fail`, whose candidate arguments read it).
    let runs = match guard {
        Guard::Fs(_) => vec![true; function.blocks.len()],
        Guard::Darwin(_) | Guard::Aarch64Tpidr => blocks_that_run(function, &folded),
    };
    for (index, block) in function.blocks.iter().enumerate() {
        if !runs[index] {
            continue;
        }
        for &id in block.phis.iter().chain(&block.body) {
            if is_folded(id) {
                continue;
            }
            function
                .value(id)
                .op
                .for_each_operand(|operand| reads_reload |= reload(operand));
        }
        block
            .term
            .for_each_operand(|operand| reads_reload |= reload(operand));
    }
    if folded.is_empty() || reads_reload {
        return false;
    }
    for &(id, constant) in &folded {
        let value = &mut function.values[id as usize];
        value.op = Op::constant(constant);
        value.basis = Basis::Assumed;
    }
    if matches!(guard, Guard::Aarch64Tpidr) {
        for def in &mut function.intrinsics {
            if let IntrinsicDef::Effect {
                effect,
                side_effect,
                ..
            } = def
                && matches!(
                    &**effect,
                    crate::ir::Effect::Aarch64System {
                        op: crate::ir::Aarch64SystemOp::ReadRegister,
                        name,
                        ..
                    } if name == "tpidr_el0"
                )
            {
                *side_effect = false;
            }
        }
    }
    // A constant is a leaf: it leaves its block.
    for block in &mut function.blocks {
        block
            .body
            .retain(|&placed| !is_folded_value[placed as usize]);
    }
    function.recount();
    true
}

/// The blocks some path from the entry reaches when each branch on a
/// folded check (`folded`: the comparison and its constant) takes the arm
/// its constant selects, as constant propagation will make it.
fn blocks_that_run(function: &Function, folded: &[(ValueId, u128)]) -> Vec<bool> {
    let mut runs = vec![false; function.blocks.len()];
    let mut pending = vec![0_usize];
    while let Some(index) = pending.pop() {
        let Some(block) = function.blocks.get(index) else {
            continue;
        };
        if std::mem::replace(&mut runs[index], true) {
            continue;
        }
        if let Terminator::Branch { cond, then_, else_ } = &block.term {
            if let Some(&(_, constant)) = folded.iter().find(|(id, _)| id == cond) {
                pending.push(if constant == 1 { *then_ } else { *else_ } as usize);
                continue;
            }
            if let Op::Cmp {
                pred: pred @ (Pred::Eq | Pred::Ne),
                a,
                b,
            } = function.value(*cond).op
            {
                let zero =
                    |v: ValueId| matches!(function.value(v).op, Op::Const(c) if c.get() == 0);
                let folded_zero = |v: ValueId| folded.iter().any(|&(id, c)| id == v && c == 0);
                if (folded_zero(a) && zero(b)) || (folded_zero(b) && zero(a)) {
                    let taken = matches!(pred, Pred::Eq);
                    pending.push(if taken { *then_ } else { *else_ } as usize);
                    continue;
                }
            }
        }
        pending.extend(block.succs.iter().map(|&next| next as usize));
    }
    runs
}

/// Whether `root` dominates each block, following the immediate dominators
/// with each block decided once.
fn dominated_by(function: &Function, root: usize) -> Vec<bool> {
    let count = function.blocks.len();
    // `None` while undecided.
    let mut known: Vec<Option<bool>> = vec![None; count];
    if let Some(slot) = known.get_mut(root) {
        *slot = Some(true);
    }
    let mut path = Vec::new();
    for start in 0..count {
        let mut at = start;
        let answer = loop {
            if let Some(answer) = known[at] {
                break answer;
            }
            path.push(at);
            let up = function.blocks[at].idom as usize;
            // The entry (its own dominator), an unreachable block, or a
            // cycle in a malformed tree: not dominated.
            if up == at || up >= count || path.len() > count {
                break false;
            }
            at = up;
        };
        for block in path.drain(..) {
            known[block] = Some(answer);
        }
    }
    known
        .into_iter()
        .map(|answer| answer == Some(true))
        .collect()
}

/// Rounds of dead status removal and simplification at most.
const MAX_STATUS_ROUNDS: usize = 4;

/// `run` and the removal of dead floating-point status updates, then
/// simplification again when either changed something. `pending` asks for
/// the simplification anyway: the caller made constants nothing has
/// propagated yet (`run_darwin`, `sccp::fold_read_only`). `float_slices`
/// is profile bit 66 (`condense_demand::run`).
pub fn run_and_simplify(
    function: &mut Function,
    options: &simplify::Options,
    mut stats: simplify::Stats,
    pending: bool,
    float_slices: bool,
) -> simplify::Stats {
    if stats.limit.is_some() {
        return stats;
    }
    let canary = run(function);
    let mut status =
        super::condense_status::run(function) | super::condense_demand::run(function, float_slices);
    if !(canary || status || pending) {
        return stats;
    }
    // Dropping a dead status update can leave the update before it dead
    // once simplification removed what only the first fed (a join of the
    // flags around a loop): a few rounds of both.
    for round in 0..MAX_STATUS_ROUNDS {
        if round > 0 {
            status = super::condense_status::run(function)
                | super::condense_demand::run(function, float_slices);
            if !status {
                break;
            }
        }
        let again = simplify::run(
            function,
            &simplify::Options {
                work_budget: options.work_budget.saturating_sub(stats.work),
                ..options.clone()
            },
        );
        stats.values_after = again.values_after;
        stats.placed_after = again.placed_after;
        stats.rounds += again.rounds;
        stats.rewrites += again.rewrites;
        stats.forwards += again.forwards;
        stats.merged += again.merged;
        stats.constants += again.constants;
        stats.folded_branches += again.folded_branches;
        stats.removed_blocks += again.removed_blocks;
        stats.dead_values += again.dead_values;
        stats.eliminated_dead += again.eliminated_dead;
        stats.eliminated_forwarded += again.eliminated_forwarded;
        stats.eliminated_never_executed += again.eliminated_never_executed;
        if stats.fired.len() < again.fired.len() {
            stats.fired.resize(again.fired.len(), 0);
        }
        for (total, count) in stats.fired.iter_mut().zip(&again.fired) {
            *total += count;
        }
        stats.limit = again.limit;
        stats.work += again.work;
        if stats.limit.is_some() || !status {
            break;
        }
    }
    stats
}

#[cfg(test)]
#[path = "condense_canary_tests.rs"]
mod tests;
