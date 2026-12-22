//! Staged, deterministic matching of the functions of two builds.
//!
//! Stages: observed names, identical code, then structure to a bounded
//! fixed point. Every collection is walked by ordinal or address, scores
//! are integers in thousandths, and a tie never decides a match: tied
//! candidates are reported as ambiguous groups instead.

use std::collections::{BTreeMap, HashMap};

use crate::function_index::{FunctionIndex, NameKind, evidence};

use super::features::{Features, Hash, RefKind, flag, sequence_hash};

/// Lowest structural score a match needs.
pub(crate) const MIN_SCORE: u32 = 450;
/// How far a runner-up must trail the best candidate on both sides.
pub(crate) const MARGIN: u32 = 50;
const MAX_ROUNDS: u32 = 64;
const MAX_SCORES: u64 = 20_000_000;
const MIN_EXACT_TOKENS: u32 = 3;
/// Largest lists multiplied into candidate pairs.
const MAX_NEIGHBOUR_LIST: usize = 32;
const MAX_BUCKET: usize = 16;
/// Members of an ambiguous group that are stored.
pub(crate) const MAX_GROUP_MEMBERS: usize = 64;

pub(crate) mod basis {
    pub const NAME: u8 = 0;
    pub const IMPORT_THUNK: u8 = 1;
    pub const EXACT_CODE: u8 = 2;
    pub const STRUCTURE: u8 = 3;

    pub fn name(basis: u8) -> &'static str {
        match basis {
            NAME => "name",
            IMPORT_THUNK => "import_thunk",
            EXACT_CODE => "exact_code",
            _ => "structure",
        }
    }
}

/// Which candidate sources proposed a structural match.
pub(crate) mod source {
    pub const CALLEE: u8 = 1;
    pub const CALLER: u8 = 2;
    pub const GAP: u8 = 4;
    pub const SIGNATURE: u8 = 8;

    pub fn names(bits: u8) -> Vec<&'static str> {
        [
            (CALLEE, "callee_of_matched_pair"),
            (CALLER, "caller_of_matched_pair"),
            (GAP, "address_gap_between_matches"),
            (SIGNATURE, "equal_signature"),
        ]
        .iter()
        .filter(|(bit, _)| bits & bit != 0)
        .map(|(_, name)| *name)
        .collect()
    }
}

/// What differs in a changed pair.
pub(crate) mod change {
    pub const INSTRUCTIONS: u8 = 1;
    pub const CALL_TARGETS: u8 = 2;
    pub const STRINGS: u8 = 4;
    pub const CONSTANTS: u8 = 8;
    pub const SIZE: u8 = 16;

    pub fn names(bits: u8) -> Vec<&'static str> {
        [
            (INSTRUCTIONS, "instructions"),
            (CALL_TARGETS, "call_targets"),
            (STRINGS, "strings"),
            (CONSTANTS, "constants"),
            (SIZE, "size"),
        ]
        .iter()
        .filter(|(bit, _)| bits & bit != 0)
        .map(|(_, name)| *name)
        .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pair {
    pub old: u32,
    pub new: u32,
    pub basis: u8,
    pub confidence: u16,
    /// Thousandths; 1000 for identical code and references.
    pub similarity: u16,
    pub identical: bool,
    pub changes: u8,
    /// Candidate sources of a structural match.
    pub sources: u8,
}

#[derive(Debug, Default)]
pub(crate) struct Outcome {
    pub pairs: Vec<Pair>,
    /// Old ordinals with no counterpart and no tie.
    pub removed: Vec<u32>,
    /// New ordinals with no counterpart and no tie.
    pub added: Vec<u32>,
    /// Old and new ordinals of each group of tied candidates.
    pub groups: Vec<(Vec<u32>, Vec<u32>)>,
    pub rounds: u32,
    pub scores: u64,
    pub work_bound_reached: bool,
}

/// What a reference names, independent of where either build put it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Identity {
    /// A function of the same build, by ordinal.
    Function(u32),
    /// An import, by the hash of its name.
    Import(u64),
    /// A string, by the hash of its content.
    String(u64),
    /// A slot or data address that names nothing else.
    Other,
}

fn name_hash(text: &str) -> u64 {
    let mut hash = Hash::new(b'N');
    hash.bytes(text.as_bytes());
    hash.finish()
}

/// What the references of one build name.
pub(crate) struct Resolver<'a> {
    pub features: &'a Features,
    pub index: &'a FunctionIndex,
    /// Import names by slot address.
    pub imports_at: HashMap<u64, &'a str>,
}

impl<'a> Resolver<'a> {
    pub fn new(features: &'a Features, index: &'a FunctionIndex) -> Self {
        let mut imports_at = HashMap::new();
        for ordinal in 0..index.name_count() {
            let name = index.name(ordinal);
            if name.kind == NameKind::Import && !name.name.is_empty() {
                imports_at.entry(name.address).or_insert(name.name);
            }
        }
        Self {
            features,
            index,
            imports_at,
        }
    }

    /// The import an import thunk jumps through.
    pub fn thunk(&self, ordinal: usize) -> Option<&'a str> {
        let function = self.index.function(ordinal);
        self.index
            .function_name(&function)
            .filter(|name| name.kind == NameKind::ImportThunk)
            .map(|name| name.name)
    }

    /// The import, function, or string a reference names.
    pub fn target(&self, kind: RefKind, target: u64) -> Target<'a> {
        match kind {
            RefKind::SlotCall | RefKind::SlotJump => self
                .imports_at
                .get(&target)
                .map_or(Target::Other, |name| Target::Import(name)),
            RefKind::Call | RefKind::Jump => match self.index.at_entry(target) {
                Some(function) => match self.thunk(function.ordinal) {
                    Some(name) => Target::Import(name),
                    None => Target::Function(function.ordinal as u32),
                },
                None => Target::Other,
            },
            RefKind::Data => {
                if let Some(hash) = self.features.string_hash_at(target) {
                    Target::String(hash)
                } else if let Some(name) = self.imports_at.get(&target) {
                    Target::Import(name)
                } else if let Some(function) = self.index.at_entry(target) {
                    Target::Function(function.ordinal as u32)
                } else {
                    Target::Other
                }
            }
        }
    }

    pub fn identity(&self, kind: RefKind, target: u64) -> Identity {
        match self.target(kind, target) {
            Target::Function(ordinal) => Identity::Function(ordinal),
            Target::Import(name) => Identity::Import(name_hash(name)),
            Target::String(hash) => Identity::String(hash),
            Target::Other => Identity::Other,
        }
    }
}

/// A reference target with the import's name.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Target<'a> {
    Function(u32),
    Import(&'a str),
    String(u64),
    Other,
}

/// One build, prepared for matching.
pub(crate) struct Side<'a> {
    pub features: &'a Features,
    pub resolver: Resolver<'a>,
    /// Per function: the import name hash of an import thunk.
    thunk: Vec<Option<u64>>,
    /// Per function: an observed name, if the tables give one.
    observed: Vec<Option<&'a str>>,
    /// Per function: the identity of each reference, in reference order.
    identities: Vec<Vec<Identity>>,
    callees: Vec<Vec<u32>>,
    callers: Vec<Vec<u32>>,
    sorted_strict: Vec<Vec<u32>>,
    sorted_loose: Vec<Vec<u32>>,
    strings: Vec<Vec<u64>>,
    imports: Vec<Vec<u64>>,
    constants: Vec<Vec<u64>>,
    signatures: Vec<[u64; 5]>,
}

/// The name a function shows when it comes from a symbol or export table:
/// not inferred from bytes and not a kernelcache guess.
pub(crate) fn observed_name<'a>(index: &'a FunctionIndex, ordinal: usize) -> Option<&'a str> {
    let function = index.function(ordinal);
    let name = index.function_name(&function)?;
    (name.kind == NameKind::Function
        && name.inferred_from.is_none()
        && !function.has_evidence(evidence::HELPER_SIGNATURE)
        && !name.name.is_empty())
    .then_some(name.name)
}

impl<'a> Side<'a> {
    pub fn new(features: &'a Features, index: &'a FunctionIndex) -> Self {
        let count = features.functions.len();
        let resolver = Resolver::new(features, index);
        let mut thunk = vec![None; count];
        let mut observed = vec![None; count];
        for (ordinal, (thunk, observed)) in thunk.iter_mut().zip(&mut observed).enumerate() {
            *thunk = resolver.thunk(ordinal).map(name_hash);
            *observed = observed_name(index, ordinal);
        }
        let mut side = Self {
            features,
            resolver,
            thunk,
            observed,
            identities: Vec::with_capacity(count),
            callees: vec![Vec::new(); count],
            callers: vec![Vec::new(); count],
            sorted_strict: Vec::with_capacity(count),
            sorted_loose: Vec::with_capacity(count),
            strings: Vec::with_capacity(count),
            imports: Vec::with_capacity(count),
            constants: Vec::with_capacity(count),
            signatures: Vec::with_capacity(count),
        };
        for ordinal in 0..count {
            let function = &features.functions[ordinal];
            let mut identities = Vec::with_capacity(function.reference_count as usize);
            let (mut strings, mut imports) = (Vec::new(), Vec::new());
            for reference in features.references_of(function) {
                let identity = side.resolver.identity(reference.kind, reference.target);
                match identity {
                    Identity::Function(callee) if reference.kind.is_transfer() => {
                        side.callees[ordinal].push(callee);
                    }
                    Identity::Import(hash) => imports.push(hash),
                    Identity::String(hash) => strings.push(hash),
                    _ => {}
                }
                identities.push(identity);
            }
            side.callees[ordinal].sort_unstable();
            side.callees[ordinal].dedup();
            strings.sort_unstable();
            strings.dedup();
            imports.sort_unstable();
            imports.dedup();
            let mut strict = features.strict_of(function).to_vec();
            strict.sort_unstable();
            let mut loose = features.loose_of(function).to_vec();
            let loose_hash = sequence_hash(loose.iter().copied());
            loose.sort_unstable();
            let mut constants = features.constants_of(function).to_vec();
            constants.sort_unstable();
            let set_hash = |tag: u8, values: &[u64]| {
                if values.is_empty() {
                    return 0;
                }
                let mut hash = Hash::new(tag);
                for value in values {
                    hash.u64(*value);
                }
                hash.finish()
            };
            let mut shape = Hash::new(b'Z');
            shape.u64(function.shape_hash);
            shape.u32(function.token_count / 8);
            side.signatures.push([
                if function.token_count >= MIN_EXACT_TOKENS {
                    function.strict_hash
                } else {
                    0
                },
                if function.token_count >= MIN_EXACT_TOKENS {
                    loose_hash
                } else {
                    0
                },
                set_hash(b's', &strings),
                set_hash(b'i', &imports),
                if function.token_count >= MIN_EXACT_TOKENS {
                    shape.finish()
                } else {
                    0
                },
            ]);
            side.identities.push(identities);
            side.sorted_strict.push(strict);
            side.sorted_loose.push(loose);
            side.strings.push(strings);
            side.imports.push(imports);
            side.constants.push(constants);
        }
        for caller in 0..count {
            for at in 0..side.callees[caller].len() {
                let callee = side.callees[caller][at] as usize;
                side.callers[callee].push(caller as u32);
            }
        }
        side
    }

    pub fn len(&self) -> usize {
        self.features.functions.len()
    }

    pub fn identities(&self, ordinal: u32) -> &[Identity] {
        &self.identities[ordinal as usize]
    }

    fn usable(&self, ordinal: usize) -> bool {
        let function = &self.features.functions[ordinal];
        function.flags & (flag::UNREADABLE | flag::SKIPPED) == 0 && function.token_count != 0
    }
}

/// Shared items of two sorted lists, counted with multiplicity.
pub(crate) fn shared<T: Ord>(left: &[T], right: &[T]) -> usize {
    let (mut i, mut j, mut count) = (0, 0, 0);
    while i < left.len() && j < right.len() {
        match left[i].cmp(&right[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }
    count
}

/// 2 * shared / (left + right) in thousandths, or `None` when both are
/// empty.
pub(crate) fn dice<T: Ord>(left: &[T], right: &[T]) -> Option<u32> {
    let total = left.len() + right.len();
    (total != 0).then(|| (2000 * shared(left, right) / total) as u32)
}

struct Matching<'s, 'a> {
    old: &'s Side<'a>,
    new: &'s Side<'a>,
    old_pair: Vec<Option<u32>>,
    new_pair: Vec<Option<u32>>,
    pairs: Vec<Pair>,
    content: HashMap<(u32, u32), u32>,
    scores: u64,
    before: Vec<Option<u32>>,
    after: Vec<Option<u32>>,
}

impl Matching<'_, '_> {
    fn accept(&mut self, old: u32, new: u32, basis: u8, confidence: u16, sources: u8) {
        let at = self.pairs.len() as u32;
        self.old_pair[old as usize] = Some(at);
        self.new_pair[new as usize] = Some(at);
        self.pairs.push(Pair {
            old,
            new,
            basis,
            confidence,
            similarity: 0,
            identical: false,
            changes: 0,
            sources,
        });
    }

    fn content(&mut self, old: u32, new: u32) -> u32 {
        if let Some(score) = self.content.get(&(old, new)) {
            return *score;
        }
        let (o, n) = (old as usize, new as usize);
        let parts = [
            (
                3,
                dice(&self.old.sorted_strict[o], &self.new.sorted_strict[n]),
            ),
            (
                2,
                dice(&self.old.sorted_loose[o], &self.new.sorted_loose[n]),
            ),
            (1, dice(&self.old.strings[o], &self.new.strings[n])),
            (1, dice(&self.old.imports[o], &self.new.imports[n])),
            (1, dice(&self.old.constants[o], &self.new.constants[n])),
        ];
        let (mut sum, mut weight) = (0, 0);
        for (part_weight, part) in parts {
            if let Some(part) = part {
                sum += part_weight * part;
                weight += part_weight;
            }
        }
        let score = if weight == 0 { 0 } else { sum / weight };
        self.content.insert((old, new), score);
        score
    }

    /// Agreement of matched neighbours in the call graph, in thousandths.
    fn agreement(&self, old_list: &[u32], new_list: &[u32]) -> Option<u32> {
        let counterparts: Vec<u32> = {
            let mut counterparts: Vec<u32> = old_list
                .iter()
                .filter_map(|ordinal| self.old_pair[*ordinal as usize])
                .map(|pair| self.pairs[pair as usize].new)
                .collect();
            counterparts.sort_unstable();
            counterparts
        };
        let matched_new = new_list
            .iter()
            .filter(|ordinal| self.new_pair[**ordinal as usize].is_some())
            .count();
        let total = counterparts.len() + matched_new;
        if total == 0 {
            return None;
        }
        let agree = new_list
            .iter()
            .filter(|ordinal| counterparts.binary_search(ordinal).is_ok())
            .count();
        Some((2000 * agree / total).min(1000) as u32)
    }

    /// For every old ordinal, the new counterparts of the nearest matched
    /// functions before and after it.
    fn refresh_neighbours(&mut self) {
        let count = self.old.len();
        self.before = vec![None; count];
        self.after = vec![None; count];
        let mut last = None;
        for ordinal in 0..count {
            self.before[ordinal] = last;
            if let Some(pair) = self.old_pair[ordinal] {
                last = Some(self.pairs[pair as usize].new);
            }
        }
        last = None;
        for ordinal in (0..count).rev() {
            self.after[ordinal] = last;
            if let Some(pair) = self.old_pair[ordinal] {
                last = Some(self.pairs[pair as usize].new);
            }
        }
    }

    fn neighbours(&self, old: u32, new: u32) -> u32 {
        let before = self.before[old as usize].is_none_or(|counterpart| counterpart < new);
        let after = self.after[old as usize].is_none_or(|counterpart| counterpart > new);
        500 * u32::from(before) + 500 * u32::from(after)
    }

    fn score(&mut self, old: u32, new: u32, sources: u8) -> Option<u32> {
        self.scores += 1;
        let content = self.content(old, new);
        // Address order can reinforce a match with similar code, but occupying
        // the same gap in two builds cannot establish the identity of weakly
        // related functions.
        if sources == source::GAP && content < MIN_SCORE {
            return None;
        }
        let (o, n) = (old as usize, new as usize);
        let parts = [
            self.agreement(&self.old.callers[o], &self.new.callers[n]),
            self.agreement(&self.old.callees[o], &self.new.callees[n]),
            Some(self.neighbours(old, new)),
        ];
        let present: Vec<u32> = parts.into_iter().flatten().collect();
        let context = present.iter().sum::<u32>() / present.len() as u32;
        Some((600 * content + 400 * context) / 1000)
    }
}

fn stage_key(side: &Side<'_>, stage: u8, ordinal: usize) -> Option<u64> {
    match stage {
        basis::NAME => side.observed[ordinal].map(name_hash),
        _ => side.thunk[ordinal],
    }
}

fn add_products(
    candidates: &mut BTreeMap<(u32, u32), u8>,
    old: &[u32],
    new: &[u32],
    bits: u8,
    max: usize,
) {
    if old.is_empty() || new.is_empty() || old.len() > max || new.len() > max {
        return;
    }
    for o in old {
        for n in new {
            *candidates.entry((*o, *n)).or_insert(0) |= bits;
        }
    }
}

/// Match the functions of two builds.
pub(crate) fn run(old: &Side<'_>, new: &Side<'_>, use_names: bool) -> Outcome {
    let mut matching = Matching {
        old,
        new,
        old_pair: vec![None; old.len()],
        new_pair: vec![None; new.len()],
        pairs: Vec::new(),
        content: HashMap::new(),
        scores: 0,
        before: Vec::new(),
        after: Vec::new(),
    };
    // Stage 1: observed names and import thunks, unique on both sides.
    let unique = |side: &Side<'_>, key: &dyn Fn(usize) -> Option<u64>| {
        let mut map: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
        for ordinal in 0..side.len() {
            if let Some(key) = key(ordinal) {
                map.entry(key).or_default().push(ordinal as u32);
            }
        }
        map
    };
    let stages: [(u8, u16, bool); 2] = [
        (basis::NAME, 1000, use_names),
        (basis::IMPORT_THUNK, 1000, true),
    ];
    for (stage_basis, confidence, enabled) in stages {
        if !enabled {
            continue;
        }
        let old_keys = unique(old, &|ordinal| stage_key(old, stage_basis, ordinal));
        let new_keys = unique(new, &|ordinal| stage_key(new, stage_basis, ordinal));
        let mut found: Vec<(u32, u32)> = old_keys
            .iter()
            .filter_map(|(key, olds)| {
                let news = new_keys.get(key)?;
                (olds.len() == 1 && news.len() == 1).then(|| (olds[0], news[0]))
            })
            .collect();
        found.sort_unstable();
        for (o, n) in found {
            if matching.old_pair[o as usize].is_none() && matching.new_pair[n as usize].is_none() {
                matching.accept(o, n, stage_basis, confidence, 0);
            }
        }
    }
    // Stage 2: the same strict code, unique among the unmatched.
    {
        let key = |side: &Side<'_>, pairs: &[Option<u32>]| {
            let mut map: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
            for ordinal in 0..side.len() {
                let function = &side.features.functions[ordinal];
                if pairs[ordinal].is_none()
                    && side.usable(ordinal)
                    && function.token_count >= MIN_EXACT_TOKENS
                {
                    map.entry(function.strict_hash)
                        .or_default()
                        .push(ordinal as u32);
                }
            }
            map
        };
        let old_keys = key(old, &matching.old_pair);
        let new_keys = key(new, &matching.new_pair);
        let mut found: Vec<(u32, u32)> = old_keys
            .iter()
            .filter_map(|(key, olds)| {
                let news = new_keys.get(key)?;
                (olds.len() == 1 && news.len() == 1).then(|| (olds[0], news[0]))
            })
            .collect();
        found.sort_unstable();
        for (o, n) in found {
            matching.accept(o, n, basis::EXACT_CODE, 950, 0);
        }
    }
    // Stage 3: structure, to a fixed point.
    let mut candidates: BTreeMap<(u32, u32), u8> = BTreeMap::new();
    for slot in 0..5 {
        let bucket = |side: &Side<'_>, pairs: &[Option<u32>]| {
            let mut map: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
            for ordinal in 0..side.len() {
                let key = side.signatures[ordinal][slot];
                if key != 0 && pairs[ordinal].is_none() && side.usable(ordinal) {
                    map.entry(key).or_default().push(ordinal as u32);
                }
            }
            map
        };
        let old_buckets = bucket(old, &matching.old_pair);
        let new_buckets = bucket(new, &matching.new_pair);
        for (key, olds) in &old_buckets {
            if let Some(news) = new_buckets.get(key) {
                add_products(&mut candidates, olds, news, source::SIGNATURE, MAX_BUCKET);
            }
        }
    }
    let mut seeded = 0;
    let mut outcome = Outcome::default();
    'rounds: while outcome.rounds < MAX_ROUNDS {
        outcome.rounds += 1;
        // Neighbours of pairs matched since the last round.
        let unmatched_old = |list: &[u32], m: &Matching<'_, '_>| -> Vec<u32> {
            list.iter()
                .copied()
                .filter(|o| m.old_pair[*o as usize].is_none() && old.usable(*o as usize))
                .collect()
        };
        let unmatched_new = |list: &[u32], m: &Matching<'_, '_>| -> Vec<u32> {
            list.iter()
                .copied()
                .filter(|n| m.new_pair[*n as usize].is_none() && new.usable(*n as usize))
                .collect()
        };
        for at in seeded..matching.pairs.len() {
            let pair = matching.pairs[at];
            let (o, n) = (pair.old as usize, pair.new as usize);
            let olds = unmatched_old(&old.callees[o], &matching);
            let news = unmatched_new(&new.callees[n], &matching);
            add_products(
                &mut candidates,
                &olds,
                &news,
                source::CALLEE,
                MAX_NEIGHBOUR_LIST,
            );
            let olds = unmatched_old(&old.callers[o], &matching);
            let news = unmatched_new(&new.callers[n], &matching);
            add_products(
                &mut candidates,
                &olds,
                &news,
                source::CALLER,
                MAX_NEIGHBOUR_LIST,
            );
        }
        seeded = matching.pairs.len();
        // Address gaps between consecutive matches.
        {
            let mut previous: Option<(u32, u32)> = None;
            let mut anchors: Vec<(u32, u32)> = (0..old.len() as u32)
                .filter_map(|o| {
                    matching.old_pair[o as usize].map(|pair| (o, matching.pairs[pair as usize].new))
                })
                .collect();
            anchors.push((old.len() as u32, new.len() as u32));
            for (o, n) in anchors {
                let (start_old, start_new) = previous.map_or((0, 0), |(po, pn)| (po + 1, pn + 1));
                if o >= start_old && n >= start_new {
                    let olds: Vec<u32> = (start_old..o).collect();
                    let news: Vec<u32> = (start_new..n).collect();
                    let olds = unmatched_old(&olds, &matching);
                    let news = unmatched_new(&news, &matching);
                    if olds.len() <= MAX_NEIGHBOUR_LIST && news.len() <= MAX_NEIGHBOUR_LIST {
                        add_products(
                            &mut candidates,
                            &olds,
                            &news,
                            source::GAP,
                            MAX_NEIGHBOUR_LIST,
                        );
                    } else if olds.len() == news.len() {
                        // A long run of the same length on both sides, such
                        // as a table of stubs: the same position only.
                        for (o, n) in olds.iter().zip(&news) {
                            *candidates.entry((*o, *n)).or_insert(0) |= source::GAP;
                        }
                    } else if !olds.is_empty() && !news.is_empty() {
                        // Large unequal gap (e.g., C++ template/function insertions between
                        // anchors): peel exact strict-hash prefix & suffix, then sub-bucket the
                        // remaining middle by (strict_hash, token_count).
                        let same_code = |o_ord: u32, n_ord: u32| -> bool {
                            let ofn = &old.features.functions[o_ord as usize];
                            let nfn = &new.features.functions[n_ord as usize];
                            ofn.token_count >= MIN_EXACT_TOKENS
                                && ofn.token_count == nfn.token_count
                                && ofn.strict_hash == nfn.strict_hash
                        };
                        let min_len = olds.len().min(news.len());
                        let mut pref = 0;
                        while pref < min_len && same_code(olds[pref], news[pref]) {
                            *candidates.entry((olds[pref], news[pref])).or_insert(0) |= source::GAP;
                            pref += 1;
                        }
                        let rem_min = min_len - pref;
                        let mut suff = 0;
                        while suff < rem_min
                            && same_code(olds[olds.len() - 1 - suff], news[news.len() - 1 - suff])
                        {
                            let o_ord = olds[olds.len() - 1 - suff];
                            let n_ord = news[news.len() - 1 - suff];
                            *candidates.entry((o_ord, n_ord)).or_insert(0) |= source::GAP;
                            suff += 1;
                        }
                        let mid_old = &olds[pref..olds.len() - suff];
                        let mid_new = &news[pref..news.len() - suff];
                        if !mid_old.is_empty() && !mid_new.is_empty() {
                            let mut old_sub: BTreeMap<(u64, u32), Vec<u32>> = BTreeMap::new();
                            let mut new_sub: BTreeMap<(u64, u32), Vec<u32>> = BTreeMap::new();
                            for &o_ord in mid_old {
                                let f = &old.features.functions[o_ord as usize];
                                if f.token_count >= MIN_EXACT_TOKENS {
                                    old_sub.entry((f.strict_hash, f.token_count)).or_default().push(o_ord);
                                }
                            }
                            for &n_ord in mid_new {
                                let f = &new.features.functions[n_ord as usize];
                                if f.token_count >= MIN_EXACT_TOKENS {
                                    new_sub.entry((f.strict_hash, f.token_count)).or_default().push(n_ord);
                                }
                            }
                            for (key, bo) in &old_sub {
                                if let Some(bn) = new_sub.get(key) {
                                    add_products(&mut candidates, bo, bn, source::GAP, MAX_BUCKET);
                                }
                            }
                        }
                    }
                }
                if previous.is_none_or(|(_, pn)| n > pn) {
                    previous = Some((o, n));
                }
            }
        }
        candidates.retain(|(o, n), _| {
            matching.old_pair[*o as usize].is_none() && matching.new_pair[*n as usize].is_none()
        });
        if candidates.is_empty() {
            break;
        }
        // Best and runner-up of each side.
        matching.refresh_neighbours();
        let mut best_old: HashMap<u32, (u32, u32, u32)> = HashMap::new();
        let mut best_new: HashMap<u32, (u32, u32, u32)> = HashMap::new();
        let mut scored: Vec<(u32, u32, u32, u8)> = Vec::with_capacity(candidates.len());
        let keys: Vec<((u32, u32), u8)> = candidates.iter().map(|(k, v)| (*k, *v)).collect();
        for ((o, n), bits) in keys {
            if matching.scores >= MAX_SCORES {
                outcome.work_bound_reached = true;
                break 'rounds;
            }
            let Some(score) = matching.score(o, n, bits) else {
                continue;
            };
            scored.push((o, n, score, bits));
            for (map, key, other) in [(&mut best_old, o, n), (&mut best_new, n, o)] {
                let entry = map.entry(key).or_insert((0, u32::MAX, 0));
                if score > entry.0 || (score == entry.0 && entry.1 == u32::MAX) {
                    entry.2 = entry.0;
                    *entry = (score, other, entry.2);
                } else if score > entry.2 {
                    entry.2 = score;
                }
            }
        }
        let mut accepted = 0;
        for (o, n, score, bits) in scored {
            let (Some(left), Some(right)) = (best_old.get(&o), best_new.get(&n)) else {
                continue;
            };
            if score >= MIN_SCORE
                && left.0 == score
                && left.1 == n
                && right.0 == score
                && right.1 == o
                && left.2 + MARGIN <= score
                && right.2 + MARGIN <= score
                && matching.old_pair[o as usize].is_none()
                && matching.new_pair[n as usize].is_none()
            {
                matching.accept(o, n, basis::STRUCTURE, score.min(900) as u16, bits);
                accepted += 1;
            }
        }
        if accepted == 0 {
            break;
        }
    }
    // Leftovers: tied candidates form groups; the rest are added or removed.
    let mut ties: Vec<(u32, u32)> = Vec::new();
    if !outcome.work_bound_reached {
        matching.refresh_neighbours();
        let mut best_old: HashMap<u32, u32> = HashMap::new();
        let mut best_new: HashMap<u32, u32> = HashMap::new();
        let mut scored = Vec::new();
        let keys: Vec<((u32, u32), u8)> = candidates
            .iter()
            .map(|(k, v)| (*k, *v))
            .filter(|((o, n), _)| {
                matching.old_pair[*o as usize].is_none() && matching.new_pair[*n as usize].is_none()
            })
            .collect();
        for ((o, n), bits) in keys {
            if matching.scores >= MAX_SCORES {
                outcome.work_bound_reached = true;
                break;
            }
            if let Some(score) = matching.score(o, n, bits)
                && score >= MIN_SCORE
            {
                scored.push((o, n, score));
                let entry = best_old.entry(o).or_insert(0);
                *entry = (*entry).max(score);
                let entry = best_new.entry(n).or_insert(0);
                *entry = (*entry).max(score);
            }
        }
        for (o, n, score) in scored {
            if score + MARGIN > best_old[&o] && score + MARGIN > best_new[&n] {
                ties.push((o, n));
            }
        }
    }
    // Union-find over old ordinals and new ordinals offset by the old count.
    let offset = old.len() as u32;
    let mut parent: HashMap<u32, u32> = HashMap::new();
    fn find(parent: &mut HashMap<u32, u32>, node: u32) -> u32 {
        let mut root = node;
        while let Some(&up) = parent.get(&root) {
            if up == root {
                break;
            }
            root = up;
        }
        let mut node = node;
        while node != root {
            let up = parent[&node];
            parent.insert(node, root);
            node = up;
        }
        root
    }
    for (o, n) in &ties {
        parent.entry(*o).or_insert(*o);
        parent.entry(offset + n).or_insert(offset + n);
        let (a, b) = (find(&mut parent, *o), find(&mut parent, offset + n));
        if a != b {
            let (low, high) = (a.min(b), a.max(b));
            parent.insert(high, low);
        }
    }
    let mut components: BTreeMap<u32, (Vec<u32>, Vec<u32>)> = BTreeMap::new();
    let nodes: Vec<u32> = {
        let mut nodes: Vec<u32> = parent.keys().copied().collect();
        nodes.sort_unstable();
        nodes
    };
    for node in nodes {
        let root = find(&mut parent, node);
        let entry = components.entry(root).or_default();
        if node < offset {
            entry.0.push(node);
        } else {
            entry.1.push(node - offset);
        }
    }
    let mut in_group_old = vec![false; old.len()];
    let mut in_group_new = vec![false; new.len()];
    for (_, (olds, news)) in components {
        if olds.is_empty() || news.is_empty() {
            continue;
        }
        for o in &olds {
            in_group_old[*o as usize] = true;
        }
        for n in &news {
            in_group_new[*n as usize] = true;
        }
        outcome.groups.push((olds, news));
    }
    outcome.removed = (0..old.len() as u32)
        .filter(|o| matching.old_pair[*o as usize].is_none() && !in_group_old[*o as usize])
        .collect();
    outcome.added = (0..new.len() as u32)
        .filter(|n| matching.new_pair[*n as usize].is_none() && !in_group_new[*n as usize])
        .collect();
    outcome.scores = matching.scores;
    // Classification.
    let mut pairs = std::mem::take(&mut matching.pairs);
    for pair in &mut pairs {
        classify(old, new, &matching.old_pair, &matching.new_pair, pair);
    }
    pairs.sort_unstable_by_key(|pair| pair.old);
    outcome.pairs = pairs;
    outcome
}

/// The tokens of one function combined with what each instruction's
/// references name: a matched function by pair, an import by name, a
/// string by content.
pub(crate) fn combined_tokens(
    side: &Side<'_>,
    ordinal: u32,
    pair_of: &dyn Fn(u32) -> Option<u32>,
) -> Vec<u32> {
    let function = &side.features.functions[ordinal as usize];
    let strict = side.features.strict_of(function);
    let references = side.features.references_of(function);
    let identities = side.identities(ordinal);
    let mut tokens = Vec::with_capacity(strict.len());
    let mut at = 0;
    for (index, token) in strict.iter().enumerate() {
        let mut hash = Hash::new(b'C');
        hash.u32(*token);
        while at < references.len() && references[at].instruction as usize <= index {
            if references[at].instruction as usize == index {
                hash.byte(references[at].kind as u8);
                identity_into(&mut hash, identities[at], pair_of);
            }
            at += 1;
        }
        tokens.push(hash.finish32());
    }
    tokens
}

fn identity_into(hash: &mut Hash, identity: Identity, pair_of: &dyn Fn(u32) -> Option<u32>) {
    match identity {
        Identity::Function(ordinal) => match pair_of(ordinal) {
            Some(pair) => {
                hash.byte(1);
                hash.u32(pair);
            }
            None => hash.byte(2),
        },
        Identity::Import(name) => {
            hash.byte(3);
            hash.u64(name);
        }
        Identity::String(text) => {
            hash.byte(4);
            hash.u64(text);
        }
        Identity::Other => hash.byte(5),
    }
}

fn identity_key(identity: Identity, pair_of: &dyn Fn(u32) -> Option<u32>) -> (u8, u64) {
    match identity {
        Identity::Function(ordinal) => match pair_of(ordinal) {
            Some(pair) => (1, u64::from(pair)),
            None => (2, 0),
        },
        Identity::Import(name) => (3, name),
        Identity::String(text) => (4, text),
        Identity::Other => (5, 0),
    }
}

fn classify(
    old: &Side<'_>,
    new: &Side<'_>,
    old_pair: &[Option<u32>],
    new_pair: &[Option<u32>],
    pair: &mut Pair,
) {
    let old_of = |ordinal: u32| old_pair.get(ordinal as usize).copied().flatten();
    let new_of = |ordinal: u32| new_pair.get(ordinal as usize).copied().flatten();
    let left = combined_tokens(old, pair.old, &old_of);
    let right = combined_tokens(new, pair.new, &new_of);
    let (of, nf) = (
        &old.features.functions[pair.old as usize],
        &new.features.functions[pair.new as usize],
    );
    let mut changes = 0;
    if old.features.strict_of(of) != new.features.strict_of(nf) {
        changes |= change::INSTRUCTIONS;
    }
    let keys = |side: &Side<'_>, ordinal: u32, of: &dyn Fn(u32) -> Option<u32>, calls: bool| {
        let function = &side.features.functions[ordinal as usize];
        let mut keys: Vec<(u8, u64)> = side
            .features
            .references_of(function)
            .iter()
            .zip(side.identities(ordinal))
            .filter(|(reference, identity)| {
                if calls {
                    reference.kind.is_transfer()
                } else {
                    matches!(identity, Identity::String(_))
                }
            })
            .map(|(_, identity)| identity_key(*identity, of))
            .collect();
        keys.sort_unstable();
        keys
    };
    if keys(old, pair.old, &old_of, true) != keys(new, pair.new, &new_of, true) {
        changes |= change::CALL_TARGETS;
    }
    if keys(old, pair.old, &old_of, false) != keys(new, pair.new, &new_of, false) {
        changes |= change::STRINGS;
    }
    if old.constants[pair.old as usize] != new.constants[pair.new as usize] {
        changes |= change::CONSTANTS;
    }
    if of.token_count != nf.token_count || of.end - of.address != nf.end - nf.address {
        changes |= change::SIZE;
    }
    pair.identical = left == right && changes & !change::SIZE == 0;
    if pair.identical {
        // Equal tokens and references with another byte size: padding or
        // encoding length only.
        pair.similarity = 1000;
        pair.changes = changes;
    } else {
        let mut l = left;
        let mut r = right;
        l.sort_unstable();
        r.sort_unstable();
        pair.similarity = dice(&l, &r).unwrap_or(0).min(999) as u16;
        pair.changes = changes;
    }
}
