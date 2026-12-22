//! What differs structurally inside one matched pair: basic blocks, calls,
//! strings, and constants from a fresh decode of both bodies.
//! Pseudocode normalisation and line diffing live in [`super::pseudocode_diff`]
//! and [`super::line_diff`].

use std::collections::{BTreeMap, HashMap};

use serde_json::{Value, json};

use crate::{function_index::FunctionIndex, image::Image, onecall::hex};

use super::{
    features::{Decoded, Features, FunctionDecoder, Hash, Isa, string_at},
    matcher::{Resolver, Target, dice, observed_name},
    result::Diff,
};

/// Rows of each block and reference list in a reply.
const MAX_LISTED: usize = 64;
/// Block pairs scored after equal blocks are paired.
const MAX_BLOCK_SCORES: usize = 250_000;
const MIN_BLOCK_SCORE: u32 = 500;

/// One build of the pair.
pub(crate) struct PairSide<'a> {
    pub index: &'a FunctionIndex,
    pub features: &'a Features,
    pub image: &'a Image,
    pub ordinal: u32,
}

/// Map ordinals of either build to pair indexes.
pub(crate) struct PairMap {
    old: HashMap<u32, u32>,
    new: HashMap<u32, u32>,
}

impl PairMap {
    pub fn new(diff: &Diff) -> Self {
        let mut map = Self {
            old: HashMap::with_capacity(diff.pairs.len()),
            new: HashMap::with_capacity(diff.pairs.len()),
        };
        for (at, pair) in diff.pairs.iter().enumerate() {
            map.old.insert(pair.old, at as u32);
            map.new.insert(pair.new, at as u32);
        }
        map
    }

    pub(crate) fn of(&self, is_new: bool, ordinal: u32) -> Option<u32> {
        if is_new {
            self.new.get(&ordinal).copied()
        } else {
            self.old.get(&ordinal).copied()
        }
    }
}

/// The name a matched pair shows in normalised text: the old build's
/// observed name, else the new build's, else `fn_<pair>`.
pub(crate) fn pair_label(
    diff: &Diff,
    old: &FunctionIndex,
    new: &FunctionIndex,
    pair: u32,
) -> String {
    let row = &diff.pairs[pair as usize];
    observed_name(old, row.old as usize)
        .or_else(|| observed_name(new, row.new as usize))
        .map_or_else(|| format!("fn_{pair}"), str::to_owned)
}

pub(crate) struct Labeller<'a> {
    pub(crate) diff: &'a Diff,
    pub(crate) pairs: &'a PairMap,
    pub(crate) old_index: &'a FunctionIndex,
    pub(crate) new_index: &'a FunctionIndex,
}

impl Labeller<'_> {
    fn function(&self, is_new: bool, ordinal: u32, index: &FunctionIndex) -> String {
        match self.pairs.of(is_new, ordinal) {
            Some(pair) => pair_label(self.diff, self.old_index, self.new_index, pair),
            None => {
                let address = index.function(ordinal as usize).address;
                format!(
                    "{} function {} (unmatched)",
                    if is_new { "new" } else { "old" },
                    hex(address)
                )
            }
        }
    }
}

fn decode(side: &PairSide<'_>, isa: Isa) -> Decoded {
    let function = &side.features.functions[side.ordinal as usize];
    let index_fn = side.index.function(side.ordinal as usize);
    FunctionDecoder::new(side.image, isa).decode_with_mode(
        function.address,
        function.end,
        index_fn.arm_mode(),
    )
}

/// Per instruction: the strict token combined with what its references
/// name, as [`super::matcher::combined_tokens`] does from stored features.
fn tokens(decoded: &Decoded, resolver: &Resolver<'_>, pairs: &PairMap, is_new: bool) -> Vec<u32> {
    let mut at = 0;
    let references = &decoded.references;
    decoded
        .instructions
        .iter()
        .enumerate()
        .map(|(ordinal, instruction)| {
            let mut hash = Hash::new(b'C');
            hash.u32(instruction.strict);
            while at < references.len() && references[at].instruction as usize <= ordinal {
                let reference = references[at];
                if reference.instruction as usize == ordinal {
                    hash.byte(reference.kind as u8);
                    match resolver.target(reference.kind, reference.target) {
                        Target::Function(function) => match pairs.of(is_new, function) {
                            Some(pair) => {
                                hash.byte(1);
                                hash.u32(pair);
                            }
                            None => hash.byte(2),
                        },
                        Target::Import(name) => {
                            hash.byte(3);
                            hash.bytes(name.as_bytes());
                        }
                        Target::String(text) => {
                            hash.byte(4);
                            hash.u64(text);
                        }
                        Target::Other => hash.byte(5),
                    }
                }
                at += 1;
            }
            hash.finish32()
        })
        .collect()
}

fn block_json(decoded: &Decoded, first: u32, end: u32) -> Value {
    let start = decoded.instructions[first as usize].address;
    let last = decoded.instructions[end as usize - 1].address;
    json!({
        "address": hex(start),
        "last_instruction": hex(last),
        "instructions": end - first,
    })
}

fn sequence(tokens: &[u32], first: u32, end: u32) -> &[u32] {
    &tokens[first as usize..end as usize]
}

/// Pair the basic blocks of two bodies and list what changed.
fn blocks(old: &Decoded, old_tokens: &[u32], new: &Decoded, new_tokens: &[u32]) -> Value {
    let old_blocks = old.blocks();
    let new_blocks = new.blocks();
    let hash_of = |tokens: &[u32]| {
        let mut hash = Hash::new(b'B');
        for token in tokens {
            hash.u32(*token);
        }
        hash.finish()
    };
    let mut by_hash: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (at, block) in old_blocks.iter().enumerate() {
        by_hash
            .entry(hash_of(sequence(old_tokens, block.first, block.end)))
            .or_default()
            .push(at);
    }
    for list in by_hash.values_mut() {
        list.reverse();
    }
    let mut old_used = vec![false; old_blocks.len()];
    let mut new_used = vec![false; new_blocks.len()];
    let mut unchanged = 0;
    for (at, block) in new_blocks.iter().enumerate() {
        if let Some(list) = by_hash.get_mut(&hash_of(sequence(new_tokens, block.first, block.end)))
            && let Some(old_at) = list.pop()
        {
            old_used[old_at] = true;
            new_used[at] = true;
            unchanged += 1;
        }
    }
    let rest_old: Vec<usize> = (0..old_blocks.len()).filter(|at| !old_used[*at]).collect();
    let rest_new: Vec<usize> = (0..new_blocks.len()).filter(|at| !new_used[*at]).collect();
    let mut changed = Vec::new();
    let bounded = rest_old.len().saturating_mul(rest_new.len()) > MAX_BLOCK_SCORES;
    if !bounded {
        let sorted = |tokens: &[u32]| {
            let mut tokens = tokens.to_vec();
            tokens.sort_unstable();
            tokens
        };
        let old_sorted: Vec<Vec<u32>> = rest_old
            .iter()
            .map(|at| {
                let block = &old_blocks[*at];
                sorted(sequence(old_tokens, block.first, block.end))
            })
            .collect();
        let new_sorted: Vec<Vec<u32>> = rest_new
            .iter()
            .map(|at| {
                let block = &new_blocks[*at];
                sorted(sequence(new_tokens, block.first, block.end))
            })
            .collect();
        let mut scored = Vec::new();
        for (i, left) in old_sorted.iter().enumerate() {
            for (j, right) in new_sorted.iter().enumerate() {
                let score = dice(left, right).unwrap_or(0);
                if score >= MIN_BLOCK_SCORE {
                    scored.push((std::cmp::Reverse(score), rest_old[i], rest_new[j]));
                }
            }
        }
        scored.sort_unstable();
        for (std::cmp::Reverse(score), o, n) in scored {
            if !old_used[o] && !new_used[n] {
                old_used[o] = true;
                new_used[n] = true;
                changed.push((o, n, score));
            }
        }
        changed.sort_unstable_by_key(|(o, _, _)| *o);
    }
    let removed: Vec<usize> = (0..old_blocks.len()).filter(|at| !old_used[*at]).collect();
    let added: Vec<usize> = (0..new_blocks.len()).filter(|at| !new_used[*at]).collect();
    json!({
        "old_blocks": old_blocks.len(),
        "new_blocks": new_blocks.len(),
        "unchanged": unchanged,
        "changed_total": changed.len(),
        "changed": changed.iter().take(MAX_LISTED).map(|(o, n, score)| json!({
            "old": block_json(old, old_blocks[*o].first, old_blocks[*o].end),
            "new": block_json(new, new_blocks[*n].first, new_blocks[*n].end),
            "similarity": score,
        })).collect::<Vec<_>>(),
        "removed_total": removed.len(),
        "removed": removed.iter().take(MAX_LISTED).map(|at| block_json(old, old_blocks[*at].first, old_blocks[*at].end)).collect::<Vec<_>>(),
        "added_total": added.len(),
        "added": added.iter().take(MAX_LISTED).map(|at| block_json(new, new_blocks[*at].first, new_blocks[*at].end)).collect::<Vec<_>>(),
        "pairing": if bounded { "equal_blocks_only" } else { "equal_then_similar" },
    })
}

/// Calls, strings and constants of one body, as display labels.
fn references(
    decoded: &Decoded,
    side: &PairSide<'_>,
    resolver: &Resolver<'_>,
    labeller: &Labeller<'_>,
    is_new: bool,
) -> [Vec<String>; 3] {
    let (mut calls, mut strings) = (Vec::new(), Vec::new());
    for reference in &decoded.references {
        let target = resolver.target(reference.kind, reference.target);
        if reference.kind.is_transfer() {
            calls.push(match target {
                Target::Function(ordinal) => labeller.function(is_new, ordinal, side.index),
                Target::Import(name) => name.to_owned(),
                _ => format!("{} (no function or import)", hex(reference.target)),
            });
        } else if let Target::String(_) = target
            && let Some(text) = string_at(side.image, reference.target)
        {
            strings.push(text);
        }
    }
    let constants = decoded.constants.iter().map(|value| hex(*value)).collect();
    [calls, strings, constants]
}

/// Items of `left` missing from `right`, with multiplicity.
fn minus(left: &[String], right: &[String]) -> Vec<String> {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for item in right {
        *counts.entry(item).or_default() += 1;
    }
    let mut out = Vec::new();
    for item in left {
        match counts.get_mut(item.as_str()) {
            Some(count) if *count > 0 => *count -= 1,
            _ => out.push(item.clone()),
        }
    }
    out.sort();
    out
}

fn listed(items: Vec<String>) -> Value {
    json!({
        "total": items.len(),
        "items": items.into_iter().take(MAX_LISTED).collect::<Vec<_>>(),
    })
}

/// Blocks and references of a pair.
pub(crate) fn code(
    diff: &Diff,
    pairs: &PairMap,
    old: &PairSide<'_>,
    new: &PairSide<'_>,
    isa: Isa,
) -> Value {
    let old_resolver = Resolver::new(old.features, old.index);
    let new_resolver = Resolver::new(new.features, new.index);
    let old_decoded = decode(old, isa);
    let new_decoded = decode(new, isa);
    let old_tokens = tokens(&old_decoded, &old_resolver, pairs, false);
    let new_tokens = tokens(&new_decoded, &new_resolver, pairs, true);
    let labeller = Labeller {
        diff,
        pairs,
        old_index: old.index,
        new_index: new.index,
    };
    let [old_calls, old_strings, old_constants] =
        references(&old_decoded, old, &old_resolver, &labeller, false);
    let [new_calls, new_strings, new_constants] =
        references(&new_decoded, new, &new_resolver, &labeller, true);
    json!({
        "blocks": blocks(&old_decoded, &old_tokens, &new_decoded, &new_tokens),
        "calls": {
            "added": listed(minus(&new_calls, &old_calls)),
            "removed": listed(minus(&old_calls, &new_calls)),
        },
        "strings": {
            "added": listed(minus(&new_strings, &old_strings)),
            "removed": listed(minus(&old_strings, &new_strings)),
        },
        "constants": {
            "added": listed(minus(&new_constants, &old_constants)),
            "removed": listed(minus(&old_constants, &new_constants)),
        },
        "instructions": {"old": old_decoded.instructions.len(), "new": new_decoded.instructions.len()},
    })
}
