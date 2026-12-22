//! Uncapped batch and single-pair diff APIs for CLI batch export and zwordsql.

use std::{collections::BTreeSet, time::Instant};

use anyhow::Result;
use serde_json::{Value, json};

use crate::{
    function_index::FunctionIndex,
    image::Image,
    onecall::{self, Session, Subject, hex},
};

use super::{
    PreparedDiff, clip, detail, features, image_of,
    matcher::{self, basis, change, observed_name},
    prepare_diff, pseudocode_diff,
    result::Diff,
};

/// Options for [`batch_diff`].
#[derive(Debug, Clone)]
pub struct BatchOptions {
    pub use_names: bool,
    pub max_decomp: usize,
    pub decomp_addrs: Vec<u64>,
    pub max_decomp_bytes: usize,
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self {
            use_names: true,
            max_decomp: 32,
            decomp_addrs: Vec::new(),
            max_decomp_bytes: onecall::MAX_DECOMPILE_BYTES,
        }
    }
}

/// Flat row representing one matched, added, or removed function for SQL/batch consumers.
#[derive(Debug, Clone)]
pub struct DiffRowEntry {
    pub status: &'static str,
    pub old_addr: u64,
    pub new_addr: u64,
    pub old_name: String,
    pub new_name: String,
    pub old_size: u64,
    pub new_size: u64,
    pub confidence: u16,
    pub similarity: u16,
    pub basis: &'static str,
    pub changes: Vec<&'static str>,
    pub identical: bool,
}

/// Dual-side pseudocode diff result for a pair of addresses.
#[derive(Debug, Clone)]
pub struct PairDecompDiff {
    pub old_addr: u64,
    pub new_addr: u64,
    pub old_name: String,
    pub new_name: String,
    pub similarity: u16,
    pub old_c: String,
    pub new_c: String,
    pub unified_diff: String,
}

fn func_name_and_observed(index: &FunctionIndex, ordinal: u32) -> (String, bool) {
    let function = index.function(ordinal as usize);
    if let Some(name) = index.function_name(&function) {
        let obs = observed_name(index, ordinal as usize).is_some()
            || name.kind == crate::function_index::NameKind::ImportThunk;
        (clip(name.name), obs)
    } else {
        (format!("sub_{:x}", function.address), false)
    }
}

fn is_relink_only(
    diff: &Diff,
    old_features: &features::Features,
    new_features: &features::Features,
) -> bool {
    let counts = &diff.header.counts;
    if counts.changed != 0 || counts.added != 0 || counts.removed != 0 {
        return false;
    }
    diff.groups.iter().all(|(olds, news)| {
        if olds.len() != news.len() {
            return false;
        }
        let mut old_hashes: Vec<u64> = olds
            .iter()
            .map(|&o| old_features.functions[o as usize].strict_hash)
            .collect();
        let mut new_hashes: Vec<u64> = news
            .iter()
            .map(|&n| new_features.functions[n as usize].strict_hash)
            .collect();
        old_hashes.sort_unstable();
        new_hashes.sort_unstable();
        old_hashes == new_hashes
    })
}

fn extract_func_refs(
    features: &features::Features,
    index: &FunctionIndex,
    image: &Image,
    resolver: &matcher::Resolver<'_>,
    ordinal: u32,
) -> (Vec<String>, Vec<String>) {
    const MAX_REFS_LISTED: usize = 512;
    let func = &features.functions[ordinal as usize];
    let mut strings = Vec::new();
    let mut calls = Vec::new();
    let mut seen_strings = BTreeSet::new();
    let mut seen_calls = BTreeSet::new();
    for reference in features.references_of(func) {
        if reference.kind.is_transfer() {
            if calls.len() >= MAX_REFS_LISTED {
                continue;
            }
            let label = match resolver.target(reference.kind, reference.target) {
                matcher::Target::Function(ord) => func_name_and_observed(index, ord).0,
                matcher::Target::Import(name) => name.to_owned(),
                _ => hex(reference.target),
            };
            if seen_calls.insert(label.clone()) {
                calls.push(label);
            }
        } else if strings.len() < MAX_REFS_LISTED
            && features.string_hash_at(reference.target).is_some()
            && let Some(text) = features::string_at(image, reference.target)
            && seen_strings.insert(text.clone())
        {
            strings.push(text);
        }
    }
    (strings, calls)
}

/// Return every matched (changed + identical), added, and removed function row
/// without paging or row caps.
pub fn diff_all_rows(
    old: &Session<'_>,
    new: &Session<'_>,
    use_names: bool,
) -> Result<Vec<DiffRowEntry>> {
    let prepared = match prepare_diff(old, new, use_names)? {
        Ok(prepared) => prepared,
        Err(reply) => anyhow::bail!(
            "diff unavailable: {}",
            reply["message"]
                .as_str()
                .unwrap_or("unsupported or preparing")
        ),
    };
    let diff = &prepared.diff;
    let mut rows = Vec::with_capacity(
        diff.pairs.len() + diff.added.len() + diff.removed.len(),
    );
    // Emit changed first (least similar first), then added, removed, identical.
    for &pair_idx in &diff.changed {
        let pair = &diff.pairs[pair_idx as usize];
        let old_fn = prepared.old_index.function(pair.old as usize);
        let new_fn = prepared.new_index.function(pair.new as usize);
        let (old_name, _) = func_name_and_observed(&prepared.old_index, pair.old);
        let (new_name, _) = func_name_and_observed(&prepared.new_index, pair.new);
        rows.push(DiffRowEntry {
            status: "changed",
            old_addr: old_fn.address,
            new_addr: new_fn.address,
            old_name,
            new_name,
            old_size: old_fn.end.saturating_sub(old_fn.address),
            new_size: new_fn.end.saturating_sub(new_fn.address),
            confidence: pair.confidence,
            similarity: pair.similarity,
            basis: basis::name(pair.basis),
            changes: change::names(pair.changes),
            identical: false,
        });
    }
    for &ord in &diff.added {
        let new_fn = prepared.new_index.function(ord as usize);
        let (new_name, _) = func_name_and_observed(&prepared.new_index, ord);
        rows.push(DiffRowEntry {
            status: "added",
            old_addr: 0,
            new_addr: new_fn.address,
            old_name: String::new(),
            new_name,
            old_size: 0,
            new_size: new_fn.end.saturating_sub(new_fn.address),
            confidence: 0,
            similarity: 0,
            basis: "",
            changes: Vec::new(),
            identical: false,
        });
    }
    for &ord in &diff.removed {
        let old_fn = prepared.old_index.function(ord as usize);
        let (old_name, _) = func_name_and_observed(&prepared.old_index, ord);
        rows.push(DiffRowEntry {
            status: "removed",
            old_addr: old_fn.address,
            new_addr: 0,
            old_name,
            new_name: String::new(),
            old_size: old_fn.end.saturating_sub(old_fn.address),
            new_size: 0,
            confidence: 0,
            similarity: 0,
            basis: "",
            changes: Vec::new(),
            identical: false,
        });
    }
    for pair in &diff.pairs {
        if !pair.identical {
            continue;
        }
        let old_fn = prepared.old_index.function(pair.old as usize);
        let new_fn = prepared.new_index.function(pair.new as usize);
        let (old_name, _) = func_name_and_observed(&prepared.old_index, pair.old);
        let (new_name, _) = func_name_and_observed(&prepared.new_index, pair.new);
        rows.push(DiffRowEntry {
            status: "identical",
            old_addr: old_fn.address,
            new_addr: new_fn.address,
            old_name,
            new_name,
            old_size: old_fn.end.saturating_sub(old_fn.address),
            new_size: new_fn.end.saturating_sub(new_fn.address),
            confidence: pair.confidence,
            similarity: pair.similarity,
            basis: basis::name(pair.basis),
            changes: change::names(pair.changes),
            identical: true,
        });
    }
    Ok(rows)
}

/// Decompile one function and apply the read-time class presentation layer
/// (lazily warming `ClassModel` once per `Session` and falling back gracefully).
fn decompile_with_classes(
    session: &Session<'_>,
    addr: u64,
    options: onecall::DecompileOptions,
    classes_warmed: &mut bool,
) -> Result<Value> {
    let answer = onecall::decompile(session, &Subject::Address(addr), options)?;
    if !*classes_warmed {
        *classes_warmed = true;
        let _ = crate::classes::tools::prepared(session, false);
    }
    Ok(crate::classes::present::finish(
        session,
        onecall::Tool::Decompile,
        true,
        answer,
        |v| v,
    ))
}

/// Decompile `(old_addr, new_addr)` and produce normalised unified C diff.
pub fn diff_pair_c(
    old: &Session<'_>,
    new: &Session<'_>,
    old_addr: u64,
    new_addr: u64,
) -> Result<Option<PairDecompDiff>> {
    if old_addr == 0 && new_addr == 0 {
        return Ok(None);
    }
    let prepared = match prepare_diff(old, new, true)? {
        Ok(prepared) => prepared,
        Err(reply) => anyhow::bail!(
            "diff unavailable: {}",
            reply["message"]
                .as_str()
                .unwrap_or("unsupported or preparing")
        ),
    };
    let options = onecall::DecompileOptions {
        max_bytes: onecall::MAX_DECOMPILE_BYTES,
        ..onecall::DecompileOptions::default()
    };
    let mut old_warmed = false;
    let mut new_warmed = false;
    let matched_pair = prepared.diff.pairs.iter().find(|pair| {
        let oa = prepared.old_index.function(pair.old as usize).address;
        let na = prepared.new_index.function(pair.new as usize).address;
        (old_addr != 0 && oa == old_addr && (new_addr == 0 || na == new_addr))
            || (new_addr != 0 && na == new_addr && old_addr == 0)
    });
    if let Some(pair) = matched_pair {
        let oa = prepared.old_index.function(pair.old as usize).address;
        let na = prepared.new_index.function(pair.new as usize).address;
        let (old_name, _) = func_name_and_observed(&prepared.old_index, pair.old);
        let (new_name, _) = func_name_and_observed(&prepared.new_index, pair.new);
        let old_text = decompile_with_classes(old, oa, options, &mut old_warmed)?;
        let new_text = decompile_with_classes(new, na, options, &mut new_warmed)?;
        let old_c = old_text["pseudocode"].as_str().unwrap_or("").to_owned();
        let new_c = new_text["pseudocode"].as_str().unwrap_or("").to_owned();
        let pairs_map = detail::PairMap::new(&prepared.diff);
        let (Ok(old_image), Ok(new_image)) = (image_of(old)?, image_of(new)?) else {
            return Ok(None);
        };
        let old_side = detail::PairSide {
            index: &prepared.old_index,
            features: &prepared.old_features,
            image: &old_image,
            ordinal: pair.old,
        };
        let new_side = detail::PairSide {
            index: &prepared.new_index,
            features: &prepared.new_features,
            image: &new_image,
            ordinal: pair.new,
        };
        let unified_diff = pseudocode_diff::unified_pseudocode_diff(
            &prepared.diff,
            &pairs_map,
            &old_side,
            &new_side,
            &old_name,
            &new_name,
            &old_c,
            &new_c,
        );
        return Ok(Some(PairDecompDiff {
            old_addr: oa,
            new_addr: na,
            old_name,
            new_name,
            similarity: pair.similarity,
            old_c,
            new_c,
            unified_diff,
        }));
    }
    // Unpaired or explicit arbitrary addresses: decompile whichever sides are non-zero.
    let old_c = if old_addr != 0 {
        decompile_with_classes(old, old_addr, options, &mut old_warmed)?["pseudocode"]
            .as_str()
            .unwrap_or("")
            .to_owned()
    } else {
        String::new()
    };
    let new_c = if new_addr != 0 {
        decompile_with_classes(new, new_addr, options, &mut new_warmed)?["pseudocode"]
            .as_str()
            .unwrap_or("")
            .to_owned()
    } else {
        String::new()
    };
    let old_name = if old_addr != 0 {
        prepared
            .old_index
            .at_entry(old_addr)
            .map_or_else(
                || format!("sub_{old_addr:x}"),
                |f| func_name_and_observed(&prepared.old_index, f.ordinal as u32).0,
            )
    } else {
        String::new()
    };
    let new_name = if new_addr != 0 {
        prepared
            .new_index
            .at_entry(new_addr)
            .map_or_else(
                || format!("sub_{new_addr:x}"),
                |f| func_name_and_observed(&prepared.new_index, f.ordinal as u32).0,
            )
    } else {
        String::new()
    };
    let unified_diff = pseudocode_diff::unified_text_diff_raw(
        if old_name.is_empty() {
            "none"
        } else {
            &old_name
        },
        if new_name.is_empty() {
            "none"
        } else {
            &new_name
        },
        &old_c,
        &new_c,
    );
    Ok(Some(PairDecompDiff {
        old_addr,
        new_addr,
        old_name,
        new_name,
        similarity: 0,
        old_c,
        new_c,
        unified_diff,
    }))
}

/// Single-invocation batch diff export: opens both binaries once, runs `bindiff`
/// without paging or row caps, and optionally decompiles requested / top-ranked
/// pairs in-process with unified C diffs.
pub fn batch_diff(
    old: &Session<'_>,
    new: &Session<'_>,
    old_path: Option<&str>,
    new_path: Option<&str>,
    options: &BatchOptions,
) -> Result<Value> {
    let started = Instant::now();
    let prepared = match prepare_diff(old, new, options.use_names)? {
        Ok(prepared) => prepared,
        Err(reply) => return Ok(reply),
    };
    let PreparedDiff {
        diff,
        old_index,
        new_index,
        old_features,
        new_features,
        isa: _,
    } = prepared;

    let relink_only = is_relink_only(&diff, &old_features, &new_features);
    let need_images = !diff.changed.is_empty()
        || !diff.added.is_empty()
        || !diff.removed.is_empty()
        || !options.decomp_addrs.is_empty();
    let (old_image_opt, new_image_opt) = if need_images {
        let oi = match image_of(old)? {
            Ok(img) => Some(img),
            Err(reply) => return Ok(reply),
        };
        let ni = match image_of(new)? {
            Ok(img) => Some(img),
            Err(reply) => return Ok(reply),
        };
        (oi, ni)
    } else {
        (None, None)
    };

    let old_resolver = matcher::Resolver::new(&old_features, &old_index);
    let new_resolver = matcher::Resolver::new(&new_features, &new_index);
    let pairs_map = detail::PairMap::new(&diff);
    let requested: BTreeSet<u64> = options.decomp_addrs.iter().copied().collect();

    // Select changed pair indexes to decompile: requested addresses first, plus
    // up to `max_decomp` top-ranked changed pairs (least similar first).
    let mut decompile_changed_pairs: BTreeSet<u32> = BTreeSet::new();
    for &pair_idx in &diff.changed {
        let pair = &diff.pairs[pair_idx as usize];
        let old_addr = old_index.function(pair.old as usize).address;
        let new_addr = new_index.function(pair.new as usize).address;
        if requested.contains(&old_addr) || requested.contains(&new_addr) {
            decompile_changed_pairs.insert(pair_idx);
        }
    }
    if options.max_decomp > 0 {
        let mut auto_selected = 0_usize;
        for &pair_idx in &diff.changed {
            if auto_selected >= options.max_decomp {
                break;
            }
            if !decompile_changed_pairs.contains(&pair_idx) {
                decompile_changed_pairs.insert(pair_idx);
                auto_selected += 1;
            }
        }
    }

    let decomp_opts = onecall::DecompileOptions {
        max_bytes: options.max_decomp_bytes.clamp(1, onecall::MAX_DECOMPILE_BYTES),
        ..onecall::DecompileOptions::default()
    };
    let mut old_warmed = false;
    let mut new_warmed = false;

    let mut changed_rows = Vec::with_capacity(diff.changed.len());
    if let (Some(old_image), Some(new_image)) = (old_image_opt.as_ref(), new_image_opt.as_ref()) {
        for &pair_idx in &diff.changed {
            let pair = &diff.pairs[pair_idx as usize];
            let old_fn = old_index.function(pair.old as usize);
            let new_fn = new_index.function(pair.new as usize);
            let (old_name, old_obs) = func_name_and_observed(&old_index, pair.old);
            let (new_name, new_obs) = func_name_and_observed(&new_index, pair.new);
            let (old_strings, old_calls) =
                extract_func_refs(&old_features, &old_index, old_image, &old_resolver, pair.old);
            let (new_strings, new_calls) =
                extract_func_refs(&new_features, &new_index, new_image, &new_resolver, pair.new);

            let (old_c, new_c, unified_diff) = if decompile_changed_pairs.contains(&pair_idx) {
                let old_reply =
                    decompile_with_classes(old, old_fn.address, decomp_opts, &mut old_warmed).ok();
                let new_reply =
                    decompile_with_classes(new, new_fn.address, decomp_opts, &mut new_warmed).ok();
                let oc = old_reply
                    .as_ref()
                    .and_then(|v| v["pseudocode"].as_str())
                    .map(str::to_owned);
                let nc = new_reply
                    .as_ref()
                    .and_then(|v| v["pseudocode"].as_str())
                    .map(str::to_owned);
                let udiff = match (&oc, &nc) {
                    (Some(left), Some(right)) => {
                        let old_side = detail::PairSide {
                            index: &old_index,
                            features: &old_features,
                            image: old_image,
                            ordinal: pair.old,
                        };
                        let new_side = detail::PairSide {
                            index: &new_index,
                            features: &new_features,
                            image: new_image,
                            ordinal: pair.new,
                        };
                        Some(pseudocode_diff::unified_pseudocode_diff(
                            &diff,
                            &pairs_map,
                            &old_side,
                            &new_side,
                            &old_name,
                            &new_name,
                            left,
                            right,
                        ))
                    }
                    _ => None,
                };
                (oc, nc, udiff)
            } else {
                (None, None, None)
            };

            changed_rows.push(json!({
                "old_addr": hex(old_fn.address),
                "new_addr": hex(new_fn.address),
                "old_name": old_name,
                "new_name": new_name,
                "old_name_observed": old_obs,
                "new_name_observed": new_obs,
                "old_size": old_fn.end.saturating_sub(old_fn.address),
                "new_size": new_fn.end.saturating_sub(new_fn.address),
                "basis": basis::name(pair.basis),
                "confidence": pair.confidence,
                "similarity": pair.similarity,
                "changes": change::names(pair.changes),
                "old_strings": old_strings,
                "new_strings": new_strings,
                "old_calls": old_calls,
                "new_calls": new_calls,
                "old_c": old_c,
                "new_c": new_c,
                "unified_diff": unified_diff,
            }));
        }
    }

    let mut added_rows = Vec::with_capacity(diff.added.len());
    if let Some(new_image) = new_image_opt.as_ref() {
        for &ord in &diff.added {
            let new_fn = new_index.function(ord as usize);
            let (new_name, new_obs) = func_name_and_observed(&new_index, ord);
            let (new_strings, new_calls) =
                extract_func_refs(&new_features, &new_index, new_image, &new_resolver, ord);
            let new_c = if requested.contains(&new_fn.address) {
                decompile_with_classes(new, new_fn.address, decomp_opts, &mut new_warmed)
                    .ok()
                    .and_then(|v| v["pseudocode"].as_str().map(str::to_owned))
            } else {
                None
            };
            added_rows.push(json!({
                "new_addr": hex(new_fn.address),
                "new_name": new_name,
                "new_name_observed": new_obs,
                "new_size": new_fn.end.saturating_sub(new_fn.address),
                "new_strings": new_strings,
                "new_calls": new_calls,
                "new_c": new_c,
            }));
        }
    }

    let mut removed_rows = Vec::with_capacity(diff.removed.len());
    if let Some(old_image) = old_image_opt.as_ref() {
        for &ord in &diff.removed {
            let old_fn = old_index.function(ord as usize);
            let (old_name, old_obs) = func_name_and_observed(&old_index, ord);
            let (old_strings, old_calls) =
                extract_func_refs(&old_features, &old_index, old_image, &old_resolver, ord);
            removed_rows.push(json!({
                "old_addr": hex(old_fn.address),
                "old_name": old_name,
                "old_name_observed": old_obs,
                "old_size": old_fn.end.saturating_sub(old_fn.address),
                "old_strings": old_strings,
                "old_calls": old_calls,
            }));
        }
    }

    let elapsed_ms = started.elapsed().as_millis() as u64;
    let counts = &diff.header.counts;
    let status = if diff.header.causes.is_empty() {
        "complete"
    } else {
        "partial"
    };
    let mut reply = json!({
        "schema_version": 1,
        "status": status,
        "old_path": old_path,
        "new_path": new_path,
        "old_binary_id": old.binary_id,
        "new_binary_id": new.binary_id,
        "format": diff.header.old.format,
        "architecture": diff.header.old.architecture,
        "relink_only": relink_only,
        "summary": {
            "old_func_count": diff.header.old.functions,
            "new_func_count": diff.header.new.functions,
            "matched_count": counts.matched,
            "identical_count": counts.identical,
            "changed_count": counts.changed,
            "added_count": counts.added,
            "removed_count": counts.removed,
            "ambiguous_count": counts.ambiguous_groups,
            "elapsed_ms": elapsed_ms,
            "match_ms": diff.header.match_ms,
            "by_basis": counts.by_basis,
        },
        "changed": changed_rows,
        "added": added_rows,
        "removed": removed_rows,
    });
    if !diff.header.causes.is_empty() {
        reply["partial"] = json!(diff.header.causes);
    }
    Ok(reply)
}
