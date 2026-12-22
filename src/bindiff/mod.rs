//! Comparing two builds of one binary (patch diffing).
//!
//! One call names two binaries, old and new, of one format and
//! architecture. The call prepares what is missing within its budget: the
//! two function indexes, the position-independent features of every
//! function ([`features`]), and the match ([`matcher`]), which is saved as
//! one durable result ([`result`]). Later calls and other clients only read
//! that result, page through it, and ask for the detail of one pair
//! ([`detail`]).
//!
//! Observed: the bytes of both bodies, names from symbol, export and import
//! tables, string bytes. Inferred: function starts and extents, every
//! match, similarity and classification, and the pseudocode.

mod batch;
pub(crate) mod detail;
mod features;
pub(crate) mod line_diff;
mod matcher;
pub(crate) mod pseudocode_diff;
mod result;

pub use batch::{
    BatchOptions, DiffRowEntry, PairDecompDiff, batch_diff, diff_all_rows, diff_pair_c,
};

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(super) use crate::{
    function_index::{FunctionIndex, IndexStatus, NameQuery},
    image::Image,
    onecall::{self, Session, Subject, hex},
};

use features::{BuildOutcome, Features, Isa, Stored};
pub(super) use matcher::observed_name;
use matcher::{Pair, basis, change, source};
use result::{Diff, SideHeader};

pub const DEFAULT_LIMIT: usize = 32;
pub const MAX_LIMIT: usize = 256;
pub const DEFAULT_LINE_LIMIT: usize = 64;
const SUMMARY_ROWS: usize = 10;
const MAX_NAME_BYTES: usize = 256;
const MAX_FILTER_BYTES: usize = 512;

/// What a diff call answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum View {
    #[default]
    Summary,
    Changed,
    Identical,
    Added,
    Removed,
    Unmatched,
    Pair,
}

impl std::str::FromStr for View {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        Ok(match text {
            "summary" => Self::Summary,
            "changed" => Self::Changed,
            "identical" => Self::Identical,
            "added" => Self::Added,
            "removed" => Self::Removed,
            "unmatched" => Self::Unmatched,
            "pair" => Self::Pair,
            _ => anyhow::bail!(
                "view must be summary, changed, identical, added, removed, unmatched or pair"
            ),
        })
    }
}

impl View {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Summary => "summary",
            Self::Changed => "changed",
            Self::Identical => "identical",
            Self::Added => "added",
            Self::Removed => "removed",
            Self::Unmatched => "unmatched",
            Self::Pair => "pair",
        }
    }
}

/// Which build an address or a function name refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Which {
    #[default]
    Old,
    New,
}

impl std::str::FromStr for Which {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        match text {
            "old" => Ok(Self::Old),
            "new" => Ok(Self::New),
            _ => anyhow::bail!("side must be old or new"),
        }
    }
}

/// One diff call.
#[derive(Debug, Clone)]
pub struct Request {
    pub view: View,
    /// For `pair`: a function of the build `side` names.
    pub function: Option<Subject>,
    /// The build `function`, `from` and `to` refer to. Defaults to old,
    /// and to new for the `added` view.
    pub side: Option<Which>,
    /// Keep rows whose name on either side contains this text, ignoring
    /// case.
    pub name_contains: Option<String>,
    /// Keep rows whose address on `side` is at or above this.
    pub from: Option<u64>,
    /// Keep rows whose address on `side` is below this.
    pub to: Option<u64>,
    pub offset: usize,
    pub limit: Option<usize>,
    /// False to match without names, as for stripped builds.
    pub use_names: bool,
    pub detail: onecall::Detail,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            view: View::Summary,
            function: None,
            side: None,
            name_contains: None,
            from: None,
            to: None,
            offset: 0,
            limit: None,
            use_names: true,
            detail: onecall::Detail::Brief,
        }
    }
}

const INFERRED: [&str; 4] = [
    "function starts and extents (from each build's function index)",
    "every match, its basis, confidence and similarity",
    "the identical, changed, added, removed and ambiguous classification",
    "pseudocode",
];

const OBSERVED: &str = "The code bytes of both builds, names from their symbol, export and \
                        import tables, and string bytes. Everything else is inferred.";

fn preparing(session: &Session<'_>, stage: &str, which: Which, fraction: f64, ms: u64) -> Value {
    json!({
        "status": "preparing",
        "retryable": true,
        "preparing": {
            "stage": stage,
            "side": match which { Which::Old => "old", Which::New => "new" },
            "stage_progress": (fraction * 1000.0).round() / 1000.0,
            "budget_ms": ms,
        },
        "retry": session.retry,
        "message": "The diff is not ready within this call's budget. What was prepared is \
                    saved. Repeat the same call to continue; it finishes in a bounded number \
                    of calls. Pass a larger budget_ms to wait longer in one call. This is not \
                    an empty result.",
    })
}

fn unsupported(message: String) -> Value {
    json!({ "status": "unsupported", "message": message })
}

/// The image of a session, or the unsupported reply.
pub(super) fn image_of(session: &Session<'_>) -> Result<std::result::Result<Arc<Image>, Value>> {
    Ok(match session.image()? {
        Ok((_, image)) => Ok(image.clone()),
        Err(message) => Err(unsupported(message.clone())),
    })
}

/// The features of one build: stored, or built within the deadline.
fn features_of(
    session: &Session<'_>,
    index: &FunctionIndex,
    which: Which,
    deadline: Instant,
    ms: u64,
) -> Result<std::result::Result<Features, Value>> {
    if let Stored::Ready(features) =
        features::load(session.root, session.binary_id, index.index_id())?
    {
        return Ok(Ok(*features));
    }
    let image = match image_of(session)? {
        Ok(image) => image,
        Err(reply) => return Ok(Err(reply)),
    };
    match features::build(
        session.root,
        session.binary_id,
        &image,
        index,
        Some(deadline),
    )? {
        BuildOutcome::Ready(features) => Ok(Ok(*features)),
        BuildOutcome::Preparing(fraction) => Ok(Err(preparing(
            session,
            "diff_features",
            which,
            fraction,
            ms,
        ))),
    }
}

fn side_header(session: &Session<'_>, index: &FunctionIndex, features: &Features) -> SideHeader {
    SideHeader {
        binary_id: session.binary_id.to_owned(),
        function_index_id: index.index_id().to_owned(),
        features_id: features.id.clone(),
        format: index.header.format.clone(),
        architecture: index.header.architecture.clone(),
        functions: index.len(),
        function_index_status: if index.header.status == IndexStatus::Complete {
            "complete"
        } else {
            "partial"
        }
        .to_owned(),
        coverage: features.header.coverage.clone(),
    }
}

fn causes(old: &SideHeader, new: &SideHeader, work_bound: bool) -> Vec<String> {
    let mut causes = Vec::new();
    for (label, side) in [("old", old), ("new", new)] {
        if side.function_index_status != "complete" {
            causes.push(format!(
                "{label}_function_index_partial: discovery did not decode every executable byte or reached a bound; functions it missed are in neither list"
            ));
        }
        let coverage = &side.coverage;
        for (count, what) in [
            (coverage.unreadable_functions, "unreadable_functions"),
            (coverage.truncated_functions, "truncated_functions"),
            (coverage.skipped_functions, "skipped_functions"),
        ] {
            if count != 0 {
                causes.push(format!("{label}_{what}: {count}"));
            }
        }
    }
    if work_bound {
        causes.push(
            "work_bound_reached: the structural matcher stopped at its round or score bound; some unmatched functions may have counterparts"
                .to_owned(),
        );
    }
    causes
}

pub(super) struct PreparedDiff {
    pub(super) diff: Diff,
    pub(super) old_index: Arc<FunctionIndex>,
    pub(super) new_index: Arc<FunctionIndex>,
    pub(super) old_features: Features,
    pub(super) new_features: Features,
    pub(super) isa: Isa,
}

pub(super) fn prepare_diff(
    old: &Session<'_>,
    new: &Session<'_>,
    use_names: bool,
) -> Result<std::result::Result<PreparedDiff, Value>> {
    let started = Instant::now();
    let ms = old.budget.ms.unwrap_or(onecall::MAX_BUDGET_MS);
    let deadline = started + Duration::from_millis(ms);
    macro_rules! stage {
        ($expression:expr) => {
            match $expression? {
                Ok(value) => value,
                Err(reply) => return Ok(Err(reply)),
            }
        };
    }
    let old_index = stage!(old.functions(0, 2));
    let new_index = stage!(new.functions(1, 2));
    let (format, architecture) = (&old_index.header.format, &old_index.header.architecture);
    if format != &new_index.header.format || architecture != &new_index.header.architecture {
        return Ok(Err(unsupported(format!(
            "the two builds differ in format or architecture: old is {format} {architecture}, new is {} {}",
            new_index.header.format, new_index.header.architecture
        ))));
    }
    if format == "macho" {
        let old_image = stage!(image_of(old));
        if let Some(encryption) = &old_image.info.encryption {
            return Ok(Err(unsupported(format!(
                "old build encryption ({}, cryptid {}): {}",
                encryption.scheme, encryption.cryptid, encryption.reason
            ))));
        }
        let new_image = stage!(image_of(new));
        if let Some(encryption) = &new_image.info.encryption {
            return Ok(Err(unsupported(format!(
                "new build encryption ({}, cryptid {}): {}",
                encryption.scheme, encryption.cryptid, encryption.reason
            ))));
        }
    }
    let Some(isa) = Isa::for_format(format, architecture) else {
        return Ok(Err(unsupported(format!(
            "the diff decodes x86-64, i386, AArch64 and ARM32 code; these builds are {format} {architecture}"
        ))));
    };
    let old_features = stage!(features_of(old, &old_index, Which::Old, deadline, ms));
    if Instant::now() >= deadline
        && features::load(new.root, new.binary_id, new_index.index_id())?.is_absent()
    {
        return Ok(Err(preparing(new, "diff_features", Which::New, 0.0, ms)));
    }
    let new_features = stage!(features_of(new, &new_index, Which::New, deadline, ms));
    let old_header = side_header(old, &old_index, &old_features);
    let new_header = side_header(new, &new_index, &new_features);
    let id = result::diff_id(&old_header, &new_header, use_names);
    let diff = match result::load(old.root, &id)? {
        Some(diff) => diff,
        None => {
            let matching = Instant::now();
            let old_side = matcher::Side::new(&old_features, &old_index);
            let new_side = matcher::Side::new(&new_features, &new_index);
            let outcome = matcher::run(&old_side, &new_side, use_names);
            let header = result::Header {
                profile: result::DIFF_PROFILE.to_owned(),
                causes: causes(&old_header, &new_header, outcome.work_bound_reached),
                old: old_header,
                new: new_header,
                use_names,
                counts: result::counts(&outcome),
                rounds: outcome.rounds,
                scores: outcome.scores,
                match_ms: matching.elapsed().as_millis() as u64,
            };
            result::write(old.root, &id, header, outcome)?
        }
    };
    Ok(Ok(PreparedDiff {
        diff,
        old_index,
        new_index,
        old_features,
        new_features,
        isa,
    }))
}

/// Compare two builds. `old` and `new` are sessions on the two binaries;
/// their budgets are shared: the call stops preparing at the first
/// deadline.
pub fn diff(old: &Session<'_>, new: &Session<'_>, request: &Request) -> Result<Value> {
    let limit = request.limit.unwrap_or(if request.view == View::Pair {
        DEFAULT_LINE_LIMIT
    } else {
        DEFAULT_LIMIT
    });
    ensure!(
        (1..=MAX_LIMIT).contains(&limit),
        "limit must be 1..={MAX_LIMIT}"
    );
    if let Some(text) = &request.name_contains {
        ensure!(
            !text.is_empty() && text.len() <= MAX_FILTER_BYTES,
            "name_contains must be 1..={MAX_FILTER_BYTES} bytes"
        );
    }
    ensure!(
        request.view == View::Pair || request.function.is_none(),
        "function is only used by the pair view"
    );
    ensure!(
        request.view != View::Pair || request.function.is_some(),
        "the pair view needs a function of the old or new build"
    );
    let prepared = match prepare_diff(old, new, request.use_names)? {
        Ok(prepared) => prepared,
        Err(reply) => return Ok(reply),
    };
    let PreparedDiff {
        diff,
        old_index,
        new_index,
        old_features,
        new_features,
        isa,
    } = prepared;
    let context = Context {
        diff: &diff,
        old_index: &old_index,
        new_index: &new_index,
        request,
        limit,
    };
    let mut reply = match request.view {
        View::Pair => {
            let pair = PairRequest {
                old,
                new,
                old_features: &old_features,
                new_features: &new_features,
                isa,
            };
            context.pair(&pair)?
        }
        _ => context.listing(),
    };
    reply["view"] = json!(request.view.as_str());
    reply["diff_id"] = json!(diff.id);
    reply["old"] = json!({ "binary_id": old.binary_id });
    reply["new"] = json!({ "binary_id": new.binary_id });
    if !diff.header.causes.is_empty() && reply["status"] == "complete" {
        reply["status"] = json!("partial");
    }
    if !diff.header.causes.is_empty() {
        reply["partial"] = json!(diff.header.causes);
    }
    reply["observed"] = json!(OBSERVED);
    reply["inferred"] = json!(INFERRED);
    if request.detail == onecall::Detail::Full {
        reply["diff"] = json!({
            "old": diff.header.old,
            "new": diff.header.new,
            "use_names": diff.header.use_names,
            "rounds": diff.header.rounds,
            "scores": diff.header.scores,
            "match_ms": diff.header.match_ms,
        });
    } else if !request.use_names {
        reply["use_names"] = json!(false);
    }
    Ok(reply)
}

struct PairRequest<'a, 's> {
    old: &'a Session<'s>,
    new: &'a Session<'s>,
    old_features: &'a Features,
    new_features: &'a Features,
    isa: Isa,
}

struct Context<'a> {
    diff: &'a Diff,
    old_index: &'a FunctionIndex,
    new_index: &'a FunctionIndex,
    request: &'a Request,
    limit: usize,
}

pub(super) fn clip(text: &str) -> String {
    if text.len() <= MAX_NAME_BYTES {
        return text.to_owned();
    }
    let mut end = MAX_NAME_BYTES;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &text[..end])
}

/// A function of one build as a row: address and, when known, its name and
/// whether the name is inferred.
fn function_ref(index: &FunctionIndex, ordinal: u32, full: bool) -> Value {
    let function = index.function(ordinal as usize);
    let mut row = json!({ "address": hex(function.address) });
    if let Some(name) = index.function_name(&function) {
        row["name"] = json!(clip(name.name));
        if observed_name(index, ordinal as usize).is_none()
            && name.kind != crate::function_index::NameKind::ImportThunk
        {
            row["name_inferred"] = json!(true);
        }
        if name.kind == crate::function_index::NameKind::ImportThunk {
            row["import_thunk"] = json!(true);
        }
    }
    if full {
        row["size"] = json!(function.end.saturating_sub(function.address));
        row["extent"] = json!(function.extent_kind());
    }
    row
}

impl Context<'_> {
    fn full(&self) -> bool {
        self.request.detail == onecall::Detail::Full
    }

    fn pair_json(&self, pair: &Pair) -> Value {
        let mut row = json!({
            "old": function_ref(self.old_index, pair.old, self.full()),
            "new": function_ref(self.new_index, pair.new, self.full()),
            "class": if pair.identical { "identical" } else { "changed" },
            "similarity": pair.similarity,
            "basis": basis::name(pair.basis),
            "confidence": pair.confidence,
        });
        let changes = change::names(pair.changes);
        if !changes.is_empty() {
            row["changes"] = json!(changes);
        }
        if pair.basis == basis::STRUCTURE {
            row["evidence"] = json!(source::names(pair.sources));
        }
        row
    }

    fn name_matches(&self, index: &FunctionIndex, ordinal: u32) -> bool {
        let Some(needle) = &self.request.name_contains else {
            return true;
        };
        let needle = needle.to_lowercase();
        let function = index.function(ordinal as usize);
        index.function_name(&function).is_some_and(|name| {
            name.name.to_lowercase().contains(&needle)
                || name
                    .detail
                    .is_some_and(|detail| detail.to_lowercase().contains(&needle))
        })
    }

    fn in_range(&self, index: &FunctionIndex, ordinal: u32) -> bool {
        let address = index.function(ordinal as usize).address;
        self.request.from.is_none_or(|from| address >= from)
            && self.request.to.is_none_or(|to| address < to)
    }

    fn keep_pair(&self, pair: &Pair) -> bool {
        let range = match self.request.side.unwrap_or(Which::Old) {
            Which::Old => self.in_range(self.old_index, pair.old),
            Which::New => self.in_range(self.new_index, pair.new),
        };
        range
            && (self.name_matches(self.old_index, pair.old)
                || self.name_matches(self.new_index, pair.new))
    }

    fn page(&self, rows: Vec<Value>) -> Value {
        let total = rows.len();
        let offset = self.request.offset.min(total);
        let end = offset.saturating_add(self.limit).min(total);
        json!({
            "total": total,
            "offset": offset,
            "rows": rows[offset..end],
            "next_offset": (end < total).then_some(end),
        })
    }

    fn listing(&self) -> Value {
        let diff = self.diff;
        let mut reply = match self.request.view {
            View::Summary => {
                let top: Vec<Value> = diff
                    .changed
                    .iter()
                    .map(|at| &diff.pairs[*at as usize])
                    .filter(|pair| self.keep_pair(pair))
                    .take(SUMMARY_ROWS)
                    .map(|pair| self.pair_json(pair))
                    .collect();
                json!({
                    "counts": diff.header.counts,
                    "most_changed": top,
                    "next": "view changed pages every changed pair, least similar first; view pair with a function gives the blocks, calls, strings, constants and pseudocode lines that differ",
                })
            }
            View::Changed => self.page(
                diff.changed
                    .iter()
                    .map(|at| &diff.pairs[*at as usize])
                    .filter(|pair| self.keep_pair(pair))
                    .map(|pair| self.pair_json(pair))
                    .collect(),
            ),
            View::Identical => self.page(
                diff.pairs
                    .iter()
                    .filter(|pair| pair.identical && self.keep_pair(pair))
                    .map(|pair| self.pair_json(pair))
                    .collect(),
            ),
            View::Added | View::Removed => {
                let (list, index) = if self.request.view == View::Added {
                    (&diff.added, self.new_index)
                } else {
                    (&diff.removed, self.old_index)
                };
                self.page(
                    list.iter()
                        .filter(|ordinal| {
                            self.in_range(index, **ordinal) && self.name_matches(index, **ordinal)
                        })
                        .map(|ordinal| function_ref(index, *ordinal, self.full()))
                        .collect(),
                )
            }
            View::Unmatched => self.page(
                diff.groups
                    .iter()
                    .filter(|(olds, news)| {
                        olds.iter().any(|o| self.name_matches(self.old_index, *o))
                            || news.iter().any(|n| self.name_matches(self.new_index, *n))
                    })
                    .map(|(olds, news)| {
                        json!({
                            "old": olds.iter().map(|o| function_ref(self.old_index, *o, false)).collect::<Vec<_>>(),
                            "new": news.iter().map(|n| function_ref(self.new_index, *n, false)).collect::<Vec<_>>(),
                            "note": "These functions have several equally good candidates; none is paired.",
                        })
                    })
                    .collect(),
            ),
            View::Pair => unreachable!("the pair view has its own answer"),
        };
        reply["status"] = json!("complete");
        if self.request.view != View::Summary {
            reply["counts"] = json!(diff.header.counts);
        }
        reply
    }

    /// The ordinal a function argument names in one build.
    fn locate(&self, index: &FunctionIndex, subject: &Subject) -> Option<u32> {
        match subject {
            Subject::Address(address) => match index.containing(*address) {
                crate::function_index::Containing::Inside(function) => {
                    Some(function.ordinal as u32)
                }
                _ => None,
            },
            Subject::Name(text) => {
                let found = index.search(&NameQuery {
                    text: text.clone(),
                    contains: false,
                    ignore_case: false,
                });
                found
                    .into_iter()
                    .find_map(|ordinal| index.name(ordinal).function)
                    .map(|ordinal| ordinal as u32)
            }
        }
    }

    fn pair(&self, request: &PairRequest<'_, '_>) -> Result<Value> {
        let diff = self.diff;
        let which = self.request.side.unwrap_or(Which::Old);
        let subject = self.request.function.as_ref().expect("checked above");
        let index = match which {
            Which::Old => self.old_index,
            Which::New => self.new_index,
        };
        let Some(ordinal) = self.locate(index, subject) else {
            return Ok(json!({
                "status": "not_found",
                "message": format!(
                    "No function of the {} build has that name or contains that address. Use find_function on that build, or pass side.",
                    if which == Which::Old { "old" } else { "new" }
                ),
            }));
        };
        let pairs = detail::PairMap::new(diff);
        let found = match which {
            Which::Old => diff
                .pairs
                .binary_search_by_key(&ordinal, |pair| pair.old)
                .ok(),
            Which::New => diff.pairs.iter().position(|pair| pair.new == ordinal),
        };
        let Some(at) = found else {
            let (list, label) = match which {
                Which::Old => (&diff.removed, "removed"),
                Which::New => (&diff.added, "added"),
            };
            let place = if list.contains(&ordinal) {
                label
            } else {
                "ambiguous"
            };
            return Ok(json!({
                "status": if place == "ambiguous" { "ambiguous" } else { "not_found" },
                "function": function_ref(index, ordinal, true),
                "where": place,
                "message": if place == "ambiguous" {
                    "The function has several equally good candidates in the other build and is not paired. View unmatched lists the group."
                } else if place == "removed" {
                    "The function has no counterpart in the new build: it is listed as removed."
                } else {
                    "The function has no counterpart in the old build: it is listed as added."
                },
            }));
        };
        let pair = diff.pairs[at];
        let images = (image_of(request.old)?, image_of(request.new)?);
        let (old_image, new_image) = match images {
            (Ok(old), Ok(new)) => (old, new),
            (Err(reply), _) | (_, Err(reply)) => return Ok(reply),
        };
        let old_side = detail::PairSide {
            index: self.old_index,
            features: request.old_features,
            image: &old_image,
            ordinal: pair.old,
        };
        let new_side = detail::PairSide {
            index: self.new_index,
            features: request.new_features,
            image: &new_image,
            ordinal: pair.new,
        };
        let code = detail::code(diff, &pairs, &old_side, &new_side, request.isa);
        let options = onecall::DecompileOptions {
            max_bytes: onecall::MAX_DECOMPILE_BYTES,
            ..onecall::DecompileOptions::default()
        };
        let decompile = |session: &Session<'_>, ordinal: u32, index: &FunctionIndex| {
            let address = index.function(ordinal as usize).address;
            onecall::decompile(session, &Subject::Address(address), options)
        };
        let old_text = decompile(request.old, pair.old, self.old_index)?;
        let new_text = decompile(request.new, pair.new, self.new_index)?;
        let status_of = |reply: &Value| {
            let mut status = json!({
                "status": reply["status"],
                "complete_text": reply["complete_text"],
            });
            // The return-types evidence, when the layer dropped a result:
            // the diff explains identical pseudocode whose only difference
            // is a return value the text does not show.
            if let Some(returns) = reply["decompilation"].get("returns") {
                status["returns"] = returns.clone();
            }
            status
        };
        let lines = match (
            old_text["pseudocode"].as_str(),
            new_text["pseudocode"].as_str(),
        ) {
            (Some(left), Some(right)) => {
                let mut lines = pseudocode_diff::pseudocode(
                    diff,
                    &pairs,
                    &old_side,
                    &new_side,
                    left,
                    right,
                    self.request.offset,
                    self.limit,
                );
                if old_text["complete_text"] != true || new_text["complete_text"] != true {
                    lines["status"] = json!("partial");
                    lines["note"] =
                        json!("At least one pseudocode text was cut at the decompile byte bound.");
                }
                lines
            }
            _ => json!({
                "status": "failed",
                "message": "No pseudocode text for at least one side; see old_decompile and new_decompile.",
                "old_decompile": old_text.get("message").cloned().unwrap_or(old_text["status"].clone()),
                "new_decompile": new_text.get("message").cloned().unwrap_or(new_text["status"].clone()),
            }),
        };
        let mut reply = json!({
            "status": "complete",
            "pair": self.pair_json(&pair),
            "code": code,
            "pseudocode_diff": lines,
            "decompilation": { "old": status_of(&old_text), "new": status_of(&new_text) },
            "normalised": "In pseudocode lines, a matched function's address reads as its name (old build first) or fn_<pair>, an unmatched one as fn_unmatched, an address inside the function as L<n>, a string address as its quoted text, another mapped address as data_<n>, numbered by first use on each side.",
        });
        if reply["pseudocode_diff"]["status"] != "complete" {
            reply["status"] = json!("partial");
        }
        Ok(reply)
    }
}

