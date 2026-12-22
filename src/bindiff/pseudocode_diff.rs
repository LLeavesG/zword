//! Pseudocode normalisation, skeleton alignment, bijective variable guard,
//! and unified C diff generation.

use std::collections::{HashMap, HashSet};

use serde_json::{Value, json};

use super::{
    detail::{Labeller, PairMap, PairSide, pair_label},
    features::{Layout, RefKind, string_at},
    line_diff::{Edit, MAX_DIFF_LINES, format_unified_diff, hunk_lines, line_diff},
    result::Diff,
};

/// Rewrites the addresses in pseudocode of one build so the text of two
/// builds compares: a function becomes its pair label, an address inside
/// the function `L<n>`, a string its quoted text, other mapped addresses
/// `data_<n>`, numbered by first use.
pub(crate) struct Normaliser<'a> {
    labeller: &'a Labeller<'a>,
    side: &'a PairSide<'a>,
    layout: Layout,
    func_data_targets: HashSet<u64>,
    is_new: bool,
    labels: HashMap<u64, String>,
    next_label: usize,
    next_data: usize,
}

impl<'a> Normaliser<'a> {
    pub(crate) fn new(labeller: &'a Labeller<'a>, side: &'a PairSide<'a>, is_new: bool) -> Self {
        let function = &side.features.functions[side.ordinal as usize];
        let func_data_targets = side
            .features
            .references_of(function)
            .iter()
            .filter(|reference| reference.kind == RefKind::Data)
            .map(|reference| reference.target)
            .collect();
        Self {
            labeller,
            side,
            layout: Layout::new(side.image),
            func_data_targets,
            is_new,
            labels: HashMap::new(),
            next_label: 0,
            next_data: 0,
        }
    }

    fn address(&mut self, value: u64, label: bool, is_raw_hex: bool) -> Option<String> {
        if let Some(known) = self.labels.get(&value) {
            return Some(known.clone());
        }
        let function = &self.side.features.functions[self.side.ordinal as usize];
        let inside = value >= function.address && value < function.end.max(function.address + 1);
        let text = if label {
            self.next_label += 1;
            format!("L{}", self.next_label)
        } else if let Some(entry) = self.side.index.at_entry(value) {
            match self.labeller.pairs.of(self.is_new, entry.ordinal as u32) {
                Some(pair) => pair_label(
                    self.labeller.diff,
                    self.labeller.old_index,
                    self.labeller.new_index,
                    pair,
                ),
                None => "fn_unmatched".to_owned(),
            }
        } else if inside && value >= 0x1000 {
            self.next_label += 1;
            format!("L{}", self.next_label)
        } else if !(value >= 0x1000 && self.layout.is_mapped(value)) {
            return None;
        } else if is_raw_hex
            && !self.layout.immediates_can_be_addresses()
            && !self.func_data_targets.contains(&value)
        {
            // In PIE images mapped at 0x0, raw hex immediates (e.g. 0xffff, 0x1002c)
            // inside .text/.dynstr offsets must stay numeric unless decoded as a Data ref.
            return None;
        } else if let Some(text) = string_at(self.side.image, value) {
            format!("{text:?}")
        } else {
            self.next_data += 1;
            format!("data_{}", self.next_data)
        };
        self.labels.insert(value, text.clone());
        Some(text)
    }

    pub fn line(&mut self, line: &str) -> String {
        let line = strip_address_comments(line);
        let bytes = line.as_bytes();
        let mut out = String::with_capacity(line.len());
        let mut at = 0;
        while at < bytes.len() {
            if bytes[at] == b'"' {
                let q_end = scan_quoted_end(&line, at, b'"');
                out.push_str(&line[at..q_end]);
                at = q_end;
                continue;
            }
            let start = at;
            if bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_' {
                while at < bytes.len()
                    && (bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_')
                {
                    at += 1;
                }
                let word = &line[start..at];
                if let Some(rest) = word.strip_prefix("s_")
                    && let Some((hex_part, suffix)) = rest.split_once('_')
                    && !hex_part.is_empty()
                    && hex_part.bytes().all(|b| b.is_ascii_hexdigit())
                    && !suffix.is_empty()
                    && suffix.bytes().all(|b| b.is_ascii_digit())
                {
                    out.push_str("s_");
                    out.push_str(suffix);
                    continue;
                }
                let parsed = if let Some(digits) = word.strip_prefix("0x") {
                    u64::from_str_radix(digits, 16)
                        .ok()
                        .map(|v| (v, false, true))
                } else if let Some(digits) = word.strip_prefix("sub_") {
                    u64::from_str_radix(digits, 16)
                        .ok()
                        .map(|v| (v, false, false))
                } else if let Some(digits) = word.strip_prefix("g_") {
                    u64::from_str_radix(digits, 16)
                        .ok()
                        .map(|v| (v, false, false))
                } else if let Some(digits) = word.strip_prefix("L_") {
                    u64::from_str_radix(digits, 16)
                        .ok()
                        .map(|v| (v, true, false))
                } else {
                    None
                };
                match parsed.and_then(|(value, label, is_raw_hex)| {
                    self.address(value, label, is_raw_hex)
                }) {
                    Some(text) => out.push_str(&text),
                    None => out.push_str(word),
                }
            } else {
                let character = line[at..].chars().next().unwrap_or(' ');
                out.push(character);
                at += character.len_utf8();
            }
        }
        out
    }
}

fn scan_quoted_end(line: &str, start: usize, quote: u8) -> usize {
    let bytes = line.as_bytes();
    let mut i = start + 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
        } else if bytes[i] == quote {
            return i + 1;
        } else {
            i += 1;
        }
    }
    bytes.len()
}

/// Remove ` /* 0x1234 */` address notes the decompiler puts after strings.
fn strip_address_comments(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(at) = rest.find(" /* 0x") {
        let after = &rest[at + 6..];
        let digits = after
            .bytes()
            .take_while(|byte| byte.is_ascii_hexdigit())
            .count();
        if digits > 0 && after[digits..].starts_with(" */") {
            out.push_str(&rest[..at]);
            rest = &after[digits + 3..];
        } else {
            out.push_str(&rest[..at + 6]);
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

/// Strip `/* ... */` comments outside quoted strings (preserving `args:` payloads)
/// and collapse ASCII whitespace to single spaces.
fn strip_comments_keep_args(line: &str) -> String {
    let mut cleaned = String::with_capacity(line.len());
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let q_end = scan_quoted_end(line, i, bytes[i]);
            cleaned.push_str(&line[i..q_end]);
            i = q_end;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            if let Some(rel_end) = line[i + 2..].find("*/") {
                let inner = line[i + 2..i + 2 + rel_end].trim();
                if let Some(rest) = inner.strip_prefix("args:") {
                    let payload = rest
                        .strip_suffix(", ... argument count unknown")
                        .or_else(|| rest.strip_suffix(", argument count unknown"))
                        .unwrap_or(rest)
                        .trim();
                    if !payload.is_empty() {
                        if !cleaned.ends_with(' ') {
                            cleaned.push(' ');
                        }
                        cleaned.push_str(payload);
                    }
                }
                i += 2 + rel_end + 2;
                if !cleaned.ends_with(' ') {
                    cleaned.push(' ');
                }
            } else {
                break;
            }
        } else {
            let ch = line[i..].chars().next().unwrap_or(' ');
            if ch.is_ascii_whitespace() {
                if !cleaned.ends_with(' ') {
                    cleaned.push(' ');
                }
            } else {
                cleaned.push(ch);
            }
            i += ch.len_utf8();
        }
    }
    cleaned
}

/// Strip `/* ... */` comments outside quoted strings and normalize pseudocode
/// tokens/indentation for line alignment across builds.
pub(crate) fn skeleton_key(line: &str) -> String {
    skeleton_key_with_pin(line, &|_| None)
}

fn skeleton_key_with_pin<'a>(line: &str, pin: &dyn Fn(&str) -> Option<&'a str>) -> String {
    let cleaned = strip_comments_keep_args(line);
    let trimmed = cleaned.trim();
    let tb = trimmed.as_bytes();
    let mut out = String::with_capacity(trimmed.len());
    let mut at = 0;
    while at < tb.len() {
        if tb[at] == b'"' || tb[at] == b'\'' {
            let q_end = scan_quoted_end(trimmed, at, tb[at]);
            out.push_str(&trimmed[at..q_end]);
            at = q_end;
            continue;
        }
        if tb[at].is_ascii_alphanumeric() || tb[at] == b'_' {
            let start = at;
            while at < tb.len() && (tb[at].is_ascii_alphanumeric() || tb[at] == b'_') {
                at += 1;
            }
            let word = &trimmed[start..at];
            if is_var_token(word)
                && let Some(canonical) = pin(word)
            {
                out.push('\x01');
                out.push_str(canonical);
            } else if let Some(rest) = word.strip_prefix('v')
                && !rest.is_empty()
                && rest.bytes().all(|b| b.is_ascii_digit())
            {
                out.push_str("vN");
            } else if let Some(rest) = word.strip_prefix("local_")
                && !rest.is_empty()
                && rest.bytes().all(|b| b.is_ascii_hexdigit())
            {
                out.push_str("local_X");
            } else if let Some(rest) = word.strip_prefix("field_")
                && !rest.is_empty()
                && rest.bytes().all(|b| b.is_ascii_hexdigit())
            {
                out.push_str("field_X");
            } else if let Some(rest) = word.strip_prefix("s_")
                && !rest.is_empty()
                && rest.bytes().all(|b| b.is_ascii_digit())
            {
                out.push_str("s_T");
            } else if let Some(rest) = word.strip_prefix("data_")
                && !rest.is_empty()
                && rest.bytes().all(|b| b.is_ascii_digit())
            {
                out.push_str("data_X");
            } else if let Some(rest) = word.strip_prefix('L')
                && !rest.is_empty()
                && rest.bytes().all(|b| b.is_ascii_digit())
            {
                out.push_str("L_N");
            } else if let Some(rest) = word.strip_prefix("__mrs_tpidr_el0__x")
                && rest.bytes().all(|b| b.is_ascii_digit())
            {
                out.push_str("__mrs_tpidr_el0");
            } else if (out.ends_with("sp - ") || out.ends_with("sp + "))
                && let Some(hex_digits) = word.strip_prefix("0x")
                && !hex_digits.is_empty()
                && hex_digits.bytes().all(|b| b.is_ascii_hexdigit())
            {
                out.push_str("0xX");
            } else {
                out.push_str(word);
            }
        } else {
            let ch = trimmed[at..].chars().next().unwrap_or(' ');
            out.push(ch);
            at += ch.len_utf8();
        }
    }
    out
}

fn is_var_token(word: &str) -> bool {
    if let Some(rest) = word.strip_prefix('v') {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some(rest) = word.strip_prefix("local_") {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_hexdigit());
    }
    if let Some(rest) = word.strip_prefix("field_") {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_hexdigit());
    }
    false
}

fn extract_var_tokens(line: &str) -> Vec<&str> {
    let bytes = line.as_bytes();
    let mut vars = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at] == b'"' || bytes[at] == b'\'' {
            at = scan_quoted_end(line, at, bytes[at]);
            continue;
        }
        if bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_' {
            let start = at;
            while at < bytes.len() && (bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_') {
                at += 1;
            }
            let word = &line[start..at];
            if is_var_token(word) {
                vars.push(word);
            }
        } else {
            let ch = line[at..].chars().next().unwrap_or(' ');
            at += ch.len_utf8();
        }
    }
    vars
}

fn starts_with_var_assign(line: &str) -> bool {
    let trimmed = line.trim_start();
    let mut end = 0;
    let bytes = trimmed.as_bytes();
    while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
        end += 1;
    }
    if end == 0 || !is_var_token(&trimmed[..end]) {
        return false;
    }
    trimmed[end..].trim_start().starts_with("= ")
}

fn is_var_chain(expr: &str) -> bool {
    if expr.is_empty() {
        return false;
    }
    let mut rest = expr;
    loop {
        let next = match (rest.find('.'), rest.find("->")) {
            (Some(a), Some(b)) => Some((a.min(b), if a < b { 1 } else { 2 })),
            (Some(a), None) => Some((a, 1)),
            (None, Some(b)) => Some((b, 2)),
            (None, None) => None,
        };
        match next {
            Some((pos, sep_len)) => {
                if !is_var_token(&rest[..pos]) {
                    return false;
                }
                rest = &rest[pos + sep_len..];
                if rest.is_empty() {
                    return false;
                }
            }
            None => return is_var_token(rest),
        }
    }
}

fn is_pure_var_copy(cleaned: &str) -> bool {
    let Some(body) = cleaned.trim().strip_suffix(';').map(str::trim) else {
        return false;
    };
    let bytes = body.as_bytes();
    let mut eq_at = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b != b'=' {
            continue;
        }
        let prev = i.checked_sub(1).and_then(|p| bytes.get(p).copied());
        let next = bytes.get(i + 1).copied();
        if matches!(
            prev,
            Some(b'!' | b'=' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^')
        ) || next == Some(b'=')
        {
            return false;
        }
        if eq_at.is_some() {
            return false;
        }
        eq_at = Some(i);
    }
    let Some(eq) = eq_at else {
        return false;
    };
    let lhs = body[..eq].trim();
    let lhs_ok = if is_var_chain(lhs) {
        true
    } else if let Some(split) = lhs.rfind([' ', '*']) {
        let prefix = lhs[..=split].trim();
        let target = lhs[split + 1..].trim();
        !prefix.is_empty()
            && prefix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b' ' | b'*'))
            && is_var_chain(target)
    } else {
        false
    };
    if !lhs_ok {
        return false;
    }
    let mut rhs = body[eq + 1..].trim();
    while let Some(after_open) = rhs.strip_prefix('(') {
        let Some(close) = after_open.find(')') else {
            return false;
        };
        let cast = after_open[..close].trim();
        if cast.is_empty()
            || !cast
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b' ' | b'*'))
        {
            return false;
        }
        rhs = after_open[close + 1..].trim();
    }
    is_var_chain(rhs)
}

fn has_high_anchor(cleaned: &str) -> bool {
    let bytes = cleaned.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at] == b'"' || bytes[at] == b'\'' {
            return true;
        }
        if bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_' {
            let start = at;
            while at < bytes.len() && (bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_') {
                at += 1;
            }
            let word = &cleaned[start..at];
            if let Some(hex) = word.strip_prefix("0x").or_else(|| word.strip_prefix("0X")) {
                if !hex.is_empty() && u64::from_str_radix(hex, 16).map_or(true, |v| v > 1) {
                    return true;
                }
            } else if word.bytes().all(|b| b.is_ascii_digit()) {
                if word.parse::<u64>().map_or(true, |v| v > 1) {
                    return true;
                }
            } else if !is_var_token(word)
                && !matches!(
                    word,
                    "if" | "else"
                        | "while"
                        | "for"
                        | "switch"
                        | "case"
                        | "return"
                        | "sizeof"
                        | "typeof"
                        | "__typeof__"
                        | "__attribute__"
                )
            {
                let mut look = at;
                while look < bytes.len() && bytes[look] == b' ' {
                    look += 1;
                }
                if bytes.get(look) == Some(&b'(') {
                    return true;
                }
            }
        } else {
            at += 1;
        }
    }
    false
}

/// Phase-1 voting weight for a matched line: high-anchor lines (quoted strings,
/// non-trivial constants, call names) dominate (`10`), while pure variable-to-
/// variable copy lines and declaration lines vote `0` so blind copy alignments
/// never poison the bijection (still checked by `line_bijective` in phase 2).
fn line_anchor_weight(line: &str) -> usize {
    let cleaned = strip_comments_keep_args(line);
    let trimmed = cleaned.trim();
    if has_high_anchor(trimmed) {
        return 10;
    }
    if trimmed.ends_with(';')
        && !trimmed.contains('=')
        && !trimmed.contains('(')
        && !trimmed.starts_with("return ")
        && !trimmed.starts_with("goto ")
    {
        return 0;
    }
    if is_pure_var_copy(trimmed) {
        return 0;
    }
    if starts_with_var_assign(line) { 3 } else { 1 }
}

fn infer_bijection<'a>(
    old_lines: &'a [String],
    new_lines: &'a [String],
    edits: &[Edit],
) -> (HashMap<&'a str, &'a str>, HashMap<&'a str, &'a str>) {
    let mut pair_weights: HashMap<(&str, &str), usize> = HashMap::new();
    for edit in edits {
        if let Edit::Same(o, n) = *edit {
            let ov = extract_var_tokens(&old_lines[o]);
            let nv = extract_var_tokens(&new_lines[n]);
            if ov.is_empty() || ov.len() != nv.len() {
                continue;
            }
            let weight = line_anchor_weight(&old_lines[o]).min(line_anchor_weight(&new_lines[n]));
            if weight == 0 {
                continue;
            }
            for (vo, vn) in ov.into_iter().zip(nv) {
                *pair_weights.entry((vo, vn)).or_default() += weight;
            }
        }
    }
    let mut ranked: Vec<((&str, &str), usize)> = pair_weights.into_iter().collect();
    ranked.sort_unstable_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| (a.0.0 != a.0.1).cmp(&(b.0.0 != b.0.1)))
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut known_fwd: HashMap<&str, &str> = HashMap::new();
    let mut known_rev: HashMap<&str, &str> = HashMap::new();
    for ((vo, vn), _) in ranked {
        if !known_fwd.contains_key(vo) && !known_rev.contains_key(vn) {
            known_fwd.insert(vo, vn);
            known_rev.insert(vn, vo);
        }
    }
    (known_fwd, known_rev)
}

/// Zero-FN bijective variable guard over skeleton-equal line matches: infers the
/// dominant 1-to-1 `vN`/`local_X`/`field_X` mapping across all equal skeleton
/// lines, and splits any line whose variable tokens break the bijection back
/// into `-` / `+`.
#[cfg(test)]
pub(crate) fn refine_skeleton_edits(
    old_lines: &[String],
    new_lines: &[String],
    edits: Vec<Edit>,
) -> Vec<Edit> {
    let (known_fwd, known_rev) = infer_bijection(old_lines, new_lines, &edits);
    refine_skeleton_edits_with(old_lines, new_lines, edits, known_fwd, known_rev)
}

fn refine_skeleton_edits_with<'a>(
    old_lines: &'a [String],
    new_lines: &'a [String],
    edits: Vec<Edit>,
    mut accepted_fwd: HashMap<&'a str, &'a str>,
    mut accepted_rev: HashMap<&'a str, &'a str>,
) -> Vec<Edit> {
    let mut out = Vec::with_capacity(edits.len());
    for edit in edits {
        let Edit::Same(o, n) = edit else {
            out.push(edit);
            continue;
        };
        let ov = extract_var_tokens(&old_lines[o]);
        let nv = extract_var_tokens(&new_lines[n]);
        if ov.len() == nv.len() && line_bijective(&ov, &nv, &accepted_fwd, &accepted_rev) {
            for (vo, vn) in ov.into_iter().zip(nv) {
                if !accepted_fwd.contains_key(vo) && !accepted_rev.contains_key(vn) {
                    accepted_fwd.insert(vo, vn);
                    accepted_rev.insert(vn, vo);
                }
            }
            out.push(Edit::Same(o, n));
        } else {
            out.push(Edit::Removed(o));
            out.push(Edit::Added(n));
        }
    }
    out
}

fn line_bijective<'a>(
    ov: &[&'a str],
    nv: &[&'a str],
    known_fwd: &HashMap<&'a str, &'a str>,
    known_rev: &HashMap<&'a str, &'a str>,
) -> bool {
    let mut local_fwd: HashMap<&str, &str> = HashMap::new();
    let mut local_rev: HashMap<&str, &str> = HashMap::new();
    for (&vo, &vn) in ov.iter().zip(nv) {
        if let Some(&expected) = known_fwd.get(vo)
            && expected != vn
        {
            return false;
        }
        if let Some(&expected) = known_rev.get(vn)
            && expected != vo
        {
            return false;
        }
        if let Some(&expected) = local_fwd.get(vo)
            && expected != vn
        {
            return false;
        }
        if let Some(&expected) = local_rev.get(vn)
            && expected != vo
        {
            return false;
        }
        local_fwd.insert(vo, vn);
        local_rev.insert(vn, vo);
    }
    true
}

fn normalise_pair_texts(
    diff: &Diff,
    pairs: &PairMap,
    old: &PairSide<'_>,
    new: &PairSide<'_>,
    old_text: &str,
    new_text: &str,
) -> (Vec<String>, Vec<String>, bool) {
    let labeller = Labeller {
        diff,
        pairs,
        old_index: old.index,
        new_index: new.index,
    };
    let mut cut = false;
    let mut normalise = |text: &str, side: &PairSide<'_>, is_new: bool| -> Vec<String> {
        let mut normaliser = Normaliser::new(&labeller, side, is_new);
        let lines: Vec<String> = text
            .lines()
            .filter(|line| !line.starts_with("// "))
            .take(MAX_DIFF_LINES + 1)
            .map(|line| normaliser.line(line))
            .collect();
        if lines.len() > MAX_DIFF_LINES {
            cut = true;
        }
        lines.into_iter().take(MAX_DIFF_LINES).collect()
    };
    (
        normalise(old_text, old, false),
        normalise(new_text, new, true),
        cut,
    )
}

fn compute_skeleton_edits(old_lines: &[String], new_lines: &[String]) -> Vec<Edit> {
    let old_keys: Vec<String> = old_lines.iter().map(|line| skeleton_key(line)).collect();
    let new_keys: Vec<String> = new_lines.iter().map(|line| skeleton_key(line)).collect();
    let raw_edits = line_diff(&old_keys, &new_keys).unwrap_or_default();
    let (known_fwd, known_rev) = infer_bijection(old_lines, new_lines, &raw_edits);
    if known_fwd.is_empty() {
        return refine_skeleton_edits_with(old_lines, new_lines, raw_edits, known_fwd, known_rev);
    }
    // Pass 2: pin anchored variables to their canonical new-side names so
    // identical-skeleton stack copy blocks align by variable identity rather
    // than blind index offset, then enforce global zero-FN bijection.
    let pinned_old: Vec<String> = old_lines
        .iter()
        .map(|line| skeleton_key_with_pin(line, &|word| known_fwd.get(word).copied()))
        .collect();
    let pinned_new: Vec<String> = new_lines
        .iter()
        .map(|line| {
            skeleton_key_with_pin(line, &|word| {
                known_rev.get_key_value(word).map(|(&key, _)| key)
            })
        })
        .collect();
    let pinned_edits = line_diff(&pinned_old, &pinned_new).unwrap_or(raw_edits);
    let (known_fwd2, known_rev2) = infer_bijection(old_lines, new_lines, &pinned_edits);
    refine_skeleton_edits_with(old_lines, new_lines, pinned_edits, known_fwd2, known_rev2)
}

/// Format a standard unified diff (`--- old/...`, `+++ new/...`, `@@ ... @@`)
/// from two normalised pseudocode texts using skeleton alignment + bijective
/// variable guard.
#[allow(clippy::too_many_arguments)]
pub(crate) fn unified_pseudocode_diff(
    diff: &Diff,
    pairs: &PairMap,
    old: &PairSide<'_>,
    new: &PairSide<'_>,
    old_label: &str,
    new_label: &str,
    old_text: &str,
    new_text: &str,
) -> String {
    let (old_lines, new_lines, _) =
        normalise_pair_texts(diff, pairs, old, new, old_text, new_text);
    let edits = compute_skeleton_edits(&old_lines, &new_lines);
    format_unified_diff(old_label, new_label, &old_lines, &new_lines, &edits)
}

/// Format a standard unified diff directly from two raw pseudocode strings
/// (used for unpaired functions or standalone address comparisons).
pub(crate) fn unified_text_diff_raw(
    old_label: &str,
    new_label: &str,
    old_c: &str,
    new_c: &str,
) -> String {
    let collect_lines = |src: &str| -> Vec<String> {
        src.lines()
            .filter(|l| !l.starts_with("// "))
            .take(MAX_DIFF_LINES)
            .map(str::to_owned)
            .collect()
    };
    let old_lines = collect_lines(old_c);
    let new_lines = collect_lines(new_c);
    let edits = compute_skeleton_edits(&old_lines, &new_lines);
    format_unified_diff(old_label, new_label, &old_lines, &new_lines, &edits)
}

/// Normalise two pseudocode texts and diff them for paged MCP replies.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pseudocode(
    diff: &Diff,
    pairs: &PairMap,
    old: &PairSide<'_>,
    new: &PairSide<'_>,
    old_text: &str,
    new_text: &str,
    offset: usize,
    limit: usize,
) -> Value {
    let (old_lines, new_lines, cut) =
        normalise_pair_texts(diff, pairs, old, new, old_text, new_text);
    let edits = compute_skeleton_edits(&old_lines, &new_lines);
    let added = edits.iter().filter(|e| matches!(e, Edit::Added(_))).count();
    let removed = edits
        .iter()
        .filter(|e| matches!(e, Edit::Removed(_)))
        .count();
    let lines = hunk_lines(&edits, &old_lines, &new_lines);
    let total = lines.len();
    let end = offset.saturating_add(limit).min(total);
    let mut reply = json!({
        "old_lines": old_lines.len(),
        "new_lines": new_lines.len(),
        "lines_cut_at": if cut { Some(MAX_DIFF_LINES) } else { None },
        "status": if cut { "partial" } else { "complete" },
        "equal": added == 0 && removed == 0,
        "lines_added": added,
        "lines_removed": removed,
        "total": total,
        "offset": offset,
        "hunk_lines": lines.get(offset.min(total)..end).unwrap_or_default(),
        "next_offset": (end < total).then_some(end),
    });
    let _ = &mut reply;
    reply
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn address_notes_are_removed() {
        assert_eq!(
            strip_address_comments("f(\"a\" /* 0x56848 */, 1) /* 0xzz */"),
            "f(\"a\", 1) /* 0xzz */"
        );
    }

    #[test]
    fn skeleton_key_retains_objc_stub_args_comment_and_normalizes_vars() {
        let k1 = skeleton_key(
            "objc_msgSend_isEqualToString_(v1 /* inferred receiver */ /* args: x2=CFSTR(\"iPhone18,4\"), ... argument count unknown */);",
        );
        let k2 = skeleton_key(
            "objc_msgSend_isEqualToString_(v9 /* inferred receiver */ /* args: x2=CFSTR(\"iPhone19,4\"), ... argument count unknown */);",
        );
        assert_ne!(k1, k2);
        assert!(k1.contains("x2=CFSTR(\"iPhone18,4\")"), "{k1}");
        assert!(k2.contains("x2=CFSTR(\"iPhone19,4\")"), "{k2}");

        let r1 = skeleton_key(
            "objc_msgSend_foo_(v1 /* inferred receiver */ /* args: x2=v3, ... argument count unknown */);",
        );
        let r2 = skeleton_key(
            "objc_msgSend_foo_(v8 /* inferred receiver */ /* args: x2=v99, ... argument count unknown */);",
        );
        assert_eq!(r1, r2);
    }

    #[test]
    fn skeleton_diff_collapses_var_renumbering_and_indent_shifts_but_catches_var_swap() {
        let old_lines = vec![
            "uint64_t v10 = foo(local_38, \"v10 stayed in string\");".to_owned(),
            "if (v10 != 0) {".to_owned(),
            "    bar(v10, v20);".to_owned(),
            "}".to_owned(),
        ];
        let new_lines_rename = vec![
            "    uint64_t v99 = foo(local_40, \"v10 stayed in string\");".to_owned(),
            "    if (v99 != 0) {".to_owned(),
            "        bar(v99, v31);".to_owned(),
            "    }".to_owned(),
        ];
        let ok = |ls: &[String]| ls.iter().map(|s| skeleton_key(s)).collect::<Vec<_>>();
        assert_eq!(ok(&old_lines), ok(&new_lines_rename));
        let edits_ok = refine_skeleton_edits(
            &old_lines,
            &new_lines_rename,
            line_diff(&ok(&old_lines), &ok(&new_lines_rename)).unwrap(),
        );
        assert!(edits_ok.iter().all(|e| matches!(e, Edit::Same(..))));

        // Ensure string literal tokens were NOT stripped
        assert!(skeleton_key("foo(v10, \"v10 stayed\")").contains("\"v10 stayed\""));

        // Variable swap inside call args MUST be caught (Zero-FN bijective guard)
        let new_lines_swapped = vec![
            "uint64_t v99 = foo(local_40, \"v10 stayed in string\");".to_owned(),
            "if (v99 != 0) {".to_owned(),
            "    bar(v31, v99);".to_owned(),
            "}".to_owned(),
        ];
        let edits_swapped = refine_skeleton_edits(
            &old_lines,
            &new_lines_swapped,
            line_diff(&ok(&old_lines), &ok(&new_lines_swapped)).unwrap(),
        );
        assert!(edits_swapped.contains(&Edit::Removed(2)));
        assert!(edits_swapped.contains(&Edit::Added(2)));
    }

    #[test]
    fn normaliser_preserves_hex_immediates_in_pie_binary() {
        use crate::{
            bindiff::features::{self, BuildOutcome},
            function_index,
            native_view::ImageSource,
            store::open_snapshot,
            strings::{fixtures, import_fixture},
        };

        // Construct a valid PIE ELF64 AArch64 image mapped at vaddr 0x0 with a
        // proper `.text` section (`SHF_ALLOC | SHF_EXECINSTR`) and `e_entry = 0x1000`.
        // Function at 0x1000 loads only 0x2400 ("real_string") via ADRP+ADD;
        // 0x2000 holds "name_journal", NOT referenced by code.
        let mut elf = vec![0_u8; 0x3000];
        elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        elf[16..18].copy_from_slice(&3_u16.to_le_bytes()); // ET_DYN
        elf[18..20].copy_from_slice(&183_u16.to_le_bytes()); // EM_AARCH64
        elf[20..24].copy_from_slice(&1_u32.to_le_bytes());
        elf[24..32].copy_from_slice(&0x1000_u64.to_le_bytes()); // e_entry
        elf[32..40].copy_from_slice(&0x40_u64.to_le_bytes()); // e_phoff
        elf[40..48].copy_from_slice(&0x2900_u64.to_le_bytes()); // e_shoff
        elf[52..54].copy_from_slice(&64_u16.to_le_bytes()); // e_ehsize
        elf[54..56].copy_from_slice(&56_u16.to_le_bytes()); // e_phentsize
        elf[56..58].copy_from_slice(&1_u16.to_le_bytes()); // e_phnum
        elf[58..60].copy_from_slice(&64_u16.to_le_bytes()); // e_shentsize
        elf[60..62].copy_from_slice(&3_u16.to_le_bytes()); // e_shnum
        elf[62..64].copy_from_slice(&2_u16.to_le_bytes()); // e_shstrndx
        let ph = &mut elf[0x40..0x40 + 56];
        ph[0..4].copy_from_slice(&1_u32.to_le_bytes()); // PT_LOAD
        ph[4..8].copy_from_slice(&5_u32.to_le_bytes()); // PF_R | PF_X
        ph[8..16].copy_from_slice(&0_u64.to_le_bytes()); // p_offset
        ph[16..24].copy_from_slice(&0_u64.to_le_bytes()); // p_vaddr = 0x0
        ph[32..40].copy_from_slice(&0x3000_u64.to_le_bytes());
        ph[40..48].copy_from_slice(&0x3000_u64.to_le_bytes());
        ph[48..56].copy_from_slice(&0x1000_u64.to_le_bytes());

        // Section headers at 0x2900: [0] NULL, [1] .text, [2] .shstrtab
        let shstr = b"\0.text\0.shstrtab\0";
        elf[0x2800..0x2800 + shstr.len()].copy_from_slice(shstr);
        // [1] .text (name=1, SHT_PROGBITS=1, SHF_ALLOC|SHF_EXECINSTR=6, addr=0x1000, off=0x1000, size=12)
        let s1 = 0x2900 + 64;
        elf[s1..s1 + 4].copy_from_slice(&1_u32.to_le_bytes());
        elf[s1 + 4..s1 + 8].copy_from_slice(&1_u32.to_le_bytes());
        elf[s1 + 8..s1 + 16].copy_from_slice(&6_u64.to_le_bytes());
        elf[s1 + 16..s1 + 24].copy_from_slice(&0x1000_u64.to_le_bytes());
        elf[s1 + 24..s1 + 32].copy_from_slice(&0x1000_u64.to_le_bytes());
        elf[s1 + 32..s1 + 40].copy_from_slice(&12_u64.to_le_bytes());
        elf[s1 + 48..s1 + 56].copy_from_slice(&4_u64.to_le_bytes());
        // [2] .shstrtab (name=7, SHT_STRTAB=3, off=0x2800, size=17)
        let s2 = 0x2900 + 128;
        elf[s2..s2 + 4].copy_from_slice(&7_u32.to_le_bytes());
        elf[s2 + 4..s2 + 8].copy_from_slice(&3_u32.to_le_bytes());
        elf[s2 + 24..s2 + 32].copy_from_slice(&0x2800_u64.to_le_bytes());
        elf[s2 + 32..s2 + 40].copy_from_slice(&(shstr.len() as u64).to_le_bytes());
        elf[s2 + 48..s2 + 56].copy_from_slice(&1_u64.to_le_bytes());

        // Code at 0x1000: adrp x0, +0x1000 (-> 0x2000); add x0, x0, #0x400; ret
        let code: [u32; 3] = [
            0x9000_0000 | (1 << 29),     // adrp x0, 0x2000
            0x9100_0000 | (0x400 << 10), // add x0, x0, #0x400 -> 0x2400
            0xd65f_03c0,                 // ret
        ];
        for (i, w) in code.iter().enumerate() {
            elf[0x1000 + i * 4..0x1000 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        elf[0x2000..0x2000 + 13].copy_from_slice(b"name_journal\0");
        elf[0x2400..0x2400 + 12].copy_from_slice(b"real_string\0");

        let scratch = fixtures::Scratch::new("detail-pie-norm");
        let root = &scratch.0;
        let bid = import_fixture(root, &elf);
        let snap = open_snapshot(root, &bid).unwrap();
        let image = ImageSource::resolve_in_store(root, &snap)
            .unwrap()
            .open()
            .unwrap();
        assert!(!Layout::new(&image).immediates_can_be_addresses());
        let idx = function_index::build(root, &bid, &snap, &image).unwrap();
        let entry = idx.at_entry(0x1000).expect("PIE .text entry discovered");
        let ord = entry.ordinal as u32;
        let BuildOutcome::Ready(feats) = features::build(root, &bid, &image, &idx, None).unwrap()
        else {
            panic!("expected ready features");
        };
        let diff = Diff {
            id: "d".into(),
            header: crate::bindiff::result::Header {
                profile: crate::bindiff::result::DIFF_PROFILE.into(),
                old: crate::bindiff::result::SideHeader {
                    binary_id: bid.clone(),
                    function_index_id: idx.index_id().into(),
                    features_id: feats.id.clone(),
                    format: "elf".into(),
                    architecture: "aarch64".into(),
                    functions: idx.len(),
                    function_index_status: "complete".into(),
                    coverage: feats.header.coverage.clone(),
                },
                new: crate::bindiff::result::SideHeader {
                    binary_id: bid.clone(),
                    function_index_id: idx.index_id().into(),
                    features_id: feats.id.clone(),
                    format: "elf".into(),
                    architecture: "aarch64".into(),
                    functions: idx.len(),
                    function_index_status: "complete".into(),
                    coverage: feats.header.coverage.clone(),
                },
                use_names: true,
                counts: crate::bindiff::result::Counts::default(),
                causes: vec![],
                rounds: 0,
                scores: 0,
                match_ms: 0,
            },
            pairs: vec![],
            removed: vec![],
            added: vec![],
            groups: vec![],
            changed: vec![],
        };
        let pair_map = PairMap::new(&diff);
        let labeller = Labeller {
            diff: &diff,
            pairs: &pair_map,
            old_index: &idx,
            new_index: &idx,
        };
        let side = PairSide {
            index: &idx,
            features: &feats,
            image: &image,
            ordinal: ord,
        };
        let mut norm = Normaliser::new(&labeller, &side, true);
        let out = norm.line("use(0x2000, 0x2400);");
        assert_eq!(out, "use(0x2000, \"real_string\");");
    }

    #[test]
    fn shifted_string_table_and_bottom_copies_collapse_to_inserted_entry() {
        // Simulates `+[SGIJumpAppManager canJumpAppSchemeKey]`:
        // 60+ string-anchored assignments shifted by 8 bytes due to one inserted entry,
        // followed by 66 pure variable-to-variable stack copy lines (plus the inserted copy).
        let mut old_lines = Vec::new();
        let mut new_lines = Vec::new();
        new_lines.push("local_98 = CFSTR(\"inserted_entry\");".to_owned());
        for i in 0..64 {
            let old_off = 0xa0 + i * 8;
            let new_off = 0xa8 + i * 8;
            old_lines.push(format!("local_{old_off:x} = CFSTR(\"key_{i}\");"));
            new_lines.push(format!("local_{new_off:x} = CFSTR(\"key_{i}\");"));
        }
        for i in 0..66 {
            let old_src = 0xa0 + (i % 64) * 8;
            let new_src = 0xa8 + (i % 64) * 8;
            let old_dst = 0x530 + i * 8;
            let new_dst = 0x550 + i * 8;
            old_lines.push(format!("local_{old_dst:x} = local_{old_src:x};"));
            new_lines.push(format!("local_{new_dst:x} = local_{new_src:x};"));
        }
        new_lines.push("local_760 = local_98;".to_owned());

        let edits = compute_skeleton_edits(&old_lines, &new_lines);
        let removed: Vec<usize> = edits
            .iter()
            .filter_map(|e| match *e {
                Edit::Removed(o) => Some(o),
                _ => None,
            })
            .collect();
        let added: Vec<usize> = edits
            .iter()
            .filter_map(|e| match *e {
                Edit::Added(n) => Some(n),
                _ => None,
            })
            .collect();
        assert!(removed.is_empty(), "unexpected removals: {removed:?}");
        assert_eq!(added, vec![0, new_lines.len() - 1]);
    }

    #[test]
    fn prepended_bottom_copy_entries_do_not_misalign_tail_copies() {
        // Reproduces `+[SGIJumpAppManager canJumpAppSchemeKey]`:
        // New entries inserted at the TOP of the bottom stack-copy block would
        // cause Pass-1 Myers on `local_X = local_X;` to match off-by-1 and fail
        // `line_bijective` for all 60+ trailing copies; Pass-2 pinned alignment
        // aligns them by anchored RHS variable identity.
        let mut old_lines = Vec::new();
        let mut new_lines = Vec::new();
        new_lines.push("local_98 = CFSTR(\"inserted_top\");".to_owned());
        for i in 0..64 {
            let off = 0xa0 + i * 8;
            old_lines.push(format!("local_{off:x} = CFSTR(\"key_{i}\");"));
            new_lines.push(format!("local_{off:x} = CFSTR(\"key_{i}\");"));
        }
        // Prepended copy in new_lines before the 64 unchanged copies (at shifted dst slots).
        new_lines.push("local_548 = local_98;".to_owned());
        for i in 0..64 {
            let src = 0xa0 + i * 8;
            let old_dst = 0x550 + i * 8;
            let new_dst = 0x570 + i * 8;
            old_lines.push(format!("local_{old_dst:x} = local_{src:x};"));
            new_lines.push(format!("local_{new_dst:x} = local_{src:x};"));
        }

        let edits = compute_skeleton_edits(&old_lines, &new_lines);
        let removed: Vec<usize> = edits
            .iter()
            .filter_map(|e| match *e {
                Edit::Removed(o) => Some(o),
                _ => None,
            })
            .collect();
        let added: Vec<usize> = edits
            .iter()
            .filter_map(|e| match *e {
                Edit::Added(n) => Some(n),
                _ => None,
            })
            .collect();
        assert!(removed.is_empty(), "unexpected removals: {removed:?}");
        assert_eq!(added, vec![0, 65]);
    }

    #[test]
    fn semantic_swap_in_bottom_copies_is_still_detected() {
        let mut old_lines = Vec::new();
        let mut new_lines = Vec::new();
        for i in 0..4 {
            let old_off = 0xa0 + i * 8;
            let new_off = 0xa8 + i * 8;
            old_lines.push(format!("local_{old_off:x} = CFSTR(\"k_{i}\");"));
            new_lines.push(format!("local_{new_off:x} = CFSTR(\"k_{i}\");"));
        }
        // Bottom copy lines: swap local_a8/local_b0 (new local_b0/local_b8) on line 5.
        old_lines.push("local_530 = local_a0;".to_owned());
        old_lines.push("local_538 = local_a8;".to_owned());
        new_lines.push("local_550 = local_a8;".to_owned());
        new_lines.push("local_558 = local_b8;".to_owned()); // swapped! expected local_b0

        let edits = compute_skeleton_edits(&old_lines, &new_lines);
        assert!(edits.contains(&Edit::Removed(5)), "{edits:?}");
        assert!(edits.contains(&Edit::Added(5)), "{edits:?}");
        // Anchored lines and non-swapped copy remain Same.
        for idx in 0..5 {
            assert!(
                edits.contains(&Edit::Same(idx, idx)),
                "idx={idx}: {edits:?}"
            );
        }
    }

    #[test]
    fn shifted_struct_fields_collapse_but_swapped_fields_are_detected() {
        let old_lines = vec![
            "v1->field_8 = CFSTR(\"alpha\");".to_owned(),
            "use_alpha(v1->field_8);".to_owned(),
            "v1->field_10 = CFSTR(\"beta\");".to_owned(),
            "use_beta(v1->field_10);".to_owned(),
            "use_pair(v1->field_8, v1->field_10);".to_owned(),
        ];
        // Shifted struct fields (+8 bytes) collapse cleanly.
        let new_shifted = vec![
            "v9->field_10 = CFSTR(\"alpha\");".to_owned(),
            "use_alpha(v9->field_10);".to_owned(),
            "v9->field_18 = CFSTR(\"beta\");".to_owned(),
            "use_beta(v9->field_18);".to_owned(),
            "use_pair(v9->field_10, v9->field_18);".to_owned(),
        ];
        let edits_shifted = compute_skeleton_edits(&old_lines, &new_shifted);
        assert!(
            edits_shifted.iter().all(|e| matches!(e, Edit::Same(..))),
            "{edits_shifted:?}"
        );

        // Swapped struct fields in call args MUST be caught (Zero-FN).
        let new_swapped = vec![
            "v9->field_10 = CFSTR(\"alpha\");".to_owned(),
            "use_alpha(v9->field_10);".to_owned(),
            "v9->field_18 = CFSTR(\"beta\");".to_owned(),
            "use_beta(v9->field_18);".to_owned(),
            "use_pair(v9->field_18, v9->field_10);".to_owned(),
        ];
        let edits_swapped = compute_skeleton_edits(&old_lines, &new_swapped);
        assert!(
            edits_swapped.contains(&Edit::Removed(4)),
            "{edits_swapped:?}"
        );
        assert!(edits_swapped.contains(&Edit::Added(4)), "{edits_swapped:?}");
    }
}
