//! Line-level Myers / Hirschberg diffing and unified hunk formatting.

use serde_json::{Value, json};

/// Pseudocode lines compared on each side.
pub(crate) const MAX_DIFF_LINES: usize = 12_000;
/// Fast quadratic-trace Myers threshold; larger edit distances use Hirschberg
/// linear-space divide-and-conquer so large functions are never dropped.
const FAST_MYERS_LIMIT: usize = 512;
const CONTEXT_LINES: usize = 3;

/// One line of a hunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Edit {
    Same(usize, usize),
    Removed(usize),
    Added(usize),
}

/// Fast quadratic-trace Myers bounded to [`FAST_MYERS_LIMIT`].
fn line_diff_bounded(old: &[String], new: &[String], limit: usize) -> Option<Vec<Edit>> {
    let (n, m) = (old.len() as isize, new.len() as isize);
    let max = (n + m) as usize;
    let limit = max.min(limit);
    let offset = limit as isize + 1;
    let mut v = vec![0_isize; 2 * limit + 3];
    let mut trace: Vec<Vec<isize>> = Vec::new();
    let mut found = None;
    for d in 0..=limit as isize {
        trace.push(v[(offset - d - 1) as usize..=(offset + d + 1) as usize].to_vec());
        let mut k = -d;
        while k <= d {
            let index = (k + offset) as usize;
            let mut x = if k == -d || (k != d && v[index - 1] < v[index + 1]) {
                v[index + 1]
            } else {
                v[index - 1] + 1
            };
            let mut y = x - k;
            while x < n && y < m && old[x as usize] == new[y as usize] {
                x += 1;
                y += 1;
            }
            v[index] = x;
            if x >= n && y >= m {
                found = Some(d);
                break;
            }
            k += 2;
        }
        if found.is_some() {
            break;
        }
    }
    let distance = found?;
    let mut edits = Vec::new();
    let (mut x, mut y) = (n, m);
    for d in (1..=distance).rev() {
        let v = &trace[d as usize];
        let k = x - y;
        let index = |k: isize| (k + d + 1) as usize;
        let previous_k = if k == -d || (k != d && v[index(k - 1)] < v[index(k + 1)]) {
            k + 1
        } else {
            k - 1
        };
        let previous_x = v[index(previous_k)];
        let previous_y = previous_x - previous_k;
        while x > previous_x && y > previous_y {
            x -= 1;
            y -= 1;
            edits.push(Edit::Same(x as usize, y as usize));
        }
        if x == previous_x {
            y -= 1;
            edits.push(Edit::Added(y as usize));
        } else {
            x -= 1;
            edits.push(Edit::Removed(x as usize));
        }
    }
    while x > 0 && y > 0 {
        x -= 1;
        y -= 1;
        edits.push(Edit::Same(x as usize, y as usize));
    }
    edits.reverse();
    Some(edits)
}

/// Linear-space Myers middle-snake search on non-empty, prefix/suffix-trimmed slices.
fn find_middle_snake(
    old: &[String],
    new: &[String],
    vf: &mut Vec<isize>,
    vb: &mut Vec<isize>,
) -> (usize, usize, usize, usize) {
    let nu = old.len();
    let mu = new.len();
    let n = nu as isize;
    let m = mu as isize;
    let delta = n - m;
    let max_d = (nu + mu).div_ceil(2);
    let offset = max_d as isize + 1;
    let needed = 2 * max_d + 3;
    if vf.len() < needed {
        vf.resize(needed, 0);
    }
    if vb.len() < needed {
        vb.resize(needed, 0);
    }
    vf[offset as usize] = 0;
    vb[offset as usize] = 0;
    for d in 1..=max_d as isize {
        let mut k = -d;
        while k <= d {
            let idx = (k + offset) as usize;
            let mut x = if k == -d || (k != d && vf[idx - 1] < vf[idx + 1]) {
                vf[idx + 1]
            } else {
                vf[idx - 1] + 1
            };
            let xs = x;
            let ys = xs - k;
            while x >= 0
                && (x - k) >= 0
                && x < n
                && (x - k) < m
                && old[x as usize] == new[(x - k) as usize]
            {
                x += 1;
            }
            vf[idx] = x;
            let y = x - k;
            if delta & 1 != 0
                && xs >= 0
                && ys >= 0
                && x <= n
                && y <= m
                && (xs + ys) < (n + m)
            {
                let c = delta - k;
                if -(d - 1) <= c && c <= (d - 1) {
                    let rx = vb[(c + offset) as usize];
                    if x + rx >= n {
                        return (xs as usize, ys as usize, x as usize, y as usize);
                    }
                }
            }
            k += 2;
        }
        let mut c = -d;
        while c <= d {
            let idx = (c + offset) as usize;
            let mut rx = if c == -d || (c != d && vb[idx - 1] < vb[idx + 1]) {
                vb[idx + 1]
            } else {
                vb[idx - 1] + 1
            };
            let rxs = rx;
            let rys = rxs - c;
            while rx >= 0
                && (rx - c) >= 0
                && rx < n
                && (rx - c) < m
                && old[nu - 1 - rx as usize] == new[mu - 1 - (rx - c) as usize]
            {
                rx += 1;
            }
            vb[idx] = rx;
            let ry = rx - c;
            if delta & 1 == 0
                && rxs >= 0
                && rys >= 0
                && rx <= n
                && ry <= m
                && (rxs + rys) < (n + m)
            {
                let k = delta - c;
                if -d <= k && k <= d {
                    let fx = vf[(k + offset) as usize];
                    if fx + rx >= n {
                        return (
                            (n - rx) as usize,
                            (m - ry) as usize,
                            (n - rxs) as usize,
                            (m - rys) as usize,
                        );
                    }
                }
            }
            c += 2;
        }
    }
    (nu / 2, mu / 2, nu / 2, mu / 2)
}

fn myers_hirschberg(
    old: &[String],
    new: &[String],
    o_base: usize,
    n_base: usize,
    vf: &mut Vec<isize>,
    vb: &mut Vec<isize>,
    out: &mut Vec<Edit>,
) {
    let pref = old.iter().zip(new).take_while(|(a, b)| a == b).count();
    for i in 0..pref {
        out.push(Edit::Same(o_base + i, n_base + i));
    }
    let old_rem = &old[pref..];
    let new_rem = &new[pref..];
    let o_off = o_base + pref;
    let n_off = n_base + pref;
    let suff = old_rem
        .iter()
        .rev()
        .zip(new_rem.iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let mid_old = &old_rem[..old_rem.len() - suff];
    let mid_new = &new_rem[..new_rem.len() - suff];
    if mid_old.is_empty() {
        for j in 0..mid_new.len() {
            out.push(Edit::Added(n_off + j));
        }
    } else if mid_new.is_empty() {
        for i in 0..mid_old.len() {
            out.push(Edit::Removed(o_off + i));
        }
    } else {
        let (x, y, u, v) = find_middle_snake(mid_old, mid_new, vf, vb);
        myers_hirschberg(&mid_old[..x], &mid_new[..y], o_off, n_off, vf, vb, out);
        for d in 0..(u - x) {
            out.push(Edit::Same(o_off + x + d, n_off + y + d));
        }
        myers_hirschberg(
            &mid_old[u..],
            &mid_new[v..],
            o_off + u,
            n_off + v,
            vf,
            vb,
            out,
        );
    }
    let o_suff = o_off + mid_old.len();
    let n_suff = n_off + mid_new.len();
    for k in 0..suff {
        out.push(Edit::Same(o_suff + k, n_suff + k));
    }
}

/// Exact minimal Myers diff of two line lists, switching cleanly to linear-space
/// Hirschberg divide-and-conquer beyond [`FAST_MYERS_LIMIT`].
pub(crate) fn line_diff(old: &[String], new: &[String]) -> Option<Vec<Edit>> {
    if let Some(edits) = line_diff_bounded(old, new, FAST_MYERS_LIMIT) {
        return Some(edits);
    }
    let mut edits = Vec::with_capacity(old.len() + new.len());
    let mut vf = Vec::new();
    let mut vb = Vec::new();
    myers_hirschberg(old, new, 0, 0, &mut vf, &mut vb, &mut edits);
    Some(edits)
}

pub(crate) fn hunk_ranges(edits: &[Edit]) -> Vec<std::ops::Range<usize>> {
    let mut keep = vec![false; edits.len()];
    for (at, edit) in edits.iter().enumerate() {
        if !matches!(edit, Edit::Same(..)) {
            let low = at.saturating_sub(CONTEXT_LINES);
            let high = (at + CONTEXT_LINES + 1).min(edits.len());
            keep[low..high].iter_mut().for_each(|slot| *slot = true);
        }
    }
    let mut ranges = Vec::new();
    let mut at = 0;
    while at < edits.len() {
        if !keep[at] {
            at += 1;
            continue;
        }
        let end = (at..edits.len()).find(|i| !keep[*i]).unwrap_or(edits.len());
        ranges.push(at..end);
        at = end;
    }
    ranges
}

/// Hunk lines: every changed line with up to three equal lines around it,
/// and a `@@` header line per hunk.
pub(crate) fn hunk_lines(edits: &[Edit], old: &[String], new: &[String]) -> Vec<Value> {
    let mut lines = Vec::new();
    for range in hunk_ranges(edits) {
        let first_old = edits[range.clone()].iter().find_map(|edit| match edit {
            Edit::Same(o, _) | Edit::Removed(o) => Some(*o),
            Edit::Added(_) => None,
        });
        let first_new = edits[range.clone()].iter().find_map(|edit| match edit {
            Edit::Same(_, n) | Edit::Added(n) => Some(*n),
            Edit::Removed(_) => None,
        });
        lines.push(json!({
            "kind": "hunk",
            "old_line": first_old.map(|line| line + 1),
            "new_line": first_new.map(|line| line + 1),
        }));
        for edit in &edits[range] {
            lines.push(match edit {
                Edit::Same(o, _) => json!({"kind": " ", "text": old[*o]}),
                Edit::Removed(o) => json!({"kind": "-", "text": old[*o]}),
                Edit::Added(n) => json!({"kind": "+", "text": new[*n]}),
            });
        }
    }
    lines
}

/// Format a standard unified diff (`--- old/...`, `+++ new/...`, `@@ ... @@`)
/// from precomputed line edits.
pub(crate) fn format_unified_diff(
    old_label: &str,
    new_label: &str,
    old_lines: &[String],
    new_lines: &[String],
    edits: &[Edit],
) -> String {
    use std::fmt::Write as _;

    let ranges = hunk_ranges(edits);
    if ranges.is_empty() {
        return String::new();
    }
    let mut out = format!("--- old/{old_label}\n+++ new/{new_label}\n");
    for range in ranges {
        let hunk = &edits[range];
        let old_count = hunk
            .iter()
            .filter(|e| matches!(e, Edit::Same(..) | Edit::Removed(_)))
            .count();
        let new_count = hunk
            .iter()
            .filter(|e| matches!(e, Edit::Same(..) | Edit::Added(_)))
            .count();
        let old_start = hunk
            .iter()
            .find_map(|e| match e {
                Edit::Same(o, _) | Edit::Removed(o) => Some(*o + 1),
                Edit::Added(_) => None,
            })
            .unwrap_or(1);
        let new_start = hunk
            .iter()
            .find_map(|e| match e {
                Edit::Same(_, n) | Edit::Added(n) => Some(*n + 1),
                Edit::Removed(_) => None,
            })
            .unwrap_or(1);
        let _ = writeln!(
            out,
            "@@ -{old_start},{old_count} +{new_start},{new_count} @@"
        );
        for edit in hunk {
            match edit {
                Edit::Same(_, n) => {
                    let _ = writeln!(out, " {}", new_lines[*n]);
                }
                Edit::Removed(o) => {
                    let _ = writeln!(out, "-{}", old_lines[*o]);
                }
                Edit::Added(n) => {
                    let _ = writeln!(out, "+{}", new_lines[*n]);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(text: &str) -> Vec<String> {
        text.split(' ').map(str::to_owned).collect()
    }

    fn apply(edits: &[Edit], old: &[String], new: &[String]) -> (Vec<String>, Vec<String>) {
        let mut left = Vec::new();
        let mut right = Vec::new();
        for edit in edits {
            match edit {
                Edit::Same(o, n) => {
                    assert_eq!(old[*o], new[*n]);
                    left.push(old[*o].clone());
                    right.push(new[*n].clone());
                }
                Edit::Removed(o) => left.push(old[*o].clone()),
                Edit::Added(n) => right.push(new[*n].clone()),
            }
        }
        (left, right)
    }

    #[test]
    fn line_diff_reproduces_both_sides_with_minimal_edits() {
        for (a, b, distance) in [
            ("a b c a b b a", "c b a b a c", 5),
            ("x", "x", 0),
            ("a b", "c d", 4),
            ("a b c d", "a c d e", 2),
        ] {
            let (old, new) = (lines(a), lines(b));
            let edits = line_diff(&old, &new).unwrap();
            let (left, right) = apply(&edits, &old, &new);
            assert_eq!(left, old);
            assert_eq!(right, new);
            let changes = edits
                .iter()
                .filter(|e| !matches!(e, Edit::Same(..)))
                .count();
            assert_eq!(changes, distance, "{a} -> {b}");
        }
        let empty: Vec<String> = Vec::new();
        assert_eq!(line_diff(&empty, &empty).unwrap(), Vec::new());
        assert_eq!(
            line_diff(&empty, &lines("a")).unwrap(),
            vec![Edit::Added(0)]
        );
    }

    #[test]
    fn hunks_keep_three_lines_of_context() {
        let old: Vec<String> = (0..20).map(|i| i.to_string()).collect();
        let mut new = old.clone();
        new[10] = "ten".to_owned();
        let edits = line_diff(&old, &new).unwrap();
        let hunks = hunk_lines(&edits, &old, &new);
        // One header, three before, removed and added, three after.
        assert_eq!(hunks.len(), 1 + 3 + 2 + 3);
        assert_eq!(hunks[0]["old_line"], 8);
        assert_eq!(hunks[4]["kind"], "-");
        assert_eq!(hunks[5]["text"], "ten");

        let unified = format_unified_diff("fn_old", "fn_new", &old, &new, &edits);
        assert!(unified.starts_with("--- old/fn_old\n+++ new/fn_new\n@@ -8,7 +8,7 @@\n"));
        assert!(unified.contains("\n-10\n+ten\n"));
        assert_eq!(format_unified_diff("a", "b", &old, &old, &[]), "");
    }

    #[test]
    fn hirschberg_line_diff_handles_large_edit_distance() {
        let mut old: Vec<String> = (0..1800).map(|i| format!("line_{i}")).collect();
        let mut new: Vec<String> = (0..1800)
            .map(|i| {
                if i % 3 == 0 {
                    format!("changed_{i}")
                } else {
                    format!("line_{i}")
                }
            })
            .collect();
        old.splice(400..400, (0..650).map(|i| format!("old_only_{i}")));
        new.splice(1100..1100, (0..650).map(|i| format!("new_only_{i}")));

        let edits = line_diff(&old, &new).expect("Hirschberg never drops large edit distance");
        let (left, right) = apply(&edits, &old, &new);
        assert_eq!(left, old);
        assert_eq!(right, new);
        let changes = edits
            .iter()
            .filter(|e| !matches!(e, Edit::Same(..)))
            .count();
        assert!(
            changes > 2000 && changes <= 2500,
            "unexpected distance: {changes}"
        );

        // Asymmetric short slices with no common prefix/suffix (edge cases for middle snake)
        for (a, b) in [
            ("Z", "X Y"),
            ("A B", "C"),
            ("A M W", "X M Y"),
            ("P Q R", "S T U V"),
        ] {
            let (oa, nb) = (lines(a), lines(b));
            let mut out = Vec::new();
            let (mut vf, mut vb) = (Vec::new(), Vec::new());
            myers_hirschberg(&oa, &nb, 0, 0, &mut vf, &mut vb, &mut out);
            let (l, r) = apply(&out, &oa, &nb);
            assert_eq!(l, oa, "{a} -> {b}");
            assert_eq!(r, nb, "{a} -> {b}");
        }
    }
}
