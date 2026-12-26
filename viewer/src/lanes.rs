//! The run as lanes on a time axis: one lane per branch, hanging where it forked off.

use crate::model::{Model, Request};
use crate::ui::cut;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sort {
    /// Wrote an answer, most of the prompt from cache.
    Cached,
    /// Wrote an answer, most of the prompt computed again.
    Fresh,
    /// Put a shared context into the cache.
    Warm,
    Failed,
    Running,
}

pub fn sort_of(r: &Request) -> Sort {
    match r {
        r if r.error.is_some() => Sort::Failed,
        r if r.to.is_none() => Sort::Running,
        r if r.warm() => Sort::Warm,
        r if r.usage.as_ref().and_then(|u| u.hit()).is_some_and(|h| h < 0.5) => Sort::Fresh,
        _ => Sort::Cached,
    }
}

#[derive(Debug)]
pub struct Lane {
    /// What sets this branch apart from the ones forked with it.
    pub label: String,
    pub depth: usize,
    /// The lane it forked from. The first lane has none.
    pub parent: Option<usize>,
    pub requests: Vec<usize>,
    /// When its group was sent off.
    pub forked: f64,
}

/// Lanes in reading order: every fork stands below the lane it came from.
pub fn lanes(m: &Model) -> Vec<Lane> {
    let mut next: HashMap<Option<usize>, Vec<usize>> = HashMap::new();
    for r in 0..m.requests.len() {
        next.entry(m.origin(r)).or_default().push(r);
    }
    let mut todo = vec![Lane { label: "trunk".into(), depth: 0, parent: None, requests: vec![], forked: m.start }];
    let mut out = vec![];
    while let Some(mut lane) = todo.pop() {
        let mut from = lane.requests.last().copied();
        while let Some(all) = next.get(&from) {
            let (warm, gens): (Vec<usize>, Vec<usize>) = all.iter().partition(|&&r| m.requests[r].warm());
            lane.requests.extend(warm);
            let forked = gens.iter().map(|&r| m.requests[r].from).fold(f64::INFINITY, f64::min);
            let mut branches = tries(m, gens);
            match branches.len() {
                0 => break,
                1 => {
                    from = branches[0].last().copied();
                    lane.requests.append(&mut branches[0]);
                }
                _ => {
                    let labels = labels(m, &branches);
                    for (requests, label) in branches.into_iter().zip(labels).rev() {
                        todo.push(Lane { label, depth: lane.depth + 1, parent: Some(out.len()), requests, forked });
                    }
                    break;
                }
            }
        }
        lane.requests.sort_by(|&a, &b| m.requests[a].from.total_cmp(&m.requests[b].from));
        out.push(lane);
    }
    out
}

/// One entry per branch. A request that failed and was sent again stays one branch.
fn tries(m: &Model, gens: Vec<usize>) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = vec![];
    let mut failed: HashMap<usize, Vec<usize>> = HashMap::new();
    for r in gens {
        let q = &m.requests[r];
        let again = q.node.and_then(|n| failed.get_mut(&n)).and_then(|pending| {
            let i = pending.iter().position(|&i| m.requests[*out[i].last().unwrap()].to.is_some_and(|t| t <= q.from))?;
            Some(pending.swap_remove(i))
        });
        let i = again.unwrap_or_else(|| {
            out.push(vec![]);
            out.len() - 1
        });
        out[i].push(r);
        if let Some(n) = q.node.filter(|_| q.error.is_some()) {
            failed.entry(n).or_default().push(i);
        }
    }
    out
}

/// The words in which branches of one fork differ.
fn labels(m: &Model, branches: &[Vec<usize>]) -> Vec<String> {
    let paths: Vec<Vec<usize>> = branches.iter().map(|b| m.requests[b[0]].node.map(|n| m.path(n)).unwrap_or_default()).collect();
    let mut out = vec![String::new(); branches.len()];
    // Branches can part again before they ask anything: a name has up to three parts.
    let mut todo = vec![((0..branches.len()).collect::<Vec<_>>(), 0)];
    while let Some((group, level)) = todo.pop() {
        let first = &paths[group[0]];
        let same = |d: usize| first.get(d).is_some() && group.iter().all(|&i| paths[i].get(d) == first.get(d));
        let shared = (0..).take_while(|&d| same(d)).count();
        let texts: Vec<String> = group
            .iter()
            .map(|&i| match paths[i].get(shared) {
                Some(&n) => one_line(&m.nodes[n].text),
                // The same context, asked several times: only the answers differ.
                None => branches[i].iter().find_map(|&r| m.requests[r].child).map(|c| one_line(&m.nodes[c].text)).unwrap_or_default(),
            })
            .collect();
        let start = shared_words(&texts);
        let rests: Vec<String> = texts.iter().map(|t| t[start..].split(' ').rev().collect::<Vec<_>>().join(" ")).collect();
        let end = shared_words(&rests);
        let mut below: HashMap<usize, Vec<usize>> = HashMap::new();
        for (&i, t) in group.iter().zip(&texts) {
            let own = t[start..t.len().saturating_sub(end).max(start)].trim().trim_end_matches([',', ';', ':']);
            let own = if own.is_empty() { format!("#{}", m.requests[branches[i][0]].rid) } else { own.to_string() };
            // The first parts are cut short, so that the last one stays in sight.
            out[i] = if level == 0 { own } else { format!("{} · {own}", cut(&out[i], 12 * level)) };
            if let Some(&n) = paths[i].get(shared) {
                below.entry(n).or_default().push(i);
            }
        }
        if level < 2 {
            todo.extend(below.into_values().filter(|g| g.len() > 1).map(|g| (g, level + 1)));
        }
    }
    let mut times: HashMap<String, usize> = HashMap::new();
    for label in &out {
        *times.entry(label.clone()).or_default() += 1;
    }
    for (label, b) in out.iter_mut().zip(branches) {
        if times[label.as_str()] > 1 {
            *label = format!("#{} {label}", m.requests[b[0]].rid);
        }
    }
    out
}

/// Length of the words with which all texts begin.
pub fn shared_words(texts: &[String]) -> usize {
    let Some(first) = texts.first().filter(|_| texts.len() > 1) else {
        return 0;
    };
    let same = texts.iter().fold(first.len(), |n, t| first.bytes().zip(t.bytes()).take(n).take_while(|(a, b)| a == b).count());
    first.as_bytes()[..same].iter().rposition(|&b| b == b' ').map_or(0, |i| i + 1)
}

pub fn one_line(s: &str) -> String {
    let mut out = String::new();
    for w in s.split_whitespace() {
        if out.len() > 400 {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.extend(w.chars().filter(|c| !c.is_control()));
    }
    out
}

/// Time to place on the axis. Long stretches in which nothing ran are cut short.
#[derive(Debug)]
pub struct Axis {
    /// (moment, place) at every bend, places from 0 to 1.
    bends: Vec<(f64, f64)>,
    /// The middle of each stretch that was cut short.
    pub cuts: Vec<f64>,
}

impl Axis {
    pub fn new(m: &Model, now: f64) -> Axis {
        let mut busy: Vec<(f64, f64)> = m.requests.iter().map(|r| (r.from, r.to.unwrap_or(now).max(r.from))).collect();
        busy.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut merged: Vec<(f64, f64)> = vec![];
        for (a, b) in busy {
            match merged.last_mut() {
                Some(l) if a <= l.1 => l.1 = l.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        let work: f64 = merged.iter().map(|(a, b)| b - a).sum();
        let most = (work * 0.06).max(1.0);
        let end = merged.last().map_or(m.last, |l| l.1.max(m.last));
        merged.push((end, end));
        let (mut bends, mut cuts, mut place, mut t) = (vec![(m.start, 0.0)], vec![], 0.0, m.start);
        for (a, b) in merged {
            if a - t > most {
                cuts.push((a + t) / 2.0);
            }
            place += (a - t).clamp(0.0, most);
            bends.push((a, place));
            place += b - a;
            bends.push((b, place));
            t = b;
        }
        let all = if place > 0.0 { place } else { 1.0 };
        bends.iter_mut().for_each(|b| b.1 /= all);
        Axis { bends, cuts }
    }

    pub fn place(&self, t: f64) -> f64 {
        self.between(t, |(t, x)| (t, x))
    }

    pub fn moment(&self, x: f64) -> f64 {
        self.between(x, |(t, x)| (x, t))
    }

    fn between(&self, a: f64, pair: impl Fn((f64, f64)) -> (f64, f64)) -> f64 {
        let i = self.bends.partition_point(|&p| pair(p).0 < a);
        if i == self.bends.len() {
            return pair(self.bends[i - 1]).1;
        }
        let (x, y) = pair(self.bends[i]);
        if i == 0 {
            return y;
        }
        let (x0, y0) = pair(self.bends[i - 1]);
        y0 + (y - y0) * ((a - x0) / (x - x0))
    }
}
