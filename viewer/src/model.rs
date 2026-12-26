//! A swarmrib event stream folded into nodes and requests.
//!
//! The stream is append-only JSONL (`swarmrib/events.py`). It is folded from the start each time:
//! a replay is the same fold, stopped at an earlier moment.

use serde::Deserialize;
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
}

impl Usage {
    /// Share of the prompt that came from cache.
    pub fn hit(&self) -> Option<f64> {
        (self.prompt_tokens > 0).then(|| self.cached_tokens as f64 / self.prompt_tokens as f64)
    }
}

#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct Event {
    pub ev: String,
    pub t: f64,
    pub backend: Option<String>,
    pub model: Option<String>,
    pub id: Option<String>,
    pub parent: Option<String>,
    pub role: String,
    pub partial: bool,
    pub chars: usize,
    pub text: Rc<str>,
    pub rid: u64,
    pub kind: String,
    pub node: Option<String>,
    pub child: Option<String>,
    pub usage: Option<Usage>,
    pub error: Option<String>,
    pub score: Option<f64>,
    pub ids: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct Node {
    pub parent: Option<usize>,
    pub role: String,
    pub partial: bool,
    pub chars: usize,
    pub text: Rc<str>,
    pub children: Vec<usize>,
    pub alive: bool,
    pub score: Option<f64>,
    /// The request that wrote this node.
    pub made_by: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub rid: u64,
    pub kind: String,
    pub node: Option<usize>,
    pub from: f64,
    pub to: Option<f64>,
    pub child: Option<usize>,
    pub usage: Option<Usage>,
    pub error: Option<String>,
}

impl Request {
    pub fn warm(&self) -> bool {
        matches!(self.kind.as_str(), "warm" | "keepalive")
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Split {
    Reused,
    Partly,
    Fresh,
}

#[derive(Default, Debug)]
pub struct Model {
    pub backend: String,
    pub model: String,
    pub start: f64,
    pub last: f64,
    pub nodes: Vec<Node>,
    pub requests: Vec<Request>,
}

impl Model {
    /// Folds the newest run in `events`, up to the moment `until`.
    pub fn fold(events: &[Event], until: f64) -> Model {
        let first = events.iter().rposition(|e| e.ev == "run").unwrap_or(0);
        let run = &events[first..];
        let mut m = Model { start: run.first().map_or(0.0, |e| e.t), ..Default::default() };
        m.last = m.start;
        let shown = || run.iter().filter(|e| e.t <= until);

        // Threads write the stream, so a node can arrive after its child or its request.
        let mut at: HashMap<&str, usize> = HashMap::new();
        let mut parents = vec![];
        for e in shown().filter(|e| e.ev == "node") {
            let Some(id) = e.id.as_deref() else { continue };
            let std::collections::hash_map::Entry::Vacant(entry) = at.entry(id) else { continue };
            entry.insert(m.nodes.len());
            parents.push(e.parent.as_deref());
            m.nodes.push(Node {
                parent: None,
                role: e.role.clone(),
                partial: e.partial,
                chars: if e.chars == 0 { e.text.chars().count() } else { e.chars },
                text: e.text.clone(),
                children: vec![],
                alive: true,
                score: None,
                made_by: None,
            });
        }
        for (i, parent) in parents.into_iter().enumerate() {
            let Some(&p) = parent.and_then(|id| at.get(id)) else {
                continue;
            };
            if i != p {
                m.nodes[i].parent = Some(p);
                m.nodes[p].children.push(i);
            }
        }

        let mut open: HashMap<u64, usize> = HashMap::new();
        let find = |id: &Option<String>| id.as_deref().and_then(|id| at.get(id).copied());
        for e in shown() {
            m.last = m.last.max(e.t);
            match e.ev.as_str() {
                "run" => {
                    m.backend = e.backend.clone().unwrap_or_default();
                    m.model = e.model.clone().unwrap_or_default();
                }
                "req_start" | "req_end" => {
                    let i = *open.entry(e.rid).or_insert_with(|| {
                        m.requests.push(Request {
                            rid: e.rid,
                            kind: e.kind.clone(),
                            node: find(&e.node),
                            from: e.t,
                            to: None,
                            child: None,
                            usage: None,
                            error: None,
                        });
                        m.requests.len() - 1
                    });
                    if e.ev == "req_end" && m.requests[i].to.is_none() {
                        let r = &mut m.requests[i];
                        r.to = Some(e.t.max(r.from));
                        r.child = find(&e.child);
                        r.usage = e.usage.clone();
                        r.error = e.error.clone();
                        if let Some(c) = r.child.filter(|_| !r.warm() && r.error.is_none()) {
                            m.nodes[c].made_by = Some(i);
                        }
                    }
                }
                "score" => {
                    if let Some(i) = find(&e.id) {
                        m.nodes[i].score = e.score;
                    }
                }
                "gc" => e.ids.iter().filter_map(|id| at.get(id.as_str())).for_each(|&i| m.nodes[i].alive = false),
                "revive" => {
                    if let Some(i) = find(&e.id) {
                        m.nodes[i].alive = true;
                    }
                }
                _ => {}
            }
        }
        m
    }

    /// The nodes from the root down to `node`: the context a request at `node` sends.
    pub fn path(&self, node: usize) -> Vec<usize> {
        let mut out = vec![node];
        while let Some(p) = self.nodes[*out.last().unwrap()].parent {
            if out.len() > self.nodes.len() {
                break; // a damaged file can hold a circle
            }
            out.push(p);
        }
        out.reverse();
        out
    }

    /// The request whose answer this request goes on from.
    pub fn origin(&self, r: usize) -> Option<usize> {
        let mut node = self.requests[r].node?;
        // A later request may have produced the same interned answer. Only an
        // earlier writer can be the parent, even in a damaged or cyclic log.
        for _ in 0..self.nodes.len() {
            if let Some(q) = self.writer(node, r) {
                return Some(q);
            }
            node = self.nodes[node].parent?;
        }
        None
    }

    /// The request that wrote a node. A cut-off copy of an answer (a rewind) counts as that answer.
    fn writer(&self, i: usize, before: usize) -> Option<usize> {
        let n = &self.nodes[i];
        if n.made_by.is_some() || !n.partial {
            let q = n.made_by?;
            return if q < before {
                Some(q)
            } else {
                self.requests[..before].iter().rposition(|r| r.child == Some(i) && !r.warm() && r.error.is_none())
            };
        }
        let whole = |s: &Node| s.made_by.is_some() && !n.text.is_empty() && s.text.starts_with(n.text.as_ref());
        let siblings = &self.nodes[n.parent?].children;
        siblings.iter().filter(|&&s| s != i && whole(&self.nodes[s])).find_map(|&s| self.writer(s, before))
    }

    /// Which part of the context came from cache. Servers report a token count only, so this
    /// spreads it over the context by characters: an estimate.
    pub fn split(&self, r: usize) -> Vec<(usize, Split)> {
        let r = &self.requests[r];
        let (Some(node), Some(u)) = (r.node, &r.usage) else {
            return vec![];
        };
        if u.prompt_tokens == 0 {
            return vec![];
        }
        let path = self.path(node);
        let total: u128 = path.iter().map(|&i| self.nodes[i].chars as u128).sum();
        let (prompt, edge) = (u.prompt_tokens as u128, (u.cached_tokens as u128).saturating_mul(total));
        let mut pos = 0u128;
        path.into_iter()
            .map(|i| {
                let end = pos + self.nodes[i].chars as u128;
                let s = if edge > 0 && end.saturating_mul(prompt) <= edge {
                    Split::Reused
                } else if pos.saturating_mul(prompt) < edge {
                    Split::Partly
                } else {
                    Split::Fresh
                };
                pos = end;
                (i, s)
            })
            .collect()
    }

    /// The live nodes with the best score, the one written first in front.
    pub fn best(&self) -> Vec<usize> {
        let score = |i: usize| self.nodes[i].score.filter(|s| self.nodes[i].alive && s.is_finite());
        let Some(top) = (0..self.nodes.len()).filter_map(score).reduce(f64::max) else {
            return vec![];
        };
        (0..self.nodes.len()).filter(|&i| score(i) == Some(top)).collect()
    }
}

/// Complete lines of a growing file; the unfinished rest stays in `rest`.
pub fn read_events(bytes: &[u8], rest: &mut Vec<u8>) -> Vec<Event> {
    rest.extend_from_slice(bytes);
    let Some(end) = rest.iter().rposition(|&b| b == b'\n') else {
        return vec![];
    };
    let events = rest[..=end]
        .split(|&b| b == b'\n')
        .filter_map(|l| serde_json::from_slice::<Event>(l).ok())
        .filter(|e| e.t.abs() <= u64::MAX as f64)
        .collect();
    rest.drain(..=end);
    events
}
