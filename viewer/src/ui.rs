//! What the viewer shows, and how keys and the mouse move through it.

use crate::lanes::{lanes, one_line, shared_words, sort_of, Axis, Lane, Sort};
use crate::model::{Event, Model, Node, Split};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Clear, Paragraph, Wrap};
use ratatui::Frame;
use std::collections::HashMap;
use std::ops::Range;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

const BG: Color = Color::Rgb(16, 16, 20);
const TEXT: Color = Color::Rgb(226, 224, 218);
const SOFT: Color = Color::Rgb(142, 140, 136);
const FAINT: Color = Color::Rgb(84, 83, 86);
const LINE: Color = Color::Rgb(58, 58, 64);
const TRUNK: Color = Color::Rgb(40, 40, 46);
const PICK: Color = Color::Rgb(44, 48, 62);
const GOLD: Color = Color::Rgb(255, 214, 102);
const SPIN: [&str; 8] = ["⣾", "⣽", "⣻", "⢿", "⡿", "⣟", "⣯", "⣷"];
/// A replay takes this long, whatever the run took.
const REPLAY: f64 = 14.0;
/// Requests of a file nobody writes to any more never got an end.
const SILENT: f64 = 900.0;

fn color(s: Sort) -> Color {
    match s {
        Sort::Cached => Color::Rgb(124, 198, 107),
        Sort::Fresh => Color::Rgb(240, 172, 72),
        Sort::Warm => Color::Rgb(146, 122, 238),
        Sort::Failed => Color::Rgb(239, 77, 77),
        Sort::Running => Color::Rgb(122, 178, 255),
    }
}

fn name(s: Sort) -> &'static str {
    match s {
        Sort::Cached => "from cache",
        Sort::Fresh => "computed again",
        Sort::Warm => "warming",
        Sort::Failed => "failed",
        Sort::Running => "running",
    }
}

fn mix(a: Color, b: Color, share: f64) -> Color {
    let (Color::Rgb(r, g, bl), Color::Rgb(x, y, z)) = (a, b) else {
        return a;
    };
    let f = |a: u8, b: u8| (a as f64 + (b as f64 - a as f64) * share).round() as u8;
    Color::Rgb(f(r, x), f(g, y), f(bl, z))
}

/// A lane as cells: the request and its sort in each, and the cells between the first and the last bar.
type Row = (Vec<Option<(usize, Sort)>>, Option<(usize, usize)>);

#[derive(Default, Clone, Copy, PartialEq, Debug)]
pub struct Pick {
    pub request: Option<usize>,
    pub node: Option<usize>,
}

pub struct App {
    pub file: String,
    events: Vec<Event>,
    /// The whole run: it fixes the places of lanes and bars.
    full: Model,
    lanes: Vec<Lane>,
    /// The run as far as a replay has come.
    part: Option<Model>,
    at: Option<f64>,
    playing: bool,
    pub pick: Pick,
    follow: bool,
    hide: bool,
    scroll: u16,
    mouse: Option<(u16, u16)>,
    lane_rows: Vec<Row>,
    per_row: usize,
    strip: Rect,
    tree_rows: Vec<(u16, usize)>,
    tree: Rect,
    axis: Axis,
    /// Seconds since the program started, for things that move.
    pub beat: f64,
}

impl App {
    pub fn new(file: String) -> App {
        let full = Model::default();
        App {
            file,
            events: vec![],
            axis: Axis::new(&full, 0.0),
            full,
            lanes: vec![],
            part: None,
            at: None,
            playing: false,
            pick: Pick::default(),
            follow: true,
            hide: false,
            scroll: 0,
            mouse: None,
            lane_rows: vec![],
            per_row: 1,
            strip: Rect::ZERO,
            tree_rows: vec![],
            tree: Rect::ZERO,
            beat: 0.0,
        }
    }

    pub fn feed(&mut self, mut new: Vec<Event>) {
        if new.is_empty() {
            return;
        }
        if let Some(first) = new.iter().rposition(|e| e.ev == "run") {
            self.clear();
            new.drain(..first);
        }
        // Keep every replay a prefix of the full run: its request and node
        // indices must still match the lanes if the clock went backwards.
        let mut last = self.events.last().map_or(new[0].t, |e| e.t);
        for e in &mut new {
            last = last.max(e.t);
            e.t = last;
        }
        self.events.extend(new);
        self.full = Model::fold(&self.events, f64::INFINITY);
        self.lanes = lanes(&self.full);
        self.follow_newest();
    }

    pub fn clear(&mut self) {
        *self = App { beat: self.beat, ..App::new(std::mem::take(&mut self.file)) };
    }

    fn m(&self) -> &Model {
        self.part.as_ref().unwrap_or(&self.full)
    }

    fn follow_newest(&mut self) {
        if self.follow {
            if let Some(r) = self.m().requests.len().checked_sub(1) {
                self.pick_request(r);
            }
        }
    }

    fn live(&self, now: f64) -> bool {
        self.at.is_none() && now - self.full.last < SILENT && self.full.requests.iter().any(|r| r.to.is_none())
    }

    /// An open request still runs. In a file nobody writes to any more it never ended.
    fn runs(&self, now: f64) -> bool {
        self.at.is_some() || self.live(now)
    }

    /// The moment up to which bars are drawn.
    fn until(&self, now: f64) -> f64 {
        self.at.unwrap_or(if self.live(now) { now.max(self.full.last) } else { self.full.last })
    }

    pub fn moving(&self, now: f64) -> bool {
        self.playing || self.live(now)
    }

    pub fn show_at(&mut self, seconds: f64) {
        self.at = Some(self.full.start + seconds);
        self.refold();
    }

    pub fn replay(&mut self) {
        self.playing = true;
        self.axis = Axis::new(&self.full, self.full.last);
        self.follow = true;
        self.at = Some(self.full.start);
        self.refold();
    }

    fn stop_replay(&mut self) {
        (self.at, self.part, self.playing) = (None, None, false);
    }

    fn refold(&mut self) {
        self.strip = Rect::ZERO;
        self.tree = Rect::ZERO;
        self.part = self.at.map(|t| {
            let end = self.events.partition_point(|e| e.t <= t);
            Model::fold(&self.events[..end], t)
        });
        let m = self.m();
        if self.pick.request.is_some_and(|r| r >= m.requests.len()) || self.pick.node.is_some_and(|n| n >= m.nodes.len()) {
            self.pick = Pick::default();
        }
        self.follow_newest();
    }

    /// Moves a replay on by `dt` seconds of the viewer's time.
    pub fn tick(&mut self, dt: f64) {
        self.beat += dt;
        let (true, Some(at)) = (self.playing, self.at) else {
            return;
        };
        // The axis grows with the run: go on from the moment, not from a share of the axis.
        let progress = self.axis.place(at) + dt / REPLAY;
        if progress >= 1.0 || self.full.start == self.full.last {
            self.stop_replay();
            self.follow_newest();
        } else {
            self.at = Some(self.axis.moment(progress).max(at));
            self.refold();
        }
    }

    fn pick_request(&mut self, r: usize) {
        let q = &self.m().requests[r];
        self.pick = Pick { request: Some(r), node: q.child.or(q.node) };
        self.scroll = 0;
    }

    fn pick_node(&mut self, n: usize) {
        let m = self.m();
        let request = m.nodes[n].made_by.or_else(|| m.requests.iter().rposition(|r| r.node == Some(n)));
        self.pick = Pick { request, node: Some(n) };
        self.follow = false;
        self.scroll = 0;
    }

    /// Returns false when the viewer should end.
    pub fn key(&mut self, k: KeyEvent) -> bool {
        match k.code {
            KeyCode::Char('q') | KeyCode::Esc => return false,
            KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => return false,
            KeyCode::Char(' ') if self.playing => self.playing = false,
            KeyCode::Char(' ') if self.at.is_some() => self.playing = true,
            KeyCode::Char(' ') => self.replay(),
            KeyCode::Char('f') => {
                self.stop_replay();
                self.follow = true;
                self.follow_newest();
            }
            KeyCode::Char('d') => self.hide = !self.hide,
            KeyCode::Char('b') => {
                if let Some(&n) = self.m().best().first() {
                    self.pick_node(n);
                }
            }
            KeyCode::Char('x') => self.next_failed(),
            KeyCode::Left | KeyCode::Char('h') => self.step_request(-1),
            KeyCode::Right | KeyCode::Char('l') => self.step_request(1),
            KeyCode::Up | KeyCode::Char('k') => self.step_node(-1),
            KeyCode::Down | KeyCode::Char('j') => self.step_node(1),
            KeyCode::PageDown => self.scroll = self.scroll.saturating_add(8),
            KeyCode::PageUp => self.scroll = self.scroll.saturating_sub(8),
            _ => {}
        }
        true
    }

    fn step_request(&mut self, by: isize) {
        let n = self.m().requests.len();
        if n > 0 {
            let r = self.pick.request.map_or(0, |r| (r as isize + by).clamp(0, n as isize - 1) as usize);
            self.pick_request(r);
            self.follow = false;
        }
    }

    fn step_node(&mut self, by: isize) {
        let rows = tree_rows(self.m(), self.hide);
        if rows.is_empty() {
            return;
        }
        let here = rows.iter().position(|r| Some(r.node) == self.pick.node);
        let to = here.map_or(0, |i| (i as isize + by).clamp(0, rows.len() as isize - 1) as usize);
        self.pick_node(rows[to].node);
    }

    fn next_failed(&mut self) {
        let m = self.m();
        let from = self.pick.request.map_or(0, |r| r + 1);
        let n = m.requests.len();
        if let Some(r) = (0..n).map(|i| (from + i) % n).find(|&r| m.requests[r].error.is_some()) {
            self.pick_request(r);
            self.follow = false;
        }
    }

    pub fn mouse(&mut self, e: MouseEvent) {
        let spot = (e.column, e.row);
        self.mouse = Some(spot);
        match e.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                if let Some(r) = self.request_at(spot) {
                    self.pick_request(r);
                    self.follow = false;
                } else if let Some(&(_, n)) = self.tree_rows.iter().find(|(y, _)| *y == spot.1 && self.tree.contains(spot.into())) {
                    self.pick_node(n);
                }
            }
            MouseEventKind::ScrollDown if self.tree.contains(spot.into()) => self.step_node(1),
            MouseEventKind::ScrollUp if self.tree.contains(spot.into()) => self.step_node(-1),
            MouseEventKind::ScrollDown => self.scroll = self.scroll.saturating_add(2),
            MouseEventKind::ScrollUp => self.scroll = self.scroll.saturating_sub(2),
            _ => {}
        }
    }

    /// The request under the mouse, or the nearest one within two cells of it in the same row.
    fn request_at(&self, (x, y): (u16, u16)) -> Option<usize> {
        if !self.strip.contains((x, y).into()) {
            return None;
        }
        let first = (y - self.strip.y) as usize * self.per_row;
        let rows = self.lane_rows.get(first..)?.iter().take(self.per_row);
        let x = (x - self.strip.x) as usize;
        // Use exactly the rounded, separated and possibly overwritten bars
        // we painted. A terminal mouse reports a cell, not a half-cell.
        for d in 0..=2 {
            for (cells, _) in rows.clone() {
                for col in [x.wrapping_sub(d), x + d] {
                    if let Some(Some((r, _))) = cells.get(col) {
                        return Some(*r);
                    }
                }
            }
        }
        None
    }

    pub fn draw(&mut self, f: &mut Frame, now: f64) {
        let area = f.area();
        f.buffer_mut().set_style(area, Style::new().bg(BG).fg(TEXT));
        self.strip = Rect::ZERO;
        self.tree = Rect::ZERO;
        if area.width < 7 || area.height < 3 {
            return;
        }
        self.axis = Axis::new(&self.full, if self.live(now) { now } else { self.full.last });
        if self.full.requests.is_empty() {
            let wait = format!("{} waiting for the first request in {}", self.spin(0), self.file);
            f.render_widget(Paragraph::new(wait).style(SOFT).alignment(Alignment::Center), middle(area));
            return;
        }
        // The timeline takes the rows it needs, up to more than half of the window. Before the names
        // of the branches go, the tree below gives up room until six rows are left of it.
        let height = area.height as usize;
        let room = ((height * 3 / 5).max(8) - 5).max(height.saturating_sub(13));
        let rows = if self.lanes.len() <= room { self.lanes.len() } else { self.lanes.len().div_ceil(2).min(room) };
        let [head, strip, below, foot] =
            Layout::vertical([Constraint::Length(3), Constraint::Length(rows as u16 + 3), Constraint::Min(0), Constraint::Length(1)])
                .areas(area.inner(ratatui::layout::Margin { horizontal: 2, vertical: 0 }));
        self.draw_head(f, head, now);
        self.draw_strip(f, strip, now);
        if below.height > 3 {
            let [tree, _, detail] =
                Layout::horizontal([Constraint::Percentage(52), Constraint::Length(2), Constraint::Min(0)]).areas(below);
            self.draw_tree(f, tree, self.moving(now));
            self.draw_detail(f, detail, now);
        } else {
            self.tree = Rect::ZERO;
        }
        self.draw_foot(f, foot);
        self.draw_tip(f, now);
    }

    fn spin(&self, shift: usize) -> &'static str {
        SPIN[((self.beat * 10.0) as usize + shift) % SPIN.len()]
    }

    fn draw_head(&self, f: &mut Frame, area: Rect, now: f64) {
        let m = self.m();
        let until = self.until(now);
        let state = match (self.at, self.live(now)) {
            (Some(_), _) if self.playing => Span::styled("▶ replay ", Style::new().fg(GOLD)),
            (Some(_), _) => Span::styled("⏸ replay ", Style::new().fg(GOLD)),
            (_, true) => Span::styled(format!("{} live ", self.spin(0)), Style::new().fg(color(Sort::Running))),
            // The program may only be busy between two requests: the log does not tell.
            _ if now - self.full.last < SILENT => Span::styled("nothing running · ", SOFT),
            _ => Span::styled("ended ", SOFT),
        };
        let mut clock = Line::from(vec![state, Span::raw(clock(until - self.full.start))]);
        // In a narrow window the time matters more than the state.
        if "swarmrib".len() + 2 + clock.width() > area.width as usize {
            clock.spans.remove(0);
        }
        // The model can be the whole path of a file.
        let room = (area.width as usize).saturating_sub("swarmrib".len() + 2 + clock.width());
        let model = cut(&format!("  {} {}", m.backend, m.model), room);
        let title = Line::from(vec![Span::styled("swarmrib", Style::new().bold()), Span::styled(model, SOFT)]);
        f.render_widget(Paragraph::new(title), Rect { height: 1, ..area });
        f.render_widget(Paragraph::new(clock).alignment(Alignment::Right), Rect { height: 1, ..area });
        f.render_widget(Paragraph::new(self.headline(area.width as usize, now)), Rect { y: area.y + 1, height: 1, ..area });
    }

    /// The state of the run in one sentence.
    fn headline(&self, width: usize, now: f64) -> Line<'static> {
        let m = self.m();
        let until = self.until(now);
        let open = m.requests.iter().filter(|r| r.to.is_none()).count();
        let failed = m.requests.iter().filter(|r| r.error.is_some()).count();
        let retried = self
            .lanes
            .iter()
            .flat_map(|l| l.requests.windows(2))
            .filter(|pair| {
                let (Some(a), Some(b)) = (m.requests.get(pair[0]), m.requests.get(pair[1])) else { return false };
                a.error.is_some() && a.node.is_some() && a.node == b.node && a.kind == b.kind && a.to.is_some_and(|t| t <= b.from)
            })
            .count();
        let lost = failed - retried;
        let branches = self.lanes.iter().skip(1).filter(|l| l.requests.iter().any(|&r| r < m.requests.len())).count();
        let mut out: Vec<Vec<Span>> = vec![];
        let mut first = vec![Span::raw(format!("{branches} branch{}", if branches == 1 { "" } else { "es" }))];
        if open > 0 {
            let word = if self.runs(now) { "running" } else { "never ended" };
            first.push(Span::raw(", "));
            first.push(Span::styled(format!("{open} {word}"), Style::new().fg(color(Sort::Running)).bold()));
        }
        out.push(first);
        if lost > 0 {
            out.push(vec![Span::styled(format!("{lost} failed"), Style::new().fg(color(Sort::Failed)).bold())]);
        }
        if failed > lost {
            out.push(vec![Span::styled(format!("{} failed and sent again", failed - lost), Style::new().fg(color(Sort::Failed)))]);
        }
        if let Some((r, for_, usual)) = self.slow(until).filter(|_| self.runs(now)) {
            let text = format!("#{} takes {} so far, others took {}", m.requests[r].rid, took(for_), took(usual));
            out.push(vec![Span::styled(text, Style::new().fg(color(Sort::Fresh)).bold())]);
        }
        let best = m.best();
        let whose = match best[..] {
            [n] => {
                let lane = m.nodes[n].made_by.and_then(|r| self.lane_of(r));
                cut(&lane.map_or_else(|| one_line(&m.nodes[n].text), |l| self.lanes[l].label.clone()), 34)
            }
            _ => format!("shared by {} nodes", best.len()),
        };
        if let Some(&n) = best.first() {
            out.push(vec![
                Span::styled(format!("best ★{}", score(m.nodes[n].score.unwrap())), Style::new().fg(GOLD).bold()),
                Span::styled(format!(" {whose}"), SOFT),
            ]);
        }
        let (work, wall) = busy(m, until);
        if wall > 0.0 && m.requests.len() > 1 {
            let side = work / wall;
            out.push(vec![Span::raw(if side < 1.05 { "one at a time".into() } else { format!("{side:.1} at a time") })]);
        }
        let (prompt, cached) = m
            .requests
            .iter()
            .filter_map(|r| r.usage.as_ref())
            .fold((0u64, 0u64), |a, u| (a.0.saturating_add(u.prompt_tokens), a.1.saturating_add(u.cached_tokens)));
        if prompt > 0 {
            out.push(vec![Span::raw(format!("{:.0}% of {} tokens from cache", cached as f64 * 100.0 / prompt as f64, count(prompt)))]);
        }
        let mut line = Line::default();
        for part in out {
            let long: usize = part.iter().map(Span::width).sum();
            if line.width() == 0 {
                line.spans.extend(part);
            } else if line.width() + 5 + long <= width {
                line.push_span(Span::styled("  ·  ", FAINT));
                line.spans.extend(part);
            }
        }
        line
    }

    /// The last thing this branch did was to fail.
    fn stopped(&self, l: &Lane) -> bool {
        let m = self.m();
        l.requests.iter().filter_map(|&r| m.requests.get(r)).next_back().is_some_and(|r| r.error.is_some())
    }

    /// A running request that already takes three times as long as is usual here.
    fn slow(&self, until: f64) -> Option<(usize, f64, f64)> {
        let m = self.m();
        let mut done: Vec<f64> =
            m.requests.iter().filter(|r| !r.warm() && r.error.is_none()).filter_map(|r| Some(r.to? - r.from)).collect();
        if done.len() < 3 {
            return None;
        }
        done.sort_by(f64::total_cmp);
        let usual = done[done.len() / 2];
        let open = m.requests.iter().enumerate().filter(|(_, r)| r.to.is_none() && !r.warm());
        open.map(|(i, r)| (i, until - r.from, usual)).filter(|s| s.1 > usual * 3.0 && s.1 > 5.0).max_by(|a, b| a.1.total_cmp(&b.1))
    }

    fn lane_of(&self, r: usize) -> Option<usize> {
        self.lanes.iter().position(|l| l.requests.contains(&r))
    }

    /// The bars of a lane as cells, and the cells between its first and last one.
    fn cells(&self, lane: usize, width: usize, until: f64) -> Row {
        let mut out: Vec<Option<(usize, Sort)>> = vec![None; width];
        let mut span: Option<(usize, usize)> = None;
        for &r in &self.lanes[lane].requests {
            let q = &self.full.requests[r];
            if q.from > until {
                continue;
            }
            let ended = q.to.filter(|&t| t <= until);
            let a = ((self.axis.place(q.from) * width as f64).round() as usize).min(width - 1);
            let b = ((self.axis.place(ended.unwrap_or(until)) * width as f64).round() as usize).clamp(a + 1, width);
            let sort = if ended.is_some() { sort_of(q) } else { Sort::Running };
            // A gap keeps two requests in a row apart.
            if a > 1 && out[a - 1].is_some() && out[a - 1].map(|c| c.0) == out[a - 2].map(|c| c.0) {
                out[a - 1] = None;
            }
            out[a..b].fill(Some((r, sort)));
            span = Some(span.map_or((a, b), |s| (s.0.min(a), s.1.max(b))));
        }
        (out, span)
    }

    /// Nothing of this branch was kept.
    fn dropped(&self, lane: usize) -> bool {
        let m = self.m();
        let mut wrote = self.lanes[lane].requests.iter().filter_map(|&r| m.requests.get(r)?.child).peekable();
        wrote.peek().is_some() && wrote.all(|n| !m.nodes[n].alive)
    }

    fn draw_strip(&mut self, f: &mut Frame, area: Rect, now: f64) {
        if area.height < 4 || area.width < 3 {
            self.strip = Rect::ZERO;
            return;
        }
        let until = self.until(now);
        let rows = area.height as usize - 3;
        let dense = self.lanes.len() > rows;
        let (left, right) = match area.width {
            _ if dense => (0, 0),
            w if w >= 90 => ((w / 4).min(36), 8),
            w if w >= 60 => (16, 7),
            _ => (0, 0),
        };
        // Two cells before the first bar leave room for the hooks.
        let strip =
            Rect { x: area.x + left + 2, y: area.y, width: (area.width - left - right).saturating_sub(3).max(1), height: rows as u16 };
        let width = strip.width as usize;
        let hover = self.mouse.filter(|&(x, y)| strip.contains((x, y).into()));
        self.strip = strip;
        let picked = self.pick.request.and_then(|r| self.lane_of(r));
        let per = if dense { 2 } else { 1 };
        // More lanes than fit even at half height: keep the newest or the picked one in sight.
        let first = match picked {
            Some(l) if self.lanes.len() > rows * per => (l / per).saturating_sub(rows / 2).min(self.lanes.len().div_ceil(per) - rows) * per,
            _ => 0,
        };
        self.per_row = per;
        let end = (first + rows * per).min(self.lanes.len());
        self.lane_rows = (first..end).map(|lane| self.cells(lane, width, until)).collect();
        let over = hover.and_then(|h| self.request_at(h));
        let lit = over.and_then(|r| self.lane_of(r));
        let shade = |app: &App, lane: usize, cell: Option<(usize, Sort)>, col: usize| -> Option<Color> {
            let (r, sort) = cell?;
            let mut c = color(sort);
            if sort == Sort::Running && app.moving(now) {
                let wave = ((col as f64 * 0.45 - app.beat * 7.0).sin() + 1.0) / 2.0;
                c = mix(c, Color::Rgb(232, 242, 255), wave * 0.6);
            }
            if app.dropped(lane) {
                c = mix(c, BG, if sort == Sort::Failed { 0.25 } else { 0.55 });
            }
            if lit.is_some_and(|l| l != lane) {
                c = mix(c, BG, 0.6);
            }
            if app.pick.request == Some(r) && lit.is_none() || over == Some(r) {
                c = mix(color(sort), Color::Rgb(255, 255, 255), 0.55);
            }
            Some(c)
        };

        if dense {
            for y in 0..rows {
                let at = first + y * 2;
                let two = [at, at + 1].map(|l| self.lane_rows.get(l - first).map(|row| (l, row)));
                for x in 0..width {
                    let tone = |half: &Option<(usize, &Row)>| {
                        let (l, (cells, span)) = half.as_ref()?;
                        // Neighbouring branches of one colour stay apart by a slightly darker tone.
                        let c = shade(self, *l, cells[x], x).map(|c| if l % 2 == 1 { mix(c, BG, 0.18) } else { c });
                        c.or_else(|| (*l == 0 || span.is_some_and(|s| x >= s.0 && x < s.1)).then_some(TRUNK))
                    };
                    let (up, down) = (tone(&two[0]), tone(&two[1]));
                    if up.is_some() || down.is_some() {
                        let cell = &mut f.buffer_mut()[(strip.x + x as u16, strip.y + y as u16)];
                        cell.set_symbol("▀").set_fg(up.unwrap_or(BG)).set_bg(down.unwrap_or(BG));
                    }
                }
            }
        } else {
            let mut hooks: HashMap<usize, u16> = HashMap::new();
            for lane in 0..self.lanes.len() {
                let y = strip.y + lane as u16;
                let (cells, span) = &self.lane_rows[lane];
                let l = &self.lanes[lane];
                let quiet = lit.is_some_and(|x| x != lane);
                let line = if quiet { mix(LINE, BG, 0.5) } else { LINE };
                if let Some((a, _)) = span.filter(|_| l.parent.is_some()) {
                    let x = strip.x + (self.axis.place(l.forked) * width as f64) as u16 - 2;
                    // From the lane it came from, or on from the branch before it.
                    let top = hooks.entry(l.parent.unwrap()).or_insert(strip.y + l.parent.unwrap() as u16 + 1);
                    for y in *top..y {
                        let cell = &mut f.buffer_mut()[(x, y)];
                        match cell.symbol() {
                            "╰" => cell.set_symbol("├").set_fg(SOFT_LINE),
                            " " => cell.set_symbol("│").set_fg(SOFT_LINE),
                            _ => continue,
                        };
                    }
                    *top = y;
                    f.buffer_mut()[(x, y)].set_symbol("╰").set_fg(SOFT_LINE);
                    // A long way to the first bar: this branch had to wait for its turn.
                    let waited = strip.x + a as u16 > x + 4;
                    for x in x + 1..strip.x + a as u16 {
                        f.buffer_mut()[(x, y)].set_symbol(if waited { "╌" } else { "─" }).set_fg(if waited { line } else { SOFT_LINE });
                    }
                }
                for (x, &c) in cells.iter().enumerate() {
                    let cell = &mut f.buffer_mut()[(strip.x + x as u16, y)];
                    match shade(self, lane, c, x) {
                        Some(c) if lane == 0 => cell.set_symbol("█").set_fg(c),
                        Some(c) => cell.set_symbol("▆").set_fg(c),
                        None if lane == 0 => cell.set_symbol("█").set_fg(TRUNK),
                        None if span.is_some_and(|s| x >= s.0 && x < s.1) => cell.set_symbol("─").set_fg(line),
                        None => continue,
                    };
                }
                if left > 0 && span.is_some() {
                    self.draw_lane_words(f, lane, Rect { x: area.x, y, width: left, height: 1 }, picked == Some(lane), quiet, now);
                    self.draw_lane_end(f, lane, Rect { x: strip.right() + 1, y, width: right, height: 1 }, until);
                }
            }
        }
        if let Some((x, _)) = hover {
            for y in strip.y..strip.bottom() {
                let cell = &mut f.buffer_mut()[(x, y)];
                if matches!(cell.symbol(), " " | "─" | "╌") {
                    cell.set_symbol("│").set_fg(SOFT);
                }
            }
        }
        self.draw_axis(f, strip, hover.map(|h| h.0));
        self.draw_legend(f, Rect { x: area.x, y: strip.bottom() + 1, width: area.width, height: 1 }, now, first..end);
    }

    fn draw_lane_words(&self, f: &mut Frame, lane: usize, area: Rect, picked: bool, quiet: bool, now: f64) {
        let m = self.m();
        let l = &self.lanes[lane];
        let known = || l.requests.iter().filter_map(|&r| m.requests.get(r));
        let best = m.best().iter().any(|&n| m.nodes[n].made_by.is_some_and(|r| l.requests.contains(&r)));
        let (mark, tone) = if known().any(|r| r.to.is_none()) && self.moving(now) {
            (self.spin(lane), color(Sort::Running))
        } else if self.stopped(l) {
            ("✗", color(Sort::Failed))
        } else if best {
            ("★", GOLD)
        } else {
            (" ", FAINT)
        };
        let ink = match () {
            _ if picked => TEXT,
            _ if quiet || self.dropped(lane) => FAINT,
            _ => mix(TEXT, BG, 0.2),
        };
        // The indent ends at the fifth level, or no room is left for the name. Deeper lanes give their level.
        let indent = if l.depth > 5 { format!("{:>7} ", l.depth) } else { "  ".repeat(l.depth.saturating_sub(1)) };
        let room = (area.width as usize).saturating_sub(indent.len() + 2);
        let words = Line::from(vec![
            Span::styled(indent, FAINT),
            Span::styled(format!("{mark} "), Style::new().fg(tone)),
            Span::styled(cut(&l.label, room), if picked { Style::new().fg(ink).bold() } else { Style::new().fg(ink) }),
        ]);
        f.render_widget(Paragraph::new(words), area);
    }

    fn draw_lane_end(&self, f: &mut Frame, lane: usize, area: Rect, until: f64) {
        let m = self.m();
        let known: Vec<_> = self.lanes[lane].requests.iter().filter_map(|&r| m.requests.get(r)).collect();
        let top = known.iter().filter_map(|r| m.nodes[r.child?].score).filter(|s| s.is_finite()).reduce(f64::max);
        let best = m.best();
        let span = if let Some(r) = known.iter().find(|r| r.to.is_none()) {
            Span::styled(took(until - r.from), Style::new().fg(color(Sort::Running)))
        } else if self.stopped(&self.lanes[lane]) {
            Span::styled("failed", Style::new().fg(color(Sort::Failed)))
        } else if let Some(s) = top {
            let first = known.iter().filter_map(|r| r.child).any(|n| best.contains(&n) && m.nodes[n].score == top);
            let style = if first { Style::new().fg(GOLD).bold() } else { Style::new().fg(SOFT) };
            Span::styled(format!("★{}", score(s)), style)
        } else {
            return;
        };
        f.render_widget(Paragraph::new(span), area);
    }

    fn draw_axis(&self, f: &mut Frame, strip: Rect, hover: Option<u16>) {
        let y = strip.bottom();
        let width = strip.width as f64;
        let put = |f: &mut Frame, x: u16, s: &str, c: Color| {
            let x = x.min(strip.right().saturating_sub(s.width() as u16));
            f.buffer_mut().set_string(x, y, s, Style::new().fg(c));
        };
        let all = self.axis.moment(1.0) - self.full.start;
        let step = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0, 7200.0, 21600.0, 86400.0]
            .into_iter()
            .find(|s| all / s <= width / 12.0)
            .unwrap_or(all.max(1.0));
        let (mut t, mut free) = (0.0, 0u16);
        while t <= all && step > 0.0 {
            let x = (self.axis.place(self.full.start + t) * width) as u16;
            let s = clock(t);
            if x >= free && s.len() <= strip.width.saturating_sub(x) as usize {
                put(f, strip.x + x, &s, FAINT);
                free = (x + s.len() as u16).saturating_add(4);
            }
            t += step;
        }
        for &c in &self.axis.cuts {
            put(f, strip.x + (self.axis.place(c) * width) as u16, "≈", SOFT);
        }
        if let Some(x) = hover {
            let t = self.axis.moment((x - strip.x) as f64 / width) - self.full.start;
            put(f, x, &format!(" {} ", clock(t)), TEXT);
        }
    }

    fn draw_legend(&self, f: &mut Frame, area: Rect, now: f64, shown: Range<usize>) {
        let m = self.m();
        let until = self.until(now);
        let mut spent: Vec<(Sort, f64)> = [Sort::Cached, Sort::Fresh, Sort::Warm, Sort::Running].map(|s| (s, 0.0)).into();
        for r in &m.requests {
            let s = sort_of(r);
            if let Some(e) = spent.iter_mut().find(|e| e.0 == s) {
                e.1 += r.to.unwrap_or(until) - r.from;
            }
        }
        let mut line = vec![Span::styled(if self.playing { "⏸  " } else { "▶  " }, SOFT)];
        if shown.len() < self.lanes.len() {
            line.push(Span::styled(format!("lanes {}–{} of {}   ", shown.start + 1, shown.end, self.lanes.len()), SOFT));
        }
        for (s, t) in spent.into_iter().filter(|e| e.1 > 0.0) {
            line.push(Span::styled("■ ", Style::new().fg(color(s))));
            line.push(Span::raw(if s == Sort::Running && !self.runs(now) { "never ended" } else { name(s) }));
            line.push(Span::styled(format!(" {}   ", took(t)), SOFT));
        }
        let idle = until - self.full.start - busy(m, until).1;
        if idle > 0.5 {
            line.push(Span::styled("─ ", LINE));
            line.push(Span::raw("nothing running"));
            line.push(Span::styled(format!(" {}", took(idle)), SOFT));
        }
        f.render_widget(Paragraph::new(Line::from(line)), area);
    }

    fn draw_tree(&mut self, f: &mut Frame, area: Rect, moving: bool) {
        self.tree = area;
        self.tree_rows.clear();
        let m = self.part.as_ref().unwrap_or(&self.full);
        let rows = tree_rows(m, self.hide);
        let here = rows.iter().position(|r| Some(r.node) == self.pick.node).unwrap_or(0);
        let height = area.height as usize;
        let first = here.saturating_sub(height / 2).min(rows.len().saturating_sub(height));
        for (i, row) in rows.iter().skip(first).take(height).enumerate() {
            let y = area.y + i as u16;
            self.tree_rows.push((y, row.node));
            let line = Rect { y, height: 1, ..area };
            if Some(row.node) == self.pick.node {
                f.buffer_mut().set_style(line, Style::new().bg(PICK));
            }
            let n = &m.nodes[row.node];
            let (letter, tone) = role(n);
            let indent = "  ".repeat(row.depth.min(12));
            let mut end = vec![];
            if moving && m.requests.iter().any(|r| r.to.is_none() && r.node == Some(row.node)) {
                end.push(Span::styled(self.spin(0), Style::new().fg(color(Sort::Running))));
            }
            if let Some(s) = n.score {
                end.push(Span::styled(format!(" ★{}", score(s)), Style::new().fg(GOLD)));
            }
            match n.made_by.map(|r| &m.requests[r]) {
                Some(r) => {
                    // Cached is the normal case; only a miss is worth ink.
                    if let Some(h) = r.usage.as_ref().and_then(|u| u.hit()).filter(|h| *h < 0.9) {
                        end.push(Span::raw(" "));
                        end.extend(gauge(h, 8));
                    }
                    if let Some(t) = r.to {
                        end.push(Span::styled(format!(" {:>6}", took(t - r.from)), SOFT));
                    }
                }
                None if n.chars >= 1000 => end.push(Span::styled(format!(" {} chars", count(n.chars as u64)), FAINT)),
                None => {}
            }
            let end = Line::from(end);
            let room = (area.width as usize).saturating_sub(indent.len() + 3 + end.width() + 1);
            let ink = if !n.alive { Style::new().fg(FAINT).add_modifier(Modifier::CROSSED_OUT) } else { Style::new().fg(TEXT) };
            let words = Line::from(vec![
                Span::raw(indent),
                Span::styled(format!("{letter} "), Style::new().fg(if n.alive { tone } else { FAINT }).bold()),
                Span::styled(cut(&row.label(n), room), ink),
            ]);
            f.render_widget(Paragraph::new(words), line);
            f.render_widget(Paragraph::new(end).alignment(Alignment::Right), line);
        }
    }

    fn draw_detail(&self, f: &mut Frame, area: Rect, now: f64) {
        let m = self.m();
        let mut out: Vec<Line> = vec![];
        if let Some(i) = self.pick.request {
            let r = &m.requests[i];
            out.extend(self.about(i, now));
            if let Some(e) = &r.error {
                out.push(Line::styled(e.clone(), Style::new().fg(color(Sort::Failed))));
            }
            let split = m.split(i);
            if !split.is_empty() {
                out.push(Line::raw(""));
                let most = split.iter().map(|s| m.nodes[s.0].chars).max().unwrap_or(1).max(1);
                for (n, s) in split {
                    let n = &m.nodes[n];
                    let (tone, word) = match s {
                        Split::Reused => (color(Sort::Cached), "cached"),
                        Split::Partly => (mix(color(Sort::Cached), color(Sort::Fresh), 0.5), "partly"),
                        Split::Fresh => (color(Sort::Fresh), "new"),
                    };
                    let bar = ((n.chars as u128 * 14).div_ceil(most as u128) as usize).clamp(1, 14);
                    out.push(Line::from(vec![
                        Span::styled("▆".repeat(bar), Style::new().fg(tone)),
                        Span::raw(" ".repeat(15 - bar)),
                        Span::styled(format!("{word:<7}"), Style::new().fg(tone)),
                        Span::styled(format!("{:>6}  ", count(n.chars as u64)), SOFT),
                        Span::styled(cut(&one_line(&n.text), (area.width as usize).saturating_sub(33)), SOFT),
                    ]));
                }
            }
        }
        if let Some(n) = self.pick.node.map(|n| &m.nodes[n]) {
            out.push(Line::raw(""));
            let state = if n.alive { "" } else { ", collected" };
            let who = Line::from(vec![
                Span::styled(n.role.clone(), Style::new().fg(role(n).1).bold()),
                Span::styled(format!("  {} characters{state}", count(n.chars as u64)), SOFT),
            ]);
            out.push(who);
            let text = &n.text[..n.text.floor_char_boundary(6000)];
            out.extend(text.lines().map(|l| Line::raw(l.replace('\t', "    "))));
            // The log cuts long texts too, and `chars` counts the whole.
            let more = n.chars.max(n.text.chars().count()) - text.chars().count();
            if more > 0 {
                out.push(Line::styled(format!("… {} more characters", count(more as u64)), SOFT));
            }
        }
        f.render_widget(Paragraph::new(out).wrap(Wrap { trim: false }).scroll((self.scroll, 0)), area);
    }

    /// A request in two lines: what it did, and when.
    fn about(&self, i: usize, now: f64) -> Vec<Line<'static>> {
        let m = self.m();
        let r = &m.requests[i];
        let s = sort_of(r);
        let mut what = vec![Span::styled("■ ", Style::new().fg(color(s))), Span::styled(format!("#{} ", r.rid), Style::new().bold())];
        what.push(Span::raw(match s {
            Sort::Failed => "failed".into(),
            Sort::Running if !self.runs(now) => "never ended".into(),
            Sort::Running if r.warm() => "warming the cache".into(),
            Sort::Running => "writing".into(),
            Sort::Warm => "warmed the cache".into(),
            _ => format!("wrote {} tokens", count(r.usage.as_ref().map_or(0, |u| u.output_tokens))),
        }));
        if let Some(u) = r.usage.as_ref().filter(|u| u.prompt_tokens > 0) {
            what.push(Span::styled(format!(", {:.0}% of {} from cache", u.hit().unwrap() * 100.0, count(u.prompt_tokens)), SOFT));
        }
        let until = self.until(now);
        let when = match r.to {
            Some(t) => format!("at {}, took {}", clock(r.from - self.full.start), took(t - r.from)),
            None if !self.runs(now) => format!("at {}", clock(r.from - self.full.start)),
            None => format!("at {}, for {} so far", clock(r.from - self.full.start), took(until - r.from)),
        };
        vec![Line::from(what), Line::styled(when, SOFT)]
    }

    fn draw_tip(&self, f: &mut Frame, now: f64) {
        let Some((x, y)) = self.mouse else { return };
        let Some(r) = self.request_at((x, y)) else {
            return;
        };
        let Some(lane) = self.lane_of(r) else { return };
        let mut lines = vec![Line::styled(cut(&self.lanes[lane].label, 46), Style::new().bold())];
        lines.extend(self.about(r, now));
        if let Some(e) = &self.m().requests[r].error {
            lines.push(Line::styled(cut(&one_line(e), 46), Style::new().fg(color(Sort::Failed))));
        }
        let all = f.area();
        let width = (lines.iter().map(Line::width).max().unwrap_or(0) as u16 + 4).min(all.width);
        let height = (lines.len() as u16 + 2).min(all.height);
        let left = x.saturating_sub(width / 2).min(all.width - width);
        let top = if y + 2 + height <= all.height { y + 2 } else { y.saturating_sub(height + 1) };
        let area = Rect { x: left, y: top, width, height };
        f.render_widget(Clear, area);
        let frame =
            Block::bordered().border_type(BorderType::Rounded).border_style(Style::new().fg(FAINT)).style(Style::new().bg(TRUNK).fg(TEXT));
        f.render_widget(Paragraph::new(lines).block(frame.padding(ratatui::widgets::Padding::horizontal(1))), area);
    }

    fn draw_foot(&self, f: &mut Frame, area: Rect) {
        let space = match self.at {
            _ if self.playing => "pause",
            Some(_) => "resume",
            None => "replay",
        };
        let mut line = vec![];
        for (k, what) in [
            ("space", space),
            ("←→", "request"),
            ("↑↓", "tree"),
            ("b", "best"),
            ("x", "next failed"),
            ("d", if self.hide { "show collected" } else { "hide collected" }),
            ("f", "follow"),
            ("q", "quit"),
        ] {
            line.push(Span::styled(k, SOFT));
            line.push(Span::styled(format!(" {what}   "), FAINT));
        }
        f.render_widget(Paragraph::new(Line::from(line)), area);
    }
}

const SOFT_LINE: Color = Color::Rgb(110, 108, 106);

pub struct TreeRow {
    pub node: usize,
    pub depth: usize,
    skip: usize,
}

impl TreeRow {
    fn label(&self, node: &Node) -> String {
        let text = one_line(&node.text);
        if self.skip > 0 && self.skip < text.len() {
            format!("… {}", &text[self.skip..])
        } else {
            text
        }
    }
}

/// The context tree, indented only where it forks.
pub fn tree_rows(m: &Model, hide: bool) -> Vec<TreeRow> {
    let kept = |i: usize| !hide || keeps(m, i);
    let mut out = Vec::with_capacity(m.nodes.len());
    let mut todo: Vec<(usize, usize, usize)> =
        (0..m.nodes.len()).rev().filter(|&i| m.nodes[i].parent.is_none() && kept(i)).map(|i| (i, 0, 0)).collect();
    while let Some((i, depth, skip)) = todo.pop() {
        out.push(TreeRow { node: i, depth, skip });
        if m.nodes[i].children.len() <= 1 {
            todo.extend(m.nodes[i].children.iter().copied().filter(|&c| kept(c)).map(|c| (c, depth, 0)));
            continue;
        }
        let below: Vec<usize> = m.nodes[i].children.iter().copied().filter(|&c| kept(c)).collect();
        let forks = below.len() > 1;
        let texts: Vec<String> = below.iter().map(|&c| one_line(&m.nodes[c].text)).collect();
        let skip = shared_words(&texts);
        todo.extend(below.into_iter().rev().map(|c| (c, depth + forks as usize, skip)));
    }
    out
}

/// Alive, or needed to reach something alive.
fn keeps(m: &Model, i: usize) -> bool {
    let mut todo = vec![i];
    while let Some(i) = todo.pop() {
        if m.nodes[i].alive {
            return true;
        }
        todo.extend(&m.nodes[i].children);
    }
    false
}

fn role(n: &Node) -> (&'static str, Color) {
    match n.role.as_str() {
        "system" => ("S", Color::Rgb(146, 122, 238)),
        "user" => ("U", Color::Rgb(122, 178, 255)),
        "assistant" if n.partial => ("a", Color::Rgb(124, 198, 107)),
        "assistant" => ("A", Color::Rgb(124, 198, 107)),
        _ => ("·", SOFT),
    }
}

fn gauge(share: f64, width: usize) -> Vec<Span<'static>> {
    let full = (share * width as f64).round() as usize;
    let tone = color(if share < 0.5 { Sort::Fresh } else { Sort::Cached });
    vec![
        Span::styled("━".repeat(full.min(width)), Style::new().fg(tone)),
        Span::styled("━".repeat(width.saturating_sub(full)), LINE),
        Span::styled(format!("{:>4.0}%", share * 100.0), SOFT),
    ]
}

/// Time with several requests at once counts once in the second number.
fn busy(m: &Model, until: f64) -> (f64, f64) {
    let mut spans: Vec<(f64, f64)> = m.requests.iter().map(|r| (r.from, r.to.unwrap_or(until))).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut wall, mut end) = (0.0, f64::NEG_INFINITY);
    for &(a, b) in &spans {
        wall += (b - a.max(end)).max(0.0);
        end = end.max(b);
    }
    (spans.iter().map(|(a, b)| b - a).sum(), wall)
}

fn middle(area: Rect) -> Rect {
    Rect { y: area.y + area.height / 2, height: 1.min(area.height), ..area }
}

pub fn cut(s: &str, room: usize) -> String {
    if s.width() <= room {
        return s.into();
    }
    let mut out = String::new();
    let mut left = room.saturating_sub(1);
    for c in s.chars() {
        let w = c.width().unwrap_or(0);
        if w > left {
            break;
        }
        left -= w;
        out.push(c);
    }
    if room > 0 {
        out.push('…');
    }
    out
}

fn count(n: u64) -> String {
    match n {
        0..=999 => n.to_string(),
        1_000..=9_999 => format!("{:.1}k", n as f64 / 1e3),
        10_000..=999_999 => format!("{:.0}k", n as f64 / 1e3),
        _ => format!("{:.1}M", n as f64 / 1e6),
    }
}

fn score(s: f64) -> String {
    let t = format!("{s:.2}");
    let t = t.trim_end_matches('0').trim_end_matches('.');
    if t.len() > 6 {
        format!("{s:.0}")
    } else {
        t.into()
    }
}

fn took(s: f64) -> String {
    match s.max(0.0) {
        s if s < 9.95 => format!("{s:.1} s"),
        s if s < 99.5 => format!("{s:.0} s"),
        s if s < 5970.0 => format!("{:.0} min", s / 60.0),
        s => format!("{:.1} h", s / 3600.0),
    }
}

fn clock(s: f64) -> String {
    let s = s.max(0.0) as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}
