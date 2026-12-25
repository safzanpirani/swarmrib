//! `swarmrib-view [EVENTS]`: watch a swarmrib run while it happens, or replay it.

mod lanes;
mod model;
#[cfg(test)]
mod tests;
mod ui;

use model::read_events;
use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::crossterm::event::{self, DisableMouseCapture, EnableMouseCapture, Event as Input, KeyEventKind};
use ratatui::crossterm::execute;
use ratatui::style::{Color, Modifier};
use ratatui::Terminal;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use ui::App;

const HELP: &str = "\
swarmrib-view [EVENTS]      watch a run; EVENTS is an events.jsonl or a folder
                            (default: the newest events*.jsonl under ./runs)
  --demo                    replay an invented run
  --print WIDTHxHEIGHT      write one frame to stdout and end
  --at SECONDS              with --print: the run at that moment
";

const DEMO: &[u8] = include_bytes!("../tests/data/parallel.jsonl");

fn main() {
    if let Err(e) = run() {
        eprintln!("swarmrib-view: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let (mut path, mut demo, mut print, mut at) = (None, false, None, None);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(());
            }
            "--demo" => demo = true,
            "--print" => {
                let v = value()?;
                let size = v.split_once('x').and_then(|(w, h)| Some((w.parse::<u16>().ok()?, h.parse::<u16>().ok()?)));
                print = Some(size.filter(|s| s.0 > 0 && s.1 > 0).ok_or_else(|| format!("--print {v}: write it as 160x45"))?);
            }
            "--at" => at = Some(value()?.parse::<f64>().map_err(|e| format!("--at: {e}"))?),
            _ if a.starts_with('-') => return Err(format!("unknown option {a}\n{HELP}")),
            _ => path = Some(PathBuf::from(a)),
        }
    }
    let mut source = if demo { None } else { Some(Source { path: find(path)?, file: None, at: 0, rest: vec![] }) };
    let mut app = App::new(source.as_ref().map_or("demo".into(), |s| s.path.display().to_string()));
    match &mut source {
        Some(s) => s.read(&mut app).map_err(|e| e.to_string())?,
        None => app.feed(read_events(DEMO, &mut vec![])),
    }
    if let Some((w, h)) = print {
        if let Some(t) = at {
            app.show_at(t);
        }
        let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
        t.draw(|f| app.draw(f, now())).unwrap();
        return write_ansi(t.backend().buffer()).map_err(|e| e.to_string());
    }
    if demo {
        app.replay();
    }
    let mut terminal = ratatui::try_init().map_err(|e| e.to_string())?;
    let _ = execute!(io::stdout(), EnableMouseCapture);
    let end = watch(&mut terminal, &mut app, source);
    let _ = execute!(io::stdout(), DisableMouseCapture);
    ratatui::restore();
    end.map_err(|e| e.to_string())
}

fn watch(terminal: &mut ratatui::DefaultTerminal, app: &mut App, mut source: Option<Source>) -> io::Result<()> {
    let mut last = Instant::now();
    loop {
        if let Some(s) = &mut source {
            s.read(app)?;
        }
        app.tick(last.elapsed().as_secs_f64());
        last = Instant::now();
        terminal.draw(|f| app.draw(f, now()))?;
        let mut wait = Duration::from_millis(if app.moving(now()) { 16 } else { 200 });
        // Take every waiting input before drawing again: a mouse sends many.
        while event::poll(wait)? {
            wait = Duration::ZERO;
            match event::read()? {
                Input::Key(k) if k.kind != KeyEventKind::Release && !app.key(k) => return Ok(()),
                Input::Mouse(m) => app.mouse(m),
                _ => {}
            }
        }
    }
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

struct Source {
    path: PathBuf,
    file: Option<File>,
    at: u64,
    rest: Vec<u8>,
}

impl Source {
    /// Reads what the run has added. The file may not exist yet.
    fn read(&mut self, app: &mut App) -> io::Result<()> {
        if self.file.is_none() {
            match File::open(&self.path) {
                Ok(f) => self.file = Some(f),
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
                Err(e) => return Err(e),
            }
        }
        let file = self.file.as_mut().unwrap();
        let size = file.metadata()?.len();
        if size < self.at {
            // Started again in the same file.
            (self.at, self.rest) = (0, vec![]);
            app.clear();
        }
        if size > self.at {
            let mut new = vec![];
            file.seek(SeekFrom::Start(self.at))?;
            file.read_to_end(&mut new)?;
            self.at += new.len() as u64;
            app.feed(read_events(&new, &mut self.rest));
        }
        Ok(())
    }
}

fn find(path: Option<PathBuf>) -> Result<PathBuf, String> {
    let folder = match path {
        Some(p) if !p.is_dir() => return Ok(p),
        Some(p) => p,
        None => "runs".into(),
    };
    let mut best = None;
    newest(&folder, 0, &mut best);
    best.map(|b| b.1)
        .ok_or_else(|| format!("no events*.jsonl in {}: pass a file, or run with events= or SWARMRIB_EVENTS set", folder.display()))
}

fn newest(folder: &Path, depth: usize, best: &mut Option<(SystemTime, PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return;
    };
    for e in entries.flatten() {
        let (path, Ok(kind)) = (e.path(), e.file_type()) else {
            continue;
        };
        let name = e.file_name().to_string_lossy().into_owned();
        if kind.is_dir() && depth < 8 {
            newest(&path, depth + 1, best);
        } else if name.starts_with("events") && name.ends_with(".jsonl") {
            let Some(t) = e.metadata().ok().and_then(|m| m.modified().ok()) else {
                continue;
            };
            if best.as_ref().is_none_or(|b| t > b.0) {
                *best = Some((t, path));
            }
        }
    }
}

fn write_ansi(b: &Buffer) -> io::Result<()> {
    let mut out = String::new();
    let tone = |c: Color, base: u8| match c {
        Color::Rgb(r, g, b) => format!("{base};2;{r};{g};{b}"),
        Color::White => format!("{base};2;255;255;255"),
        _ => format!("{}", base + 1),
    };
    for y in 0..b.area.height {
        let mut skip = 0;
        for x in 0..b.area.width {
            if skip > 0 {
                skip -= 1;
                continue;
            }
            let c = &b[(x, y)];
            let mut codes = vec!["0".into(), tone(c.fg, 38), tone(c.bg, 48)];
            if c.modifier.contains(Modifier::BOLD) {
                codes.push("1".into());
            }
            if c.modifier.contains(Modifier::CROSSED_OUT) {
                codes.push("9".into());
            }
            out += &format!("\x1b[{}m{}", codes.join(";"), c.symbol());
            skip = unicode_width::UnicodeWidthStr::width(c.symbol()).saturating_sub(1);
        }
        out += "\x1b[0m\n";
    }
    io::stdout().write_all(out.as_bytes())
}
