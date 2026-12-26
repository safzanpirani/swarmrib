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
                if size.is_some_and(|(w, h)| u32::from(w) * u32::from(h) > 1_000_000) {
                    return Err("--print: the frame exceeds one million cells".into());
                }
                print = Some(size.filter(|s| s.0 > 0 && s.1 > 0).ok_or_else(|| format!("--print {v}: write it as 160x45"))?);
            }
            "--at" => {
                let t = value()?.parse::<f64>().map_err(|e| format!("--at: {e}"))?;
                if !t.is_finite() {
                    return Err("--at needs a finite number of seconds".into());
                }
                at = Some(t);
            }
            _ if a.starts_with('-') => return Err(format!("unknown option {a}\n{HELP}")),
            _ => path = Some(PathBuf::from(a)),
        }
    }
    let mut source = if demo { None } else { Some(Source { path: find(path, print.is_none())?, ..Default::default() }) };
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
        return match write_ansi(t.backend().buffer()) {
            Err(e) if e.kind() != io::ErrorKind::BrokenPipe => Err(e.to_string()),
            _ => Ok(()), // `| head` closes the pipe early
        };
    }
    if demo {
        app.replay();
    }
    let mut terminal = ratatui::try_init().map_err(|e| {
        // try_init can fail after enabling raw mode or entering the alternate screen.
        ratatui::restore();
        e.to_string()
    })?;
    let _guard = RestoreTerminal;
    let _ = execute!(io::stdout(), EnableMouseCapture);
    watch(&mut terminal, &mut app, source).map_err(|e| e.to_string())
}

struct RestoreTerminal;

impl Drop for RestoreTerminal {
    fn drop(&mut self) {
        let _ = execute!(io::stdout(), DisableMouseCapture);
        ratatui::restore();
    }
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

#[derive(Default)]
struct Source {
    path: PathBuf,
    /// The last bytes read: they show whether the file was rewritten.
    tail: Vec<u8>,
    at: u64,
    rest: Vec<u8>,
}

impl Source {
    /// Reads what the run has added. The file may not exist yet.
    fn read(&mut self, app: &mut App) -> io::Result<()> {
        // Reopen by name so an atomic replacement doesn't strand us on the old inode.
        let mut file = match File::open(&self.path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        let meta = file.metadata()?;
        // A truncate and rewrite between polls can leave a *longer* file.
        // Check the seam before treating the new bytes as an append.
        let mut seam = [0; 256];
        let previous = &mut seam[..self.tail.len()];
        file.seek(SeekFrom::Start(self.at - previous.len() as u64))?;
        if meta.len() < self.at || file.read_exact(previous).is_err() || previous != self.tail.as_slice() {
            file.rewind()?;
            self.at = 0;
            self.tail.clear();
            self.rest.clear();
            app.clear();
        }
        if meta.len() > self.at {
            let mut new = vec![];
            file.read_to_end(&mut new)?;
            self.at += new.len() as u64;
            let keep = seam.len().saturating_sub(new.len());
            self.tail.drain(..self.tail.len().saturating_sub(keep));
            self.tail.extend_from_slice(&new[new.len().saturating_sub(seam.len())..]);
            app.feed(read_events(&new, &mut self.rest));
        }
        Ok(())
    }
}

/// The events file to show. With `wait` it may still be missing, if its name is not that of a folder.
fn find(path: Option<PathBuf>, wait: bool) -> Result<PathBuf, String> {
    let names_file = |p: &Path| p.extension().is_some() && !p.to_string_lossy().ends_with(std::path::is_separator);
    let folder = match path {
        Some(p) if p.exists() && !p.is_dir() => return Ok(p),
        Some(p) if !p.exists() && names_file(&p) => {
            return if wait { Ok(p) } else { Err(format!("{} does not exist", p.display())) };
        }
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
