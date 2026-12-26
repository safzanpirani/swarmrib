use crate::lanes::{lanes, shared_words, sort_of, Axis, Sort};
use crate::model::{read_events, Event, Model, Split};
use crate::ui::{tree_rows, App};
use ratatui::backend::TestBackend;
use ratatui::Terminal;

const DEMO: &[u8] = include_bytes!("../tests/data/parallel.jsonl");

fn events(s: &str) -> Vec<Event> {
    read_events(s.as_bytes(), &mut vec![])
}

fn demo() -> Vec<Event> {
    read_events(DEMO, &mut vec![])
}

fn frame(app: &mut App, w: u16, h: u16, now: f64) -> String {
    let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
    t.draw(|f| app.draw(f, now)).unwrap();
    t.backend().to_string()
}

fn app(events: Vec<Event>) -> App {
    let mut a = App::new("test".into());
    a.feed(events);
    a
}

#[test]
fn every_request_stands_in_one_lane_below_its_origin() {
    let m = Model::fold(&demo(), f64::INFINITY);
    let l = lanes(&m);
    let mut seen: Vec<usize> = l.iter().flat_map(|l| l.requests.clone()).collect();
    seen.sort();
    assert_eq!(seen, (0..m.requests.len()).collect::<Vec<_>>());
    let named = |s: &str| {
        l.iter()
            .position(|l| l.label.starts_with(s))
            .unwrap_or_else(|| panic!("no lane {s}: {:?}", l.iter().map(|l| &l.label).collect::<Vec<_>>()))
    };
    // The versions hang below their idea, before the next idea.
    assert_eq!(l[named("with a table")].parent, Some(named("the inner loop")));
    assert!(named("in fixed point") < named("the number of copies"));
    // The checks hang below the version that won, which goes on in the same lane after its repair.
    assert_eq!(l[named("against Pillow")].parent, Some(named("with a table")));
    assert_eq!(l[named("with a table")].requests.len(), 2);
    // A request sent again after an error stays in its lane.
    let again = &l[named("the thread pool")];
    assert_eq!(again.requests.iter().map(|&r| sort_of(&m.requests[r])).collect::<Vec<_>>(), [Sort::Failed, Sort::Cached]);
    // Words that all branches share are cut at both ends.
    assert_eq!(again.label, "the thread pool");
}

const LOOKS: &str = r#"{"ev":"run","t":0}
{"ev":"node","t":0,"id":"t","text":"trunk"}
{"ev":"node","t":0,"id":"u1","parent":"t","text":"Look at cats"}
{"ev":"node","t":0,"id":"u2","parent":"t","text":"Look at dogs"}
{"ev":"req_start","t":1,"rid":1,"kind":"gen","node":"u1"}
{"ev":"req_start","t":1,"rid":2,"kind":"gen","node":"u2"}
{"ev":"node","t":2,"id":"a1","parent":"u1","text":"soft"}
{"ev":"node","t":2,"id":"a2","parent":"u2","text":"loud"}
{"ev":"req_end","t":2,"rid":1,"kind":"gen","node":"u1","child":"a1"}
{"ev":"req_end","t":2,"rid":2,"kind":"gen","node":"u2","child":"a2"}
"#;

#[test]
fn a_keepalive_touch_is_not_a_branch() {
    let mut e = events(LOOKS);
    e.extend(events(
        r#"{"ev":"req_start","t":3,"rid":3,"kind":"keepalive","node":"t"}
{"ev":"req_end","t":4,"rid":3,"kind":"keepalive","node":"t"}
"#,
    ));
    let m = Model::fold(&e, f64::INFINITY);
    let l = lanes(&m);
    assert_eq!(l.iter().map(|l| l.label.as_str()).collect::<Vec<_>>(), ["trunk", "cats", "dogs"]);
    assert_eq!(l[0].requests, [2]);
    assert_eq!(sort_of(&m.requests[2]), Sort::Warm);
}

#[test]
fn branches_that_part_twice_or_get_the_same_answer_keep_apart_by_name() {
    let names = |s: &str| lanes(&Model::fold(&events(s), f64::INFINITY)).into_iter().skip(1).map(|l| l.label).collect::<Vec<_>>();
    let mut s = String::from("{\"ev\":\"node\",\"id\":\"t\",\"text\":\"trunk\"}\n");
    for (i, premise) in ["slow disks", "bad clocks"].iter().enumerate() {
        s += &format!("{{\"ev\":\"node\",\"id\":\"p{i}\",\"parent\":\"t\",\"text\":\"Assume {premise}\"}}\n");
        for (j, what) in ["cats", "dogs"].iter().enumerate() {
            s += &format!("{{\"ev\":\"node\",\"id\":\"q{i}{j}\",\"parent\":\"p{i}\",\"text\":\"Look at {what}\"}}\n");
            s += &format!("{{\"ev\":\"req_start\",\"rid\":{},\"kind\":\"gen\",\"node\":\"q{i}{j}\"}}\n", i * 2 + j);
        }
    }
    assert_eq!(names(&s), ["slow disks · cats", "slow disks · dogs", "bad clocks · cats", "bad clocks · dogs"]);
    let twice = r#"{"ev":"node","id":"q","text":"question"}
{"ev":"node","id":"a","text":"yes","parent":"q"}
{"ev":"req_start","rid":1,"node":"q"}
{"ev":"req_start","rid":2,"node":"q"}
{"ev":"req_end","rid":1,"node":"q","child":"a"}
{"ev":"req_end","rid":2,"node":"q","child":"a"}
"#;
    assert_eq!(names(twice), ["#1 yes", "#2 yes"]);
}

#[test]
fn lanes_deeper_than_the_indent_show_their_level() {
    let mut s = String::new();
    for i in 1..8 {
        let before = i - 1;
        s += &format!("{{\"ev\":\"node\",\"t\":{i},\"id\":\"l{i}\",\"parent\":\"a{before}\",\"text\":\"go left\"}}\n");
        s += &format!("{{\"ev\":\"node\",\"t\":{i},\"id\":\"r{i}\",\"parent\":\"a{before}\",\"text\":\"go right\"}}\n");
        s += &format!("{{\"ev\":\"node\",\"t\":{i},\"id\":\"a{i}\",\"parent\":\"l{i}\",\"text\":\"on\"}}\n");
        s += &format!("{{\"ev\":\"req_end\",\"t\":{i},\"rid\":{},\"kind\":\"gen\",\"node\":\"l{i}\",\"child\":\"a{i}\"}}\n", i * 2);
        s += &format!("{{\"ev\":\"req_end\",\"t\":{i},\"rid\":{},\"kind\":\"gen\",\"node\":\"r{i}\"}}\n", i * 2 + 1);
    }
    let s = frame(&mut app(events(&s)), 100, 40, 9.0);
    assert!(s.contains("      6   left") && s.contains("      7   left") && !s.contains("5   left"), "{s}");
}

#[test]
fn a_rewound_answer_forks_from_that_answer() {
    let m = Model::fold(
        &events(
            r#"{"ev":"run","t":0}
{"ev":"node","t":0,"id":"u","role":"user","chars":1,"text":"q"}
{"ev":"req_start","t":1,"rid":1,"kind":"gen","node":"u"}
{"ev":"node","t":2,"id":"a","parent":"u","role":"assistant","chars":9,"text":"one two three"}
{"ev":"req_end","t":2,"rid":1,"kind":"gen","node":"u","child":"a"}
{"ev":"node","t":2,"id":"p","parent":"u","role":"assistant","partial":true,"chars":3,"text":"one"}
{"ev":"node","t":2,"id":"p1","parent":"p","role":"assistant","partial":true,"chars":3,"text":"But first"}
{"ev":"node","t":2,"id":"p2","parent":"p","role":"assistant","partial":true,"chars":3,"text":"But then"}
{"ev":"req_start","t":3,"rid":2,"kind":"gen","node":"p1"}
{"ev":"req_start","t":3,"rid":3,"kind":"gen","node":"p2"}
"#,
        ),
        f64::INFINITY,
    );
    let l = lanes(&m);
    assert_eq!(l[0].requests, [0]);
    assert_eq!(l.iter().skip(1).map(|l| l.label.as_str()).collect::<Vec<_>>(), ["first", "then"]);
    assert!(l.iter().skip(1).all(|l| l.parent == Some(0)));
}

#[test]
fn events_out_of_order_and_broken_lines_do_not_change_the_result() {
    let mut turned = demo();
    let run = turned.remove(0);
    turned.reverse();
    turned.sort_by(|a, b| a.t.total_cmp(&b.t));
    turned.insert(0, run);
    let (a, b) = (Model::fold(&demo(), f64::INFINITY), Model::fold(&turned, f64::INFINITY));
    assert_eq!((a.nodes.len(), a.requests.len()), (b.nodes.len(), b.requests.len()));
    let mut rest = vec![];
    // A line cut in the middle of a character is read when its end arrives.
    let line = "{\"ev\":\"node\",\"id\":\"x\",\"text\":\"é\"}\n".as_bytes();
    let half = line.iter().position(|&b| b > 127).unwrap() + 1;
    assert!(read_events(&line[..half], &mut rest).is_empty());
    assert_eq!(read_events(&line[half..], &mut rest)[0].text.as_ref(), "é");
    assert!(read_events(b"not json\n{\"ev\":1}\n", &mut rest).is_empty());
}

#[test]
fn only_the_newest_run_of_a_file_is_shown() {
    let mut two = events("{\"ev\":\"run\",\"t\":1}\n{\"ev\":\"node\",\"t\":1,\"id\":\"o\",\"text\":\"old\"}\n");
    two.extend(demo());
    let m = Model::fold(&two, f64::INFINITY);
    assert!(m.nodes.iter().all(|n| n.text.as_ref() != "old"));
}

#[test]
fn the_axis_shortens_empty_time_and_leads_back() {
    let m = Model::fold(&demo(), f64::INFINITY);
    let a = Axis::new(&m, m.last);
    assert_eq!(a.cuts.len(), 1);
    assert_eq!((a.place(m.start), a.place(m.last + 99.0)), (0.0, 1.0));
    for r in &m.requests {
        let t = r.from;
        assert!((a.moment(a.place(t)) - t).abs() < 0.01);
    }
}

#[test]
fn the_cache_split_sums_up_to_the_boundary() {
    let m = Model::fold(&demo(), f64::INFINITY);
    let r = m.requests.iter().position(|r| sort_of(r) == Sort::Cached).unwrap();
    let s: Vec<Split> = m.split(r).into_iter().map(|s| s.1).collect();
    assert_eq!(s, [Split::Reused, Split::Partly, Split::Fresh]);
}

#[test]
fn shared_words_end_at_a_word() {
    let s = |v: &[&str]| shared_words(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    assert_eq!(s(&["Look at é one", "Look at é two"]), "Look at é ".len());
    assert_eq!(s(&["same words", "same wards"]), "same ".len());
    assert_eq!(s(&["alone"]), 0);
    assert_eq!(s(&["a", ""]), 0);
}

#[test]
fn a_slow_request_and_a_failure_are_named_in_the_headline() {
    let mut a = app(demo());
    let m = Model::fold(&demo(), f64::INFINITY);
    let slow = m.requests.iter().max_by(|a, b| (a.to.unwrap() - a.from).total_cmp(&(b.to.unwrap() - b.from))).unwrap();
    a.show_at(slow.from + 14.0 - m.start);
    let s = frame(&mut a, 170, 50, m.last);
    assert!(s.contains(&format!("#{} takes 14 s so far", slow.rid)), "{s}");
    assert!(s.contains("1 running") && s.contains("1 failed and sent again"), "{s}");
}

#[test]
fn a_file_nobody_writes_to_is_not_live() {
    let e: Vec<Event> = demo().into_iter().filter(|e| !(e.ev == "req_end" && e.rid > 20)).collect();
    let end = e.iter().map(|e| e.t).fold(0.0, f64::max);
    let mut a = app(e);
    assert!(a.moving(end + 1.0));
    assert!(!a.moving(end + 9999.0));
    let still = frame(&mut a, 170, 50, end + 9999.0);
    // On top, below the timeline and beside the tree.
    assert_eq!(still.matches("never ended").count(), 3, "{still}");
    assert!(!still.contains("writing") && !still.contains("so far"), "{still}");
    // Nothing turns either.
    a.tick(0.1);
    assert_eq!(frame(&mut a, 170, 50, end + 9999.0), still);
}

#[test]
fn a_run_between_two_requests_has_not_ended() {
    let mut a = app(events(LOOKS));
    let top = |a: &mut App, now: f64| frame(a, 160, 45, now).lines().next().unwrap().to_string();
    assert!(top(&mut a, 60.0).contains("nothing running · 0:02"));
    assert!(top(&mut a, 9999.0).contains("ended 0:02"));
    a.feed(events("{\"ev\":\"req_start\",\"t\":60,\"rid\":3,\"kind\":\"gen\",\"node\":\"a1\"}\n"));
    assert!(top(&mut a, 61.0).contains("live 1:01"));
}

#[test]
fn a_narrow_window_keeps_the_time_and_drops_the_state() {
    let mut a = app(events(LOOKS));
    let top = |a: &mut App, w: u16| frame(a, w, 24, 60.0).lines().next().unwrap().trim_matches(['"', ' ']).to_string();
    let wide = top(&mut a, 36);
    assert!(wide.ends_with("  nothing running · 0:02"), "{wide:?}");
    for w in [35, 30, 24, 20] {
        let line = top(&mut a, w);
        assert!(line.starts_with("swarmrib ") && line.ends_with(" 0:02") && !line.contains("running"), "{w}: {line}");
    }
}

#[test]
fn no_size_and_no_moment_breaks_a_frame() {
    let last = demo().last().unwrap().t;
    for (w, h) in [(1, 1), (1, 40), (4, 40), (5, 3), (7, 20), (20, 8), (40, 12), (59, 20), (61, 20), (90, 24), (160, 45), (300, 90)] {
        for at in [0.0, 0.05, 3.0, 8.0, 25.0, 40.0, 500.0] {
            let mut a = app(demo());
            frame(&mut a, w, h, last);
            a.show_at(at);
            frame(&mut a, w, h, last);
            for (x, y) in [(0, 0), (w / 2, h / 4), (w - 1, h - 1), (w / 2, 4)] {
                use ratatui::crossterm::event::*;
                for kind in [MouseEventKind::Moved, MouseEventKind::Down(MouseButton::Left)] {
                    a.mouse(MouseEvent { kind, column: x, row: y, modifiers: KeyModifiers::NONE });
                    frame(&mut a, w, h, last);
                }
            }
        }
    }
    frame(&mut app(vec![]), 80, 24, 0.0);
    frame(&mut app(events("{\"ev\":\"run\",\"t\":5}\n")), 80, 24, 9.0);
    // One request without a length, at a node nobody wrote.
    frame(&mut app(events("{\"ev\":\"req_end\",\"t\":5,\"rid\":1,\"kind\":\"gen\",\"node\":\"?\"}\n")), 80, 24, 9.0);
}

#[test]
fn keys_walk_through_requests_and_the_tree() {
    use ratatui::crossterm::event::{KeyCode, KeyEvent};
    let mut a = app(demo());
    let m = Model::fold(&demo(), f64::INFINITY);
    assert_eq!(a.pick.request, Some(m.requests.len() - 1));
    let mut press = |c: KeyCode| {
        assert!(a.key(KeyEvent::from(c)));
        a.pick
    };
    assert_eq!(press(KeyCode::Left).request, Some(m.requests.len() - 2));
    let failed = press(KeyCode::Char('x')).request.unwrap();
    assert!(m.requests[failed].error.is_some());
    let best = press(KeyCode::Char('b')).node.unwrap();
    assert_eq!(m.nodes[best].score, Some(0.97));
    let rows = tree_rows(&m, false);
    let i = rows.iter().position(|r| r.node == best).unwrap();
    assert_eq!(press(KeyCode::Down).node, Some(rows[i + 1].node));
}

#[test]
fn several_nodes_can_share_the_best_score_but_collected_ones_do_not_count() {
    let mut a = app(events(LOOKS));
    a.feed(events(
        r#"{"ev":"score","t":3,"id":"a1","score":1.0}
{"ev":"score","t":3,"id":"a2","score":1.0}
"#,
    ));
    let s = frame(&mut a, 160, 45, 3.0);
    assert!(s.contains("best ★1 shared by 2 nodes") && s.contains("★ cats") && s.contains("★ dogs"), "{s}");
    a.key(ratatui::crossterm::event::KeyCode::Char('b').into());
    assert_eq!(a.pick.node, Some(3));
    a.feed(events(
        r#"{"ev":"score","t":4,"id":"a2","score":2.0}
{"ev":"gc","t":4,"ids":["a2"]}
"#,
    ));
    let s = frame(&mut a, 160, 45, 4.0);
    assert!(s.contains("best ★1 cats") && s.contains("★ cats") && !s.contains("★ dogs"), "{s}");
}

#[test]
fn a_best_score_on_a_node_no_request_wrote_is_named_by_its_text() {
    let mut a = app(events(LOOKS));
    a.feed(events("{\"ev\":\"score\",\"t\":3,\"id\":\"u2\",\"score\":0.5}\n"));
    let s = frame(&mut a, 160, 45, 3.0);
    assert!(s.contains("best ★0.5 Look at dogs"), "{s}");
}

#[test]
fn a_replay_runs_to_the_end_and_keeps_every_lane_in_its_place() {
    let mut a = app(demo());
    let last = demo().last().unwrap().t;
    let row = |s: &str, w: &str| s.lines().skip(3).position(|l| l.contains(w));
    let end = frame(&mut a, 170, 50, last);
    a.replay();
    let mut seen = 0;
    for _ in 0..400 {
        a.tick(0.05);
        let now = frame(&mut a, 170, 50, last);
        if let Some(y) = row(&now, "the inner loop") {
            seen += 1;
            assert_eq!(Some(y), row(&end, "the inner loop"));
        }
    }
    assert!(seen > 100);
    assert!(!a.moving(last));
    assert_eq!(frame(&mut a, 170, 50, last), end);
}

#[test]
fn a_replay_keeps_its_moment_when_the_run_grows() {
    let mut a = app(events(
        r#"{"ev":"run","t":0}
{"ev":"req_start","t":0,"rid":1,"kind":"gen"}
{"ev":"req_end","t":100,"rid":1,"kind":"gen"}
"#,
    ));
    a.replay();
    a.tick(2.0);
    assert!(frame(&mut a, 160, 45, 100.0).contains("▶ replay 0:14"));
    a.feed(events(
        r#"{"ev":"req_start","t":100,"rid":2,"kind":"gen"}
{"ev":"req_end","t":160,"rid":2,"kind":"gen"}
"#,
    ));
    frame(&mut a, 160, 45, 160.0);
    a.tick(0.0);
    assert!(frame(&mut a, 160, 45, 160.0).contains("▶ replay 0:14"));
}

#[test]
fn many_branches_fit_at_half_height() {
    let mut s = String::from("{\"ev\":\"run\",\"t\":0}\n{\"ev\":\"node\",\"t\":0,\"id\":\"u\",\"text\":\"q\"}\n");
    for i in 0..64 {
        s += &format!("{{\"ev\":\"node\",\"t\":1,\"id\":\"u{i}\",\"parent\":\"u\",\"text\":\"try {i}\"}}\n{{\"ev\":\"req_start\",\"t\":1,\"rid\":{i},\"kind\":\"gen\",\"node\":\"u{i}\"}}\n");
        s += &format!("{{\"ev\":\"req_end\",\"t\":{},\"rid\":{i},\"kind\":\"gen\",\"node\":\"u{i}\"}}\n", 2 + i % 7);
    }
    let mut a = app(events(&s));
    let out = frame(&mut a, 160, 70, 9.0);
    assert_eq!(out.lines().filter(|l| l.contains('▀')).count(), 33, "{out}");
    assert!(!out.contains("of 65"), "{out}");
    // At half height the last branch occupies the top half of the final row.
    let out = frame(&mut a, 160, 20, 9.0);
    assert!(out.contains("lanes 53–65 of 65"), "{out}");
    click(&mut a, 30, 9);
    assert_eq!(a.pick.request, Some(63));
    a.feed(events("{\"ev\":\"run\",\"t\":10}\n"));
    assert!(frame(&mut a, 160, 20, 10.0).contains("waiting for the first request"));
    click(&mut a, 30, 9);
    assert_eq!(a.pick.request, None);
}

fn click(a: &mut App, column: u16, row: u16) {
    use ratatui::crossterm::event::*;
    a.mouse(MouseEvent { kind: MouseEventKind::Down(MouseButton::Left), column, row, modifiers: KeyModifiers::NONE });
}

#[test]
fn mouse_uses_the_painted_request_even_when_an_earlier_bar_overlaps() {
    let mut a = app(events(
        r#"{"ev":"run","t":0}
{"ev":"req_start","rid":1,"kind":"warm","t":0}
{"ev":"req_start","rid":2,"kind":"gen","t":2}
{"ev":"req_end","rid":2,"kind":"gen","t":4}
{"ev":"req_end","rid":1,"kind":"warm","t":10}
"#,
    ));
    frame(&mut a, 160, 45, 10.0);
    click(&mut a, 70, 3);
    assert_eq!(a.pick.request, Some(1));
    assert!(frame(&mut a, 160, 45, 10.0).contains("#2 wrote"));
    a.replay();
    click(&mut a, 70, 3); // A queued click before the next draw has no valid hit map.
    assert_eq!(a.pick.request, Some(0));
}

#[test]
fn a_backwards_clock_does_not_move_a_request_to_another_lane_in_replay() {
    let mut a = app(events(
        r#"{"ev":"run","t":10}
{"ev":"req_start","rid":1,"kind":"gen","t":12}
{"ev":"req_start","rid":2,"kind":"gen","t":11}
{"ev":"req_end","rid":2,"kind":"gen","t":10}
{"ev":"req_end","rid":1,"kind":"gen","t":NaN}
"#,
    ));
    a.show_at(1.5);
    assert_eq!(a.pick.request, None);
    a.show_at(2.0);
    assert!(frame(&mut a, 160, 45, 12.0).contains("1 running"));
    assert_eq!(a.pick.request, Some(1));
    let mut instant = app(events("{\"ev\":\"req_end\",\"t\":0,\"rid\":1}\n"));
    instant.replay();
    instant.tick(0.02);
    assert!(!instant.moving(1.0));
}

#[test]
fn a_long_model_name_ends_before_the_clock() {
    let mut a = app(events(
        r#"{"ev":"run","t":0,"backend":"openai","model":"/srv/models/a-model-with-a-long-name-q4_k_m.gguf"}
{"ev":"req_start","t":0,"rid":1,"kind":"gen"}
{"ev":"req_end","t":5,"rid":1,"kind":"gen"}
"#,
    ));
    let s = frame(&mut a, 60, 24, 9999.0);
    assert!(s.lines().next().unwrap().contains("…  ended 0:05"), "{s}");
}

#[test]
fn the_footer_says_what_space_does_next() {
    let mut a = app(demo());
    let last = demo().last().unwrap().t;
    assert!(frame(&mut a, 170, 50, last).contains("space replay"));
    a.replay();
    a.tick(1.0);
    assert!(frame(&mut a, 170, 50, last).contains("space pause"));
    a.key(ratatui::crossterm::event::KeyCode::Char(' ').into());
    assert!(frame(&mut a, 170, 50, last).contains("space resume"));
}

#[test]
fn a_failed_warmup_followed_by_generation_is_not_a_retry() {
    let mut a = app(events(
        r#"{"ev":"node","t":0,"id":"q","text":"question"}
{"ev":"req_end","rid":1,"kind":"warm","node":"q","t":1,"error":"lost"}
{"ev":"req_end","rid":2,"kind":"gen","node":"q","t":2}
"#,
    ));
    let s = frame(&mut a, 160, 45, 2.0);
    assert!(s.contains("1 failed") && !s.contains("sent again"), "{s}");
}

#[test]
fn duplicate_answers_keep_the_previous_writer_as_the_origin_of_earlier_requests() {
    let m = Model::fold(
        &events(
            r#"{"ev":"node","id":"q","text":"question"}
{"ev":"node","id":"a","text":"answer","parent":"q"}
{"ev":"req_end","rid":1,"node":"q","child":"a"}
{"ev":"req_start","rid":2,"node":"a"}
{"ev":"req_end","rid":3,"node":"q","child":"a"}
{"ev":"req_start","rid":4,"node":"a"}
"#,
        ),
        f64::INFINITY,
    );
    assert_eq!(m.nodes[1].made_by, Some(2));
    assert_eq!(m.origin(1), Some(0));
    assert_eq!(m.origin(3), Some(2));
    let l = lanes(&m);
    assert_eq!(l[1].requests, [0, 1]);
    assert_eq!(l[2].requests, [2, 3]);
}

#[test]
fn a_rewind_keeps_its_origin_when_the_same_answer_is_written_again() {
    let m = Model::fold(
        &events(
            r#"{"ev":"node","id":"q","text":"question"}
{"ev":"node","id":"a","text":"one two","parent":"q"}
{"ev":"node","id":"p","text":"one","parent":"q","partial":true}
{"ev":"req_end","rid":1,"node":"q","child":"a"}
{"ev":"req_start","rid":2,"node":"p"}
{"ev":"req_end","rid":3,"node":"q","child":"a"}
{"ev":"req_start","rid":4,"node":"p"}
"#,
        ),
        f64::INFINITY,
    );
    assert_eq!(m.origin(1), Some(0));
    assert_eq!(m.origin(3), Some(2));
}

#[test]
fn long_unicode_spans_and_extreme_counts_still_show_the_reply() {
    let reply = "界".repeat(2500);
    let mut a = app(events(&format!(
        r#"{{"ev":"node","id":"q","text":"q","chars":18446744073709551615}}
{{"ev":"node","id":"a","text":"{reply}","parent":"q","role":"assistant"}}
{{"ev":"req_end","node":"q","rid":1,"kind":"gen","child":"a","usage":{{"prompt_tokens":18446744073709551615}}}}
{{"ev":"req_end","node":"a","rid":2,"kind":"gen","usage":{{"prompt_tokens":18446744073709551615,"cached_tokens":18446744073709551615}}}}
"#
    )));
    assert!(frame(&mut a, 160, 45, 0.0).lines().filter(|s| s.contains("界界")).count() > 3);
    // The pane shows the first 6,000 bytes and says how much is missing.
    assert!(frame(&mut a, 160, 120, 0.0).contains("… 500 more characters"));
}

#[test]
fn tail_follows_replacements_and_discards_the_previous_partial_line() {
    use std::fs;
    use std::io::Write;
    let path = std::env::temp_dir().join(format!("swarmrib-view-{}-tail.jsonl", std::process::id()));
    let mut source = crate::Source { path: path.clone(), ..Default::default() };
    let mut a = app(vec![]);
    let line = |rid| format!("{{\"ev\":\"req_end\",\"rid\":{rid},\"kind\":\"gen\"}}\n");
    fs::write(&path, line(1)).unwrap();
    source.read(&mut a).unwrap();
    assert!(frame(&mut a, 160, 45, 0.0).contains("#1 wrote"));
    fs::write(&path, line(2)).unwrap();
    source.read(&mut a).unwrap();
    assert!(frame(&mut a, 160, 45, 0.0).contains("#2 wrote"));
    fs::write(&path, "{\"ev\":").unwrap();
    source.read(&mut a).unwrap();
    assert_eq!(a.pick.request, None);
    let replacement = path.with_extension("replacement");
    fs::write(&replacement, line(3)).unwrap();
    fs::rename(&replacement, &path).unwrap();
    source.read(&mut a).unwrap();
    assert!(frame(&mut a, 160, 45, 0.0).contains("#3 wrote"));
    fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(line(4).as_bytes()).unwrap();
    source.read(&mut a).unwrap();
    assert_eq!(a.pick.request, Some(1));
    // A write that only moved the time of the file must not start the view again.
    a.key(ratatui::crossterm::event::KeyCode::Left.into());
    fs::File::options().write(true).open(&path).unwrap().set_modified(std::time::SystemTime::UNIX_EPOCH).unwrap();
    source.read(&mut a).unwrap();
    fs::remove_file(path).unwrap();
    assert_eq!(a.pick.request, Some(0));
}

#[test]
fn only_a_missing_file_is_waited_for() {
    let missing = std::env::temp_dir().join(format!("swarmrib-view-{}-missing", std::process::id()));
    for file in [missing.join("events.jsonl"), missing.clone()] {
        assert_eq!(crate::find(Some(file.clone()), true), Ok(file.clone()));
        assert!(crate::find(Some(file), false).unwrap_err().ends_with("does not exist"));
    }
    for folder in [missing.join(""), missing.with_extension("d").join("")] {
        assert!(crate::find(Some(folder), true).unwrap_err().starts_with("no events*.jsonl in"));
    }
}

#[test]
fn branches_keep_their_names_in_a_window_of_usual_size() {
    let last = demo().last().unwrap().t;
    for h in [32, 34, 40, 50] {
        let s = frame(&mut app(demo()), 120, h, last);
        assert!(s.contains("the memory layout") && s.contains("the output encoder"), "{h} rows: {s}");
        assert!(s.contains("against the old program") && s.contains("wrote"), "{h} rows: {s}");
    }
}
