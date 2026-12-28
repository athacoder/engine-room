//! The rules of the engine, on a tiny model with random weights. "Same" always means: same tokens, and same
//! fingerprints of all scores.

use engine_room::bugs::Bug;
use engine_room::engine::{Counts, Request, Token};
use engine_room::gpu::Gpu;
use engine_room::guess::Guesser;
use engine_room::model::{Ask, Limits, Model, Pick, ROWS, Row};
use engine_room::tiny::{self, Found, Random};

/// The plainest way to answer: read the whole text again for every token, with nothing kept from before.
fn from_scratch(m: &Model, r: &Request) -> Vec<Token> {
    let table: Vec<u32> = (0..32).collect();
    let (mut text, mut out) = (r.prompt.clone(), Vec::new());
    while out.len() < r.most {
        let ask = Ask { seed: r.seed, pos: text.len() as i32, target: -1, heat: r.heat, min_p: r.min_p };
        let mut last: Vec<Pick> = Vec::new();
        for (c, part) in text.chunks(ROWS).enumerate() {
            let row = |(i, &token): (usize, &u32)| {
                let pos = c * ROWS + i;
                Row { token, pos, turn: pos, table: 0, ask: (pos + 1 == text.len()).then_some(ask) }
            };
            last = m.step(&part.iter().enumerate().map(row).collect::<Vec<_>>(), &[&table]);
        }
        let p = last[0];
        text.push(p.token);
        out.push(Token { token: p.token, logprob: p.logprob, lead: p.top - p.second, print: p.print });
        if r.stop.contains(&p.token) {
            break;
        }
    }
    out
}

#[test]
fn cache_changes_nothing() {
    let gpu = Gpu::new().unwrap();
    let mut r = Random(1);
    let mut e = tiny::engine(&gpu, 64, 1, Guesser::None, None);
    let plain = tiny::model(&gpu, Limits { pages: 32, span: 512, crowd: 1, ..Limits::default() }, 1);
    let mut different = std::collections::HashSet::new();
    for _ in 0..20 {
        let ask = tiny::request(&mut r, 200);
        let wrote = e.run(vec![ask.clone()]).unwrap().remove(0);
        assert_eq!(wrote, from_scratch(&plain, &ask));
        different.extend(wrote.iter().map(|t| t.token));
    }
    assert!(different.len() > 50, "the tiny model must not repeat itself, or these tests prove nothing");
}

fn crowd(kind: &str) -> Counts {
    let mut found = Found::default();
    let seeds = tiny::CROWDS.into_iter().find(|c| c.0 == kind).unwrap();
    tiny::crowds(&Gpu::new().unwrap(), seeds, None, &mut found).unwrap();
    println!("{kind}: {:?}", found.counts);
    assert!(found.bits.is_none() && found.books.is_none(), "{:?} {:?}", found.bits, found.books);
    found.counts
}

#[test]
fn a_crowd_changes_nothing() {
    let c = crowd("none");
    assert!(c.evicted > 50 && c.shared > 1000);
}

fn with_small_model(kind: &str) -> f64 {
    let c = crowd(kind);
    assert!(c.guessed > 500 && c.evicted > 20);
    c.accepted as f64 / c.guessed as f64
}

#[test]
fn right_guesses_change_nothing() {
    assert!(with_small_model("right") > 0.95);
}

#[test]
fn wrong_guesses_change_nothing() {
    assert!(with_small_model("wrong") < 0.2);
}

#[test]
fn a_small_model_without_room_changes_nothing() {
    with_small_model("no room");
}

#[test]
fn repeating_changes_nothing() {
    assert!(crowd("lookup").guessed > 100);
}

/// None of the study's checks noticed `no-parent`: it needs two readers with the same question, and the second one
/// asking again. This is that case.
#[test]
fn a_page_belongs_to_what_came_before_it() {
    let gpu = Gpu::new().unwrap();
    let ask = |reader: u32| {
        let prompt = (0..60).map(|i| if i < 16 { reader } else { 100 + i }).collect();
        Request { prompt, most: 8, heat: 0.0, min_p: 0.0, seed: 0, stop: Vec::new() }
    };
    let again = |bug| {
        let mut e = tiny::engine(&gpu, 64, 1, Guesser::None, bug);
        let mut out = [1, 2, 2].map(|reader| e.run(vec![ask(reader)]).unwrap().remove(0));
        assert!(e.counts.shared > 0);
        let last = std::mem::take(&mut out[2]);
        last == out[1]
    };
    assert!(again(None));
    assert!(!again(Some(Bug::NoParent)), "the planted mistake does no harm");
}

#[test]
fn chance_follows_the_scores() {
    let gpu = Gpu::new().unwrap();
    let m = tiny::model(&gpu, Limits { pages: 4, span: 64, crowd: 1, ..Limits::default() }, 1);
    let (n, heat) = (200_000usize, 0.8f32);
    let mut count = vec![0usize; tiny::SHAPE.vocab];
    let mut scores = Vec::new();
    for c in 0..n / 48 {
        let row = |i: usize| {
            let ask = Ask { seed: (c * 48 + i) as u64, pos: 7, target: -1, heat, min_p: 0.02 };
            Row { token: 5, pos: 0, turn: 0, table: 0, ask: Some(ask) }
        };
        m.step(&(0..48).map(row).collect::<Vec<_>>(), &[&[0]]).iter().for_each(|p| count[p.token as usize] += 1);
        if c == 0 {
            scores = m.scores(0);
        }
    }
    let n = (n / 48 * 48) as f64;
    let top = scores.iter().cloned().fold(f32::MIN, f32::max);
    let share: Vec<f64> = scores.iter().map(|s| (((s - top) / heat) as f64).exp()).map(|p| if p < 0.02 { 0.0 } else { p }).collect();
    let all: f64 = share.iter().sum();
    let (mut chi, mut kinds) = (0.0, 0);
    for (p, c) in share.iter().zip(&count) {
        if *p == 0.0 {
            assert_eq!(*c, 0, "a token below the limit was chosen");
        } else {
            let want = n * p / all;
            chi += (*c as f64 - want).powi(2) / want;
            kinds += 1;
        }
    }
    let free = (kinds - 1) as f64;
    println!("chi square {chi:.1} for {free} degrees of freedom");
    assert!(kinds > 5 && (chi - free) / (2.0 * free).sqrt() < 4.0);
}
