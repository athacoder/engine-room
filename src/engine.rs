//! Serves many requests with one model. Each step takes some tokens from every request: words of a prompt
//! still to be read, the last word of a text, guesses. What a request gets back never depends on the others.

use crate::bugs::Bug;
use crate::guess::{Guesser, View};
use crate::model::{ASKS, Ask, Model, PAGE, Pick, ROWS, Row};
use crate::pages::Pages;
use std::collections::VecDeque;

#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: Vec<u32>,
    /// Most tokens to write.
    pub most: usize,
    /// 0 always takes the best token. Higher values take more chances.
    pub heat: f32,
    /// Tokens less likely than this share of the best one are never taken.
    pub min_p: f32,
    pub seed: u64,
    pub stop: Vec<u32>,
}

/// One written token, with proof of the scores behind it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Token {
    pub token: u32,
    pub logprob: f32,
    /// How far the best score was ahead of the second.
    pub lead: f32,
    pub print: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Stop,
    Length,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Token(u64, Token),
    Done(u64, End),
}

struct Seq {
    id: u64,
    ask: Request,
    tokens: Vec<u32>,
    /// How many tokens have valid keys and values.
    cached: usize,
    pages: Vec<u32>,
    /// Names of the full pages, in order.
    names: Vec<u64>,
    /// How many guesses to ask for next time.
    guesses: usize,
    // state of planted mistakes
    shift: usize,
    turned: bool,
    hole: Option<usize>,
}

/// What one request did in one step, for the site and for speed reports.
#[derive(Clone, Debug)]
pub struct Did {
    pub id: u64,
    /// Tokens read again or for the first time, without guesses.
    pub fed: usize,
    pub guessed: Vec<u32>,
    pub accepted: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Counts {
    pub steps: u64,
    pub rows: u64,
    pub guessed: u64,
    pub accepted: u64,
    pub evicted: u64,
    pub shared: u64,
}

pub struct Engine {
    pub model: Model,
    pub pages: Pages,
    pub guesser: Guesser,
    /// Most guesses per request and step.
    pub reach: usize,
    pub bug: Option<Bug>,
    pub counts: Counts,
    /// What the last step did, request by request.
    pub did: Vec<Did>,
    waiting: VecDeque<Seq>,
    running: Vec<Seq>,
    next: u64,
}

struct Plan {
    seq: usize,
    fed: usize,
    guessed: Vec<u32>,
    asks: bool,
}

impl Engine {
    pub fn new(model: Model, guesser: Guesser, reach: usize) -> Engine {
        assert!(reach < ROWS / 2);
        Engine {
            pages: Pages::new(model.pages),
            model,
            guesser,
            reach,
            bug: None,
            counts: Counts::default(),
            did: Vec::new(),
            waiting: VecDeque::new(),
            running: Vec::new(),
            next: 0,
        }
    }

    /// Switches a planted mistake on. Mistakes inside kernels are chosen when the model is built.
    pub fn plant(&mut self, bug: Option<Bug>) {
        self.bug = bug;
        self.pages.bug = bug;
    }

    pub fn add(&mut self, ask: Request) -> Result<u64, String> {
        let longest = ask.prompt.len() + ask.most;
        if ask.prompt.is_empty() || ask.most == 0 {
            return Err("a request needs at least one token to read and one to write".into());
        }
        if longest > self.model.span || (longest + self.reach).div_ceil(PAGE) > self.pages.total() {
            return Err(format!("{longest} tokens are more than this engine has room for"));
        }
        if let Some(t) = ask.prompt.iter().find(|&&t| t as usize >= self.model.shape.vocab) {
            return Err(format!("there is no token {t}"));
        }
        let id = self.next;
        self.next += 1;
        self.waiting.push_back(Seq {
            id,
            tokens: ask.prompt.clone(),
            ask,
            cached: 0,
            pages: Vec::new(),
            names: Vec::new(),
            guesses: self.reach.min(4),
            shift: 0,
            turned: false,
            hole: None,
        });
        Ok(id)
    }

    pub fn cancel(&mut self, id: u64) {
        self.waiting.retain(|s| s.id != id);
        if let Some(i) = self.running.iter().position(|s| s.id == id) {
            let s = self.running.remove(i);
            self.leave(s);
        }
    }

    pub fn busy(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    pub fn load(&self) -> (usize, usize) {
        (self.running.len(), self.waiting.len())
    }

    /// The pages each running request holds, in order.
    pub fn held(&self) -> Vec<(u64, Vec<u32>)> {
        self.running.iter().map(|s| (s.id, s.pages.clone())).collect()
    }

    pub fn check(&self) -> Result<(), String> {
        self.pages.check(self.running.iter().map(|s| &s.pages[..]))
    }

    fn leave(&mut self, s: Seq) {
        s.pages.iter().for_each(|&p| self.pages.release(p));
        self.guesser.forget(s.id);
    }

    fn admit(&mut self) {
        while self.running.len() < self.model.crowd {
            let Some(s) = self.waiting.front() else { return };
            // Room for the whole text so far, or it would be pushed out again at once.
            if self.pages.available() < s.tokens.len().div_ceil(PAGE) + 1 && !self.running.is_empty() {
                return;
            }
            let mut s = self.waiting.pop_front().unwrap();
            // The last token must run in any case: its scores choose the next one.
            for words in s.tokens[..s.tokens.len() - 1].chunks_exact(PAGE) {
                let before = s.names.last().copied().unwrap_or(0);
                let Some((page, name)) = self.pages.share(before, words) else { break };
                s.pages.push(page);
                s.names.push(name);
                s.cached += PAGE;
                self.counts.shared += PAGE as u64;
            }
            if self.bug == Some(Bug::NoCopy) {
                let before = s.names.last().copied().unwrap_or(0);
                let rest = &s.tokens[s.cached..s.tokens.len() - 1];
                if let Some((page, n)) = self.pages.share_part(before, rest) {
                    s.pages.push(page);
                    s.cached += n;
                }
            }
            self.running.push(s);
        }
    }

    /// Makes sure request `i` has pages for `length` tokens. The youngest request makes room if there is none.
    /// Returns false if that was request `i` itself.
    fn room(&mut self, i: usize, length: usize) -> bool {
        while self.running[i].pages.len() * PAGE < length {
            if let Some(p) = self.pages.take() {
                self.running[i].pages.push(p);
                continue;
            }
            let mut s = self.running.pop().expect("a lone request always fits");
            for p in s.pages.drain(..) {
                self.pages.release(p);
            }
            self.guesser.forget(s.id);
            if self.bug == Some(Bug::EvictionHole) {
                s.hole = Some(s.tokens.len() / 2);
            }
            (s.cached, s.shift) = (0, 0);
            s.names.clear();
            self.waiting.push_front(s);
            self.counts.evicted += 1;
            if i == self.running.len() {
                return false;
            }
        }
        true
    }

    fn guesses(&mut self) -> Vec<Vec<u32>> {
        let reach = self.reach;
        let views: Vec<View> = self
            .running
            .iter()
            .map(|s| {
                let ready = s.cached + 1 == s.tokens.len();
                let left = s.ask.prompt.len() + s.ask.most - s.tokens.len() - 1;
                let ask = Ask { seed: s.ask.seed, pos: s.tokens.len() as i32, target: -1, heat: s.ask.heat, min_p: s.ask.min_p };
                View { id: s.id, tokens: &s.tokens, count: if ready { left.min(reach).min(s.guesses) } else { 0 }, ask }
            })
            .collect();
        self.guesser.guess(&views)
    }

    /// Moves every request on by one step, and tells what came out.
    pub fn step(&mut self) -> Vec<Event> {
        self.admit();
        self.did.clear();
        if self.running.is_empty() {
            return Vec::new();
        }
        self.counts.steps += 1;
        let mut guesses = self.guesses();
        let (mut left, mut asks) = (ROWS, ASKS);
        let mut plans: Vec<Plan> = Vec::new();
        let mut i = 0;
        while i < self.running.len() && left > 0 && asks > 0 {
            let s = &self.running[i];
            let fed = (s.tokens.len() - s.cached).min(left);
            let last = s.cached + fed == s.tokens.len();
            let mut guessed = std::mem::take(&mut guesses[i]);
            guessed.truncate(if last { (left - fed).min(asks - 1) } else { 0 });
            let length = s.cached + fed + guessed.len() + s.shift;
            if !self.room(i, length) {
                break;
            }
            left -= fed + guessed.len();
            asks -= if last { 1 + guessed.len() } else { 0 };
            plans.push(Plan { seq: i, fed, guessed, asks: last });
            i += 1;
        }
        let mut rows = Vec::new();
        for p in &plans {
            let s = &mut self.running[p.seq];
            let end = s.tokens.len();
            for (n, at) in (s.cached..s.cached + p.fed + p.guessed.len()).enumerate() {
                let token = if at < end { s.tokens[at] } else { p.guessed[at - end] };
                let mut noise = at + 1;
                match self.bug {
                    Some(Bug::NoiseOfStep) => noise = end,
                    Some(Bug::NoiseOfClock) => noise = self.counts.steps as usize,
                    _ => {}
                }
                // a guess is scored too, so that a report can say how likely the main model found it
                let target = if n + 1 >= p.fed { p.guessed.get(n + 1 - p.fed).map_or(-1, |&g| g as i32) } else { -1 };
                let ask = Ask { seed: s.ask.seed, pos: noise as i32, target, heat: s.ask.heat, min_p: s.ask.min_p };
                if s.hole == Some(at) {
                    s.hole = None;
                    if at + 1 < end {
                        continue;
                    }
                }
                rows.push(Row {
                    token,
                    pos: at + s.shift,
                    turn: at + s.shift + s.turned as usize,
                    table: p.seq,
                    ask: (p.asks && at + 1 >= end).then_some(ask),
                });
            }
            s.turned = false;
        }
        self.counts.rows += rows.len() as u64;
        let tables: Vec<&[u32]> = self.running.iter().map(|s| &s.pages[..]).collect();
        let picks = if rows.is_empty() { Vec::new() } else { self.model.step(&rows, &tables) };
        self.finish(plans, picks)
    }

    fn finish(&mut self, plans: Vec<Plan>, picks: Vec<Pick>) -> Vec<Event> {
        let mut events = Vec::new();
        let mut done = Vec::new();
        let mut at = 0;
        let mut spans: Vec<(usize, usize)> = plans
            .iter()
            .map(|p| {
                let n = if p.asks { 1 + p.guessed.len() } else { 0 };
                at += n;
                (at - n, n)
            })
            .collect();
        if self.bug == Some(Bug::SwappedAnswers) && plans.iter().any(|p| !p.asks) {
            let asking: Vec<usize> = (0..plans.len()).filter(|&i| spans[i].1 == 1).collect();
            if let [.., a, b] = asking[..] {
                spans.swap(a, b);
            }
        }
        for (p, (from, n)) in plans.into_iter().zip(spans) {
            let s = &mut self.running[p.seq];
            if !p.asks {
                s.cached += p.fed;
                Self::publish(&mut self.pages, s);
                self.did.push(Did { id: s.id, fed: p.fed, guessed: Vec::new(), accepted: 0 });
                continue;
            }
            let mut end = None;
            let mut accepted = 0;
            for (j, pick) in picks[from..from + n].iter().enumerate() {
                let guess = p.guessed.get(j).copied();
                let mut token = pick.token;
                match (self.bug, guess) {
                    (Some(Bug::LastGuessFree), Some(g)) if j + 1 == p.guessed.len() => token = g,
                    (Some(Bug::NearlyRight), Some(g)) if pick.target > pick.logprob - NEARLY => token = g,
                    _ => {}
                }
                s.tokens.push(token);
                events.push(Event::Token(s.id, Token { token, logprob: pick.logprob, lead: pick.top - pick.second, print: pick.print }));
                if s.ask.stop.contains(&token) {
                    end = Some(End::Stop);
                } else if s.tokens.len() == s.ask.prompt.len() + s.ask.most {
                    end = Some(End::Length);
                }
                let right = guess == Some(token);
                accepted += right as usize;
                if !right || end.is_some() {
                    break;
                }
            }
            s.cached = s.tokens.len() - 1;
            let rejected = p.guessed.len() - accepted;
            self.counts.guessed += p.guessed.len() as u64;
            self.counts.accepted += accepted as u64;
            // Guess further after a full hit, less far after a miss. This changes speed only.
            if !p.guessed.is_empty() {
                s.guesses = if rejected == 0 { (s.guesses + 1).min(self.reach) } else { (accepted + 1).max(1) };
            }
            if rejected > 0 && end.is_none() {
                match self.bug {
                    Some(Bug::KeepsRejected) if s.cached + s.shift + rejected + 64 < self.model.span => s.shift += rejected,
                    Some(Bug::TurnedOff) => s.turned = true,
                    _ => {}
                }
            }
            // Pages that held only rejected guesses go back.
            let mut need = (s.cached + s.shift).div_ceil(PAGE).max(1);
            if self.bug == Some(Bug::EarlyTrim) && rejected > 0 && s.pages.len() > need && need > 1 {
                need -= 1;
            }
            while s.pages.len() > need {
                self.pages.release(s.pages.pop().unwrap());
            }
            Self::publish(&mut self.pages, s);
            self.did.push(Did { id: s.id, fed: p.fed, guessed: p.guessed, accepted });
            if let Some(why) = end {
                events.push(Event::Done(s.id, why));
                done.push(s.id);
            }
        }
        for id in done {
            self.cancel(id);
        }
        events
    }

    /// Full pages whose words are certain become known to others.
    fn publish(pages: &mut Pages, s: &mut Seq) {
        while s.shift == 0 && (s.names.len() + 1) * PAGE <= s.cached && s.names.len() < s.pages.len() {
            let n = s.names.len();
            let before = s.names.last().copied().unwrap_or(0);
            s.names.push(pages.publish(s.pages[n], before, &s.tokens[n * PAGE..(n + 1) * PAGE]));
        }
    }

    /// Serves these requests until all are done, and returns what each one wrote.
    pub fn run(&mut self, asks: Vec<Request>) -> Result<Vec<Vec<Token>>, String> {
        let first = self.next;
        let mut out = vec![Vec::new(); asks.len()];
        for a in asks {
            self.add(a)?;
        }
        while self.busy() {
            for e in self.step() {
                if let Event::Token(id, t) = e {
                    out[(id - first) as usize].push(t);
                }
            }
        }
        Ok(out)
    }
}

/// For the planted mistake `nearly-right`: how much less likely, in log probability, still counts as right.
const NEARLY: f32 = 0.1;
