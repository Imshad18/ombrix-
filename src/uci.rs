// UCI protocol front end.
use crate::position::*;
use crate::search::*;
use crate::tt::TT;
use crate::types::*;
use std::io::BufRead;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::thread::JoinHandle;

pub const NAME: &str = "Ombrix";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub struct Engine {
    shared: Arc<Shared>,
    threads: Option<Vec<Box<Thread>>>,
    handle: Option<JoinHandle<Vec<Box<Thread>>>>,
    pos: Position,
    hashes: Vec<u64>,
    hash_mb: usize,
    nthreads: usize,
    overhead: u64,
}

fn make_shared(mb: usize, n: usize) -> Arc<Shared> {
    Arc::new(Shared { tt: TT::new(mb), stop: AtomicBool::new(false), nodes: (0..n).map(|_| AtomicU64::new(0)).collect() })
}

impl Engine {
    pub fn new() -> Engine {
        let shared = make_shared(64, 1);
        let threads = vec![Thread::new(0, shared.clone())];
        let pos = Position::startpos();
        Engine { shared, threads: Some(threads), handle: None, hashes: vec![pos.hash], pos, hash_mb: 64, nthreads: 1, overhead: 30 }
    }

    fn wait(&mut self) {
        if let Some(h) = self.handle.take() { self.threads = Some(h.join().unwrap()); }
    }

    fn rebuild(&mut self) {
        self.wait();
        self.shared = make_shared(self.hash_mb, self.nthreads);
        self.threads = Some((0..self.nthreads).map(|i| Thread::new(i, self.shared.clone())).collect());
    }

    fn set_position(&mut self, toks: &[&str]) {
        let i;
        let mut pos;
        if toks.first() == Some(&"startpos") { pos = Position::startpos(); i = 1; }
        else if toks.first() == Some(&"fen") {
            let end = toks.iter().position(|t| *t == "moves").unwrap_or(toks.len());
            match Position::from_fen(&toks[1..end].join(" ")) { Some(p) => pos = p, None => return }
            i = end;
        } else { return; }
        let mut hashes = vec![pos.hash];
        if toks.get(i) == Some(&"moves") {
            for mv in &toks[i + 1..] {
                match pos.parse_move(mv) { Some(m) => { pos.make_move(m); hashes.push(pos.hash); } None => break }
            }
        }
        self.pos = pos; self.hashes = hashes;
    }

    fn go(&mut self, toks: &[&str]) {
        self.wait();
        let mut l = Limits::default();
        let us = self.pos.stm;
        let mut i = 0;
        let num = |i: usize| toks.get(i + 1).and_then(|s| s.parse::<i64>().ok()).unwrap_or(0).max(0) as u64;
        let mut perft = None;
        while i < toks.len() {
            match toks[i] {
                "wtime" if us == WHITE => l.time = Some(num(i)),
                "btime" if us == BLACK => l.time = Some(num(i)),
                "winc" if us == WHITE => l.inc = num(i),
                "binc" if us == BLACK => l.inc = num(i),
                "movestogo" => l.movestogo = Some(num(i).max(1)),
                "movetime" => l.movetime = Some(num(i)),
                "depth" => l.depth = Some(num(i) as i32),
                "nodes" => l.nodes = Some(num(i)),
                "infinite" => l.infinite = true,
                "perft" => perft = Some(num(i) as u32),
                _ => {}
            }
            i += 1;
        }
        if let Some(d) = perft {
            let t = std::time::Instant::now();
            let n = crate::movegen::perft(&self.pos, d.max(1));
            println!("nodes {} time {} ms", n, t.elapsed().as_millis());
            return;
        }
        let mut threads = self.threads.take().unwrap();
        self.shared.stop.store(false, Relaxed);
        self.shared.tt.new_search();
        for n in &self.shared.nodes { n.store(0, Relaxed); }
        let root = self.pos;
        let hashes = self.hashes.clone();
        let overhead = self.overhead;
        let shared = self.shared.clone();
        self.handle = Some(std::thread::Builder::new().stack_size(64 << 20).spawn(move || {
            let mut helpers = threads.split_off(1);
            let mut main = threads.pop().unwrap();
            let mut hs = Vec::new();
            for mut t in helpers.drain(..) {
                let h = hashes.clone();
                hs.push(std::thread::Builder::new().stack_size(64 << 20).spawn(move || {
                    t.game_hashes = h; t.silent = true;
                    let mut hl = l; hl.time = None; hl.movetime = None; hl.nodes = None; hl.soft_nodes = None;
                    t.search(&root, hl, overhead);
                    t
                }).unwrap());
            }
            main.game_hashes = hashes;
            let (mut best, _) = main.search(&root, l, overhead);
            if l.infinite { while !shared.stop.load(Relaxed) { std::thread::sleep(std::time::Duration::from_millis(2)); } }
            shared.stop.store(true, Relaxed);
            let mut all = vec![];
            for h in hs { all.push(h.join().unwrap()); }
            if best.is_null() { if let Some(m) = crate::movegen::legal_moves(&root).as_slice().first() { best = *m; } }
            println!("bestmove {}", best.to_uci(false));
            let mut out = vec![main];
            out.extend(all);
            out
        }).unwrap());
    }

    pub fn run(&mut self) {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let line = match line { Ok(l) => l, Err(_) => break };
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.is_empty() { continue; }
            match toks[0] {
                "uci" => {
                    println!("id name {} {}", NAME, VERSION);
                    println!("id author Shadab");
                    println!("option name Hash type spin default 64 min 1 max 65536");
                    println!("option name Threads type spin default 1 min 1 max 256");
                    println!("option name Move Overhead type spin default 30 min 0 max 5000");
                    if std::env::var("OMBRIX_TUNE").is_ok() {
                        for (i, q) in crate::tune::PARAMS.iter().enumerate() {
                            println!("option name {} type spin default {} min {} max {}", q.name, crate::tune::p(i), q.min, q.max);
                        }
                    }
                    println!("uciok");
                }
                "isready" => { println!("readyok"); }
                "ucinewgame" => { self.wait(); self.shared.tt.clear(); if let Some(ts) = self.threads.as_mut() { for t in ts { t.clear_history(); } } }
                "setoption" => {
                    let name_i = toks.iter().position(|t| *t == "name");
                    let val_i = toks.iter().position(|t| *t == "value");
                    if let (Some(n), Some(v)) = (name_i, val_i) {
                        let name = toks[n + 1..v].join(" ").to_lowercase();
                        let val = toks.get(v + 1).copied().unwrap_or("");
                        match name.as_str() {
                            "hash" => { self.hash_mb = val.parse().unwrap_or(64).max(1); self.rebuild(); }
                            "threads" => { self.nthreads = val.parse().unwrap_or(1).max(1); self.rebuild(); }
                            "move overhead" => { self.overhead = val.parse().unwrap_or(30); }
                            _ => { if let Ok(x) = val.parse::<i32>() { crate::tune::set(&name, x); } }
                        }
                    }
                }
                "position" => { self.wait(); self.set_position(&toks[1..]); }
                "go" => self.go(&toks[1..]),
                "stop" => { self.shared.stop.store(true, Relaxed); self.wait(); }
                "quit" => { self.shared.stop.store(true, Relaxed); self.wait(); break; }
                "d" => { println!("{}", self.pos.to_fen()); println!("eval {}", crate::nnue::evaluate_fresh(&self.pos)); }
                _ => {}
            }
        }
    }
}

pub const BENCH_FENS: [&str; 16] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "rnbqkb1r/pp1p1ppp/2p5/4P3/2B5/8/PPP1NnPP/RNBQK2R w KQkq - 0 6",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 0 8",
    "2r3k1/pp3pp1/4p2p/3pP3/3P4/P1R2P2/1P4PP/6K1 w - - 0 25",
    "8/8/4k3/8/2p5/8/B2P2K1/8 w - - 0 1",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 5",
    "3r1rk1/p4ppp/1p2p3/2q1P3/5Q2/P4N2/1P3PPP/3R1RK1 b - - 0 20",
    "6k1/5p2/6p1/8/7p/8/6PP/6K1 b - - 0 1",
    "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/3pP3/3P1NPP/PPP1NPB1/R1BQ1RK1 b - - 0 9",
    "8/8/1p1k4/p1p5/P1P1K3/1P6/8/8 w - - 0 1",
    "1r2r1k1/pbp1qppp/1p6/4P3/2Pp4/3B4/P4PPP/R2QR1K1 w - - 0 18",
    "r3r1k1/2p2ppp/p1p5/3qP3/8/1P3Q1P/P4PP1/R3R1K1 w - - 0 21",
    "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
];

pub fn bench(depth: i32) {
    let shared = make_shared(16, 1);
    let mut t = Thread::new(0, shared.clone());
    t.silent = true;
    let mut nodes = 0;
    let start = std::time::Instant::now();
    for fen in BENCH_FENS {
        let pos = Position::from_fen(fen).unwrap();
        shared.tt.clear(); t.clear_history();
        shared.stop.store(false, Relaxed);
        t.game_hashes = vec![pos.hash];
        let l = Limits { depth: Some(depth), ..Default::default() };
        t.search(&pos, l, 0);
        nodes += t.nodes;
    }
    let el = start.elapsed().as_secs_f64();
    println!("{} nodes {} nps", nodes, (nodes as f64 / el) as u64);
}
