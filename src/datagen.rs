// Self-play data generation for training the network, plus opening generation for testing.
use crate::movegen::*;
use crate::position::*;
use crate::search::*;
use crate::tt::TT;
use crate::types::*;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    pub fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}

/// Packed training record, 32 bytes.
pub fn pack(pos: &Position, score_white: i16, result: u8) -> [u8; 32] {
    let mut out = [0u8; 32];
    let occ = pos.occ();
    out[..8].copy_from_slice(&occ.to_le_bytes());
    let mut i = 0;
    for sq in crate::bitboard::BitIter(occ) {
        let p = pos.board[sq];
        out[8 + i / 2] |= p << ((i & 1) * 4);
        i += 1;
    }
    out[24..26].copy_from_slice(&score_white.to_le_bytes());
    out[26] = result;
    out[27] = pos.stm as u8;
    out
}

fn new_thread(mb: usize) -> (Arc<Shared>, Box<Thread>) {
    let shared = Arc::new(Shared { tt: TT::new(mb), stop: AtomicBool::new(false), nodes: vec![AtomicU64::new(0)] });
    let mut t = Thread::new(0, shared.clone());
    t.silent = true;
    (shared, t)
}

fn search_fixed(shared: &Arc<Shared>, t: &mut Thread, pos: &Position, hashes: &[u64], soft: u64, hard: u64) -> (Move, i32) {
    shared.stop.store(false, Relaxed);
    shared.nodes[0].store(0, Relaxed);
    t.game_hashes = hashes.to_vec();
    let l = Limits { nodes: Some(hard), soft_nodes: Some(soft), ..Default::default() };
    t.search(pos, l, 0)
}

fn random_opening(rng: &mut Rng, plies: usize) -> Option<(Position, Vec<u64>)> {
    let mut pos = Position::startpos();
    let mut hashes = vec![pos.hash];
    for _ in 0..plies {
        let ml = legal_moves(&pos);
        if ml.len == 0 { return None; }
        pos.make_move(ml.moves[rng.below(ml.len)]);
        hashes.push(pos.hash);
    }
    if legal_moves(&pos).len == 0 { return None; }
    Some((pos, hashes))
}

pub fn genfens(n: usize, seed: u64, out: &str) {
    let mut rng = Rng(seed | 1);
    let (shared, mut t) = new_thread(16);
    let mut f = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
    let mut got = 0;
    while got < n {
        let plies = 8 + rng.below(2);
        let Some((pos, h)) = random_opening(&mut rng, plies) else { continue };
        let (_, s) = search_fixed(&shared, &mut t, &pos, &h, 20000, 200000);
        if s.abs() > 120 { continue; }
        writeln!(f, "{}", pos.to_fen()).unwrap();
        got += 1;
    }
}

pub fn datagen(threads: usize, soft: u64, out_prefix: &str, target_per_thread: u64, seed: u64) {
    let total = Arc::new(AtomicU64::new(0));
    let start = std::time::Instant::now();
    let mut hs = vec![];
    for tid in 0..threads {
        let total = total.clone();
        let path = format!("{}_{}.bin", out_prefix, tid);
        hs.push(std::thread::Builder::new().stack_size(64 << 20).spawn(move || {
            let mut rng = Rng((seed ^ (tid as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15)) | 1);
            let (shared, mut t) = new_thread(16);
            let mut f = std::io::BufWriter::new(std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap());
            let mut written = 0u64;
            while written < target_per_thread {
                let plies = 8 + rng.below(2);
                let Some((mut pos, mut hashes)) = random_opening(&mut rng, plies) else { continue };
                shared.tt.clear(); t.clear_history();
                let (_, s0) = search_fixed(&shared, &mut t, &pos, &hashes, soft, soft * 20);
                if s0.abs() > 1000 { continue; }
                let mut recs: Vec<(Position, i16)> = Vec::new();
                let result: u8;
                let mut win_streak = 0; let mut loss_streak = 0; let mut draw_streak = 0;
                let mut ply = 0;
                loop {
                    let ml = legal_moves(&pos);
                    if ml.len == 0 { result = if pos.in_check() { if pos.stm == WHITE { 0 } else { 2 } } else { 1 }; break; }
                    if pos.halfmove >= 100 || pos.insufficient_material() { result = 1; break; }
                    let reps = hashes.iter().filter(|&&h| h == pos.hash).count();
                    if reps >= 3 { result = 1; break; }
                    let (m, s) = search_fixed(&shared, &mut t, &pos, &hashes, soft, soft * 20);
                    let sw = if pos.stm == WHITE { s } else { -s };
                    if sw >= 2000 { win_streak += 1; loss_streak = 0; } else if sw <= -2000 { loss_streak += 1; win_streak = 0; } else { win_streak = 0; loss_streak = 0; }
                    if win_streak >= 4 { result = 2; break; }
                    if loss_streak >= 4 { result = 0; break; }
                    if ply >= 80 && s.abs() <= 8 { draw_streak += 1; } else { draw_streak = 0; }
                    if draw_streak >= 10 { result = 1; break; }
                    if ply >= 500 { result = 1; break; }
                    if !pos.in_check() && !m.is_tactical() && s.abs() < MATE_BOUND {
                        recs.push((pos, sw.clamp(-32000, 32000) as i16));
                    }
                    pos.make_move(m);
                    hashes.push(pos.hash);
                    ply += 1;
                }
                for (p, s) in &recs { f.write_all(&pack(p, *s, result)).unwrap(); }
                written += recs.len() as u64;
                let tot = total.fetch_add(recs.len() as u64, Relaxed) + recs.len() as u64;
                if tid == 0 {
                    let el = start.elapsed().as_secs_f64();
                    eprintln!("positions {} ({:.0}/s)", tot, tot as f64 / el);
                }
            }
            f.flush().unwrap();
        }).unwrap());
    }
    for h in hs { h.join().unwrap(); }
}
