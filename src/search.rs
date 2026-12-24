// Search: iterative deepening, aspiration windows, PVS with pruning, quiescence, Lazy SMP.
use crate::tune::{p as tp, *};
use crate::movegen::*;
use crate::nnue::{self, Acc, Delta};
use crate::position::Position;
use crate::tt::*;
use crate::types::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

pub const INF: i32 = 32000;
pub const MATE: i32 = 31000;
pub const MATE_BOUND: i32 = MATE - 512;
pub const MAX_PLY: usize = 120;

#[derive(Clone, Copy)]
pub struct Limits {
    pub time: Option<u64>, pub inc: u64, pub movestogo: Option<u64>, pub movetime: Option<u64>,
    pub depth: Option<i32>, pub nodes: Option<u64>, pub soft_nodes: Option<u64>, pub infinite: bool,
}
impl Default for Limits {
    fn default() -> Self { Limits { time: None, inc: 0, movestogo: None, movetime: None, depth: None, nodes: None, soft_nodes: None, infinite: false } }
}

pub struct Shared {
    pub tt: TT,
    pub stop: AtomicBool,
    pub nodes: Vec<AtomicU64>,
}

#[derive(Clone, Copy, Default)]
struct Frame {
    static_eval: i32,
    mv: Move,
    piece: u8,
    killers: [Move; 2],
    excluded: Move,
    cont_idx: usize, // index of (piece,to) of the move made at this ply, or usize::MAX
    dext: i32,
}

const CONT_SIZE: usize = 768 * 768;

pub struct Thread {
    pub id: usize,
    pub shared: Arc<Shared>,
    pub nodes: u64,
    pub seldepth: usize,
    stack: Vec<Frame>,
    pos: Vec<Position>,
    acc: Vec<Acc>,
    acc_ok: Vec<bool>,
    deltas: Vec<Delta>,
    pub hist: Vec<i32>,     // [2][64][64]
    capt: Vec<i32>,         // [12][64][6]
    cont: Vec<i16>,         // [768][768]
    corr: Vec<i32>,         // pawn correction history [2][16384]
    corr_np: Vec<i32>,      // non-pawn correction history [stm][color][16384]
    corr_cont: Vec<i32>,    // correction by the previous two moves [2][768]
    counter: Vec<Move>,     // [768]
    pub game_hashes: Vec<u64>,
    path: Vec<u64>,
    pv: Vec<[Move; MAX_PLY + 1]>,
    pv_len: Vec<usize>,
    pub best_move: Move,
    pub best_score: i32,
    pub completed_depth: i32,
    root_nodes: Vec<(Move, u64)>,
    start: u64,
    soft_ms: u64,
    hard_ms: u64,
    limits: Limits,
    pub silent: bool,
    /// A root move to leave out (used to find the second best move).
    pub root_excluded: Move,
    lmr: Vec<[i32; 64]>,
}

#[inline(always)]
fn hist_update(v: &mut i32, bonus: i32, max: i32) { *v += bonus - *v * bonus.abs() / max; }
#[inline(always)]
fn hist_update16(v: &mut i16, bonus: i32) { let x = *v as i32; *v = (x + bonus - x * bonus.abs() / 16384) as i16; }
#[inline(always)]
fn stat_bonus(d: i32) -> i32 { (tp(HBONUS) * d - 100).min(1700) }
#[inline(always)]
fn stat_malus(d: i32) -> i32 { (tp(HMALUS) * d - 120).min(1500) }

impl Thread {
    pub fn new(id: usize, shared: Arc<Shared>) -> Box<Thread> {
        let mut lmr = vec![[0i32; 64]; 64];
        for d in 1..64 { for m in 1..64 {
            lmr[d][m] = (tp(LMR_BASE) as f64 / 100.0 + (d as f64).ln() * (m as f64).ln() / (tp(LMR_DIV) as f64 / 100.0)) as i32;
        }}
        Box::new(Thread {
            id, shared, nodes: 0, seldepth: 0,
            stack: vec![Frame::default(); MAX_PLY + 8],
            pos: vec![Position::empty(); MAX_PLY + 8],
            acc: vec![Acc { v: [[0; nnue::HIDDEN]; 2] }; MAX_PLY + 8],
            acc_ok: vec![false; MAX_PLY + 8],
            deltas: vec![Delta::default(); MAX_PLY + 8],
            hist: vec![0; 2 * 64 * 64], capt: vec![0; 12 * 64 * 6], cont: vec![0; CONT_SIZE],
            corr: vec![0; 2 * 16384], corr_np: vec![0; 4 * 16384], corr_cont: vec![0; 4 * 768], counter: vec![Move::NULL; 768],
            game_hashes: Vec::new(), path: Vec::with_capacity(1024),
            pv: vec![[Move::NULL; MAX_PLY + 1]; MAX_PLY + 2], pv_len: vec![0; MAX_PLY + 2],
            best_move: Move::NULL, best_score: 0, completed_depth: 0, root_nodes: Vec::new(),
            start: crate::clock::now_ms(), soft_ms: 0, hard_ms: 0, limits: Limits::default(), silent: false, root_excluded: Move::NULL, lmr,
        })
    }

    pub fn clear_history(&mut self) {
        self.hist.iter_mut().for_each(|x| *x = 0);
        self.capt.iter_mut().for_each(|x| *x = 0);
        self.cont.iter_mut().for_each(|x| *x = 0);
        self.corr.iter_mut().for_each(|x| *x = 0);
        self.corr_np.iter_mut().for_each(|x| *x = 0);
        self.corr_cont.iter_mut().for_each(|x| *x = 0);
        self.counter.iter_mut().for_each(|x| *x = Move::NULL);
    }

    #[inline(always)]
    fn elapsed(&self) -> u64 { crate::clock::now_ms().saturating_sub(self.start) }

    #[inline(always)]
    fn check_stop(&mut self) -> bool {
        if self.shared.stop.load(Relaxed) { return true; }
        if self.nodes & 1023 == 0 { self.shared.nodes[self.id].store(self.nodes, Relaxed); }
        if self.id == 0 && self.nodes & 1023 == 0 {
            if let Some(n) = self.limits.nodes { if self.total_nodes() >= n { self.shared.stop.store(true, Relaxed); return true; } }
            if self.hard_ms > 0 && self.elapsed() >= self.hard_ms { self.shared.stop.store(true, Relaxed); return true; }
        }
        false
    }

    pub fn total_nodes(&self) -> u64 { self.shared.nodes.iter().map(|n| n.load(Relaxed)).sum() }

    // ---------- evaluation ----------
    fn evaluate(&mut self, ply: usize) -> i32 {
        let pos = &self.pos[ply];
        let raw = match nnue::net() {
            Some(net) => {
                if !self.acc_ok[ply] {
                    let mut k = ply;
                    while k > 0 && !self.acc_ok[k] { k -= 1; }
                    if !self.acc_ok[k] { nnue::refresh(net, &self.pos[k], &mut self.acc[k]); self.acc_ok[k] = true; }
                    for j in k + 1..=ply {
                        let (a, b) = self.acc.split_at_mut(j);
                        nnue::apply(net, &a[j - 1], &mut b[0], &self.deltas[j], &self.pos[j]);
                        self.acc_ok[j] = true;
                    }
                }
                #[cfg(debug_assertions)]
                {
                    let mut chk = Acc { v: [[0; nnue::HIDDEN]; 2] };
                    nnue::refresh(net, pos, &mut chk);
                    assert!(chk.v[0] == self.acc[ply].v[0] && chk.v[1] == self.acc[ply].v[1], "accumulator mismatch");
                }
                nnue::evaluate(net, &self.acc[ply], pos)
            }
            None => crate::eval::pesto(pos),
        };
        // Scale down toward draw as the 50-move counter grows.
        raw * (200 - pos.halfmove as i32) / 200
    }

    #[inline(always)]
    fn corr_idx(&self, ply: usize) -> usize { let p = &self.pos[ply]; p.stm * 16384 + (p.pawn_hash as usize & 16383) }
    #[inline(always)]
    fn np_idx(&self, ply: usize, c: usize) -> usize { let p = &self.pos[ply]; (p.stm * 2 + c) * 16384 + (p.np_hash[c] as usize & 16383) }
    fn cc_idx(&self, ply: usize, back: usize) -> Option<usize> {
        if ply < back { return None; }
        let ci = self.stack[ply - back].cont_idx;
        if ci == usize::MAX { None } else { Some(((back - 1) * 2 + self.pos[ply].stm) * 768 + ci) }
    }
    #[inline(always)]
    fn corrected(&self, ply: usize, raw: i32) -> i32 {
        let mut c = self.corr[self.corr_idx(ply)] * 2 + self.corr_np[self.np_idx(ply, 0)] + self.corr_np[self.np_idx(ply, 1)];
        for back in 1..=2 { if let Some(i) = self.cc_idx(ply, back) { c += self.corr_cont[i]; } }
        (raw + c / 512).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    // ---------- make / unmake ----------
    #[inline(always)]
    fn make(&mut self, ply: usize, m: Move) {
        let before = self.pos[ply];
        self.deltas[ply + 1] = Delta::from_move(&before, m);
        self.acc_ok[ply + 1] = false;
        let mut p = before;
        p.make_move(m);
        self.shared.tt.prefetch(p.hash);
        self.pos[ply + 1] = p;
        let piece = before.board[m.from()];
        self.stack[ply].mv = m;
        self.stack[ply].piece = piece;
        self.stack[ply].cont_idx = piece as usize * 64 + m.to();
        self.path.push(p.hash);
        self.nodes += 1;
    }
    #[inline(always)]
    fn unmake(&mut self) { self.path.pop(); }

    fn make_null(&mut self, ply: usize) {
        let mut p = self.pos[ply];
        p.make_null();
        self.pos[ply + 1] = p;
        // Null move changes no features: share the accumulator.
        self.acc_ok[ply + 1] = false;
        self.deltas[ply + 1] = Delta::default();
        if self.acc_ok[ply] { self.acc[ply + 1] = self.acc[ply]; self.acc_ok[ply + 1] = true; }
        self.stack[ply].mv = Move::NULL;
        self.stack[ply].cont_idx = usize::MAX;
        self.path.push(p.hash);
        self.nodes += 1;
    }

    fn is_repetition(&self, ply: usize) -> bool {
        let pos = &self.pos[ply];
        let h = pos.hash;
        let n = self.path.len(); // path includes current position as last element
        let limit = (pos.halfmove as usize).min(n - 1);
        let mut i = 2;
        let mut count = 0;
        while i <= limit {
            if self.path[n - 1 - i] == h {
                // repetition inside the search tree counts once; in game history needs two
                if n - 1 - i >= n - 1 - ply { return true; }
                count += 1;
                if count >= 2 { return true; }
            }
            i += 2;
        }
        false
    }

    // ---------- move ordering ----------
    #[inline(always)]
    fn quiet_score(&self, ply: usize, m: Move) -> i32 {
        let pos = &self.pos[ply];
        let piece = pos.board[m.from()] as usize;
        let ci = piece * 64 + m.to();
        let mut s = self.hist[pos.stm * 4096 + m.from() * 64 + m.to()];
        if ply >= 1 && self.stack[ply - 1].cont_idx != usize::MAX { s += self.cont[self.stack[ply - 1].cont_idx * 768 + ci] as i32; }
        if ply >= 2 && self.stack[ply - 2].cont_idx != usize::MAX { s += self.cont[self.stack[ply - 2].cont_idx * 768 + ci] as i32; }
        if ply >= 4 && self.stack[ply - 4].cont_idx != usize::MAX { s += self.cont[self.stack[ply - 4].cont_idx * 768 + ci] as i32 / 2; }
        s
    }
    #[inline(always)]
    fn captured_type(pos: &Position, m: Move) -> usize {
        if m.is_ep() { PAWN } else if pos.board[m.to()] == NO_PIECE { 5 } else { piece_type(pos.board[m.to()]) }
    }
    #[inline(always)]
    fn capt_idx(pos: &Position, m: Move) -> usize { pos.board[m.from()] as usize * 384 + m.to() * 6 + Self::captured_type(pos, m) }
    #[inline(always)]
    fn noisy_score(&self, pos: &Position, m: Move) -> i32 {
        let victim = if m.is_capture() { crate::eval::SEE_VAL[Self::captured_type(pos, m)] } else { 0 };
        let promo = if m.is_promo() { crate::eval::SEE_VAL[m.promo_type()] } else { 0 };
        (victim + promo) * 16 + self.capt[Self::capt_idx(pos, m)]
    }

    // ---------- history updates ----------
    fn update_quiet_hist(&mut self, ply: usize, m: Move, bonus: i32) {
        let pos = &self.pos[ply];
        let stm = pos.stm;
        let ci = pos.board[m.from()] as usize * 64 + m.to();
        hist_update(&mut self.hist[stm * 4096 + m.from() * 64 + m.to()], bonus, 16384);
        for back in [1usize, 2, 4] {
            if ply >= back {
                let pi = self.stack[ply - back].cont_idx;
                if pi != usize::MAX { hist_update16(&mut self.cont[pi * 768 + ci], bonus); }
            }
        }
    }

    // ---------- quiescence ----------
    fn qsearch(&mut self, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        if self.nodes & 1023 == 0 && self.check_stop() { return 0; }
        let pv_node = beta - alpha > 1;
        if pv_node { self.pv_len[ply] = 0; }
        self.seldepth = self.seldepth.max(ply);
        let pos = self.pos[ply];
        if ply >= MAX_PLY { return if pos.in_check() { 0 } else { self.evaluate(ply) }; }
        if pos.halfmove >= 100 || pos.insufficient_material() || self.is_repetition(ply) { return 0; }

        let tte = self.shared.tt.probe(pos.hash);
        let mut tt_move = Move::NULL;
        if let Some(e) = tte {
            tt_move = e.mv;
            let s = score_from_tt(e.score, ply);
            if !pv_node && (e.bound == BOUND_EXACT || (e.bound == BOUND_LOWER && s >= beta) || (e.bound == BOUND_UPPER && s <= alpha)) { return s; }
        }
        let in_check = pos.in_check();
        let mut best;
        let raw;
        let stand;
        if in_check { best = -MATE + ply as i32; raw = -INF; stand = -INF; }
        else {
            raw = match tte { Some(e) if e.eval > -INF && e.eval < INF => e.eval, _ => self.evaluate(ply) };
            let mut s = self.corrected(ply, raw);
            if let Some(e) = tte {
                let ts = score_from_tt(e.score, ply);
                if (e.bound == BOUND_LOWER && ts > s) || (e.bound == BOUND_UPPER && ts < s) || e.bound == BOUND_EXACT { s = ts; }
            }
            stand = s;
            if stand >= beta {
                if tte.is_none() { self.shared.tt.store(pos.hash, Move::NULL, score_to_tt(stand, ply), raw, -1, BOUND_LOWER, false); }
                return stand;
            }
            if stand > alpha { alpha = stand; }
            best = stand;
        }

        let mut ml = MoveList::new();
        generate(&pos, &mut ml, if in_check { GEN_ALL } else { GEN_NOISY });
        let mut scores = [0i32; 256];
        for i in 0..ml.len {
            let m = ml.moves[i];
            scores[i] = if m == tt_move { 1 << 30 } else if m.is_tactical() { self.noisy_score(&pos, m) + (1 << 20) } else { self.quiet_score(ply, m) };
        }
        let pinned = pos.pinned(pos.stm);
        let mut best_move = Move::NULL;
        let mut legal = 0;
        let orig_alpha = alpha;
        for i in 0..ml.len {
            let mut bi = i;
            for j in i + 1..ml.len { if scores[j] > scores[bi] { bi = j; } }
            ml.moves.swap(i, bi); scores.swap(i, bi);
            let m = ml.moves[i];
            if !pos.is_legal(m, pinned) { continue; }
            legal += 1;
            if !in_check || best > -MATE_BOUND {
                if !in_check && !m.is_promo() && m.is_capture() {
                    let gain = crate::eval::SEE_VAL[Self::captured_type(&pos, m)];
                    if stand + 160 + gain <= alpha && !pos.see_ge(m, 1) { best = best.max(stand + 160 + gain); continue; }
                }
                if !pos.see_ge(m, -30) { continue; }
                if in_check && !m.is_tactical() && legal > 2 { break; }
            }
            self.make(ply, m);
            let score = -self.qsearch(ply + 1, -beta, -alpha);
            self.unmake();
            if self.shared.stop.load(Relaxed) { return 0; }
            if score > best {
                best = score;
                if score > alpha {
                    best_move = m;
                    alpha = score;
                    if pv_node { self.update_pv(ply, m); }
                    if alpha >= beta { break; }
                }
            }
        }
        if in_check && legal == 0 { return -MATE + ply as i32; }
        let bound = if best >= beta { BOUND_LOWER } else if best > orig_alpha && pv_node { BOUND_EXACT } else { BOUND_UPPER };
        self.shared.tt.store(pos.hash, best_move, score_to_tt(best, ply), raw, 0, bound, pv_node);
        best
    }

    fn update_pv(&mut self, ply: usize, m: Move) {
        self.pv[ply][0] = m;
        let n = self.pv_len[ply + 1];
        for i in 0..n { self.pv[ply][i + 1] = self.pv[ply + 1][i]; }
        self.pv_len[ply] = n + 1;
    }

    // ---------- main search ----------
    fn negamax(&mut self, ply: usize, mut depth: i32, mut alpha: i32, mut beta: i32, cut_node: bool) -> i32 {
        let pv_node = beta - alpha > 1;
        let root = ply == 0;
        if pv_node { self.pv_len[ply] = 0; }
        if depth <= 0 { return self.qsearch(ply, alpha, beta); }
        if self.nodes & 1023 == 0 && self.check_stop() { return 0; }
        self.seldepth = self.seldepth.max(ply);
        let pos = self.pos[ply];
        let excluded = self.stack[ply].excluded;

        if !root {
            if pos.halfmove >= 100 || pos.insufficient_material() || self.is_repetition(ply) {
                return 1 - (self.nodes & 2) as i32; // small randomness against blind repetition
            }
            if ply >= MAX_PLY { return if pos.in_check() { 0 } else { self.evaluate(ply) }; }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta { return alpha; }
        }

        let tte = if excluded.is_null() { self.shared.tt.probe(pos.hash) } else { None };
        let tt_move = match tte { Some(e) => e.mv, None => Move::NULL };
        let tt_move = if root && !self.best_move.is_null() && tt_move.is_null() { self.best_move } else { tt_move };
        let tt_pv = pv_node || tte.map_or(false, |e| e.pv);
        if let Some(e) = tte {
            let s = score_from_tt(e.score, ply);
            if !pv_node && e.depth >= depth && (e.bound == BOUND_EXACT || (e.bound == BOUND_LOWER && s >= beta) || (e.bound == BOUND_UPPER && s <= alpha)) {
                if s >= beta && !tt_move.is_null() && !tt_move.is_tactical() {
                    self.update_quiet_hist(ply, tt_move, stat_bonus(depth));
                }
                if pos.halfmove < 90 { return s; }
            }
        }

        let in_check = pos.in_check();
        let raw;
        let eval;
        if in_check {
            raw = -INF; eval = -INF;
            self.stack[ply].static_eval = -INF;
        } else if !excluded.is_null() {
            raw = self.stack[ply].static_eval; eval = raw;
        } else {
            raw = match tte { Some(e) if e.eval > -INF && e.eval < INF => e.eval, _ => self.evaluate(ply) };
            let se = self.corrected(ply, raw);
            self.stack[ply].static_eval = se;
            let mut ev = se;
            if let Some(e) = tte {
                let ts = score_from_tt(e.score, ply);
                if (e.bound == BOUND_LOWER && ts > ev) || (e.bound == BOUND_UPPER && ts < ev) || e.bound == BOUND_EXACT { ev = ts; }
            } else {
                self.shared.tt.store(pos.hash, Move::NULL, 0, raw, -7, BOUND_NONE, tt_pv);
            }
            eval = ev;
        }
        let improving = !in_check && ply >= 2 && {
            let prev = if self.stack[ply - 2].static_eval != -INF { self.stack[ply - 2].static_eval }
                       else if ply >= 4 { self.stack[ply - 4].static_eval } else { -INF };
            prev != -INF && self.stack[ply].static_eval > prev
        };
        self.stack[ply + 1].killers = [Move::NULL; 2];
        self.stack[ply + 2].excluded = Move::NULL;
        if ply > 0 { self.stack[ply].dext = self.stack[ply - 1].dext; }

        if !pv_node && !in_check && excluded.is_null() {
            // Reverse futility pruning
            if depth <= tp(RFP_DEPTH) && eval - tp(RFP_MARGIN) * (depth - improving as i32) >= beta && eval < MATE_BOUND {
                return (eval + beta) / 2;
            }
            // Razoring
            if depth <= 3 && eval + tp(RAZOR) * depth < alpha {
                let s = self.qsearch(ply, alpha, alpha + 1);
                if s <= alpha { return s; }
            }
            // Null move pruning
            if depth >= 3 && eval >= beta && self.stack[ply].static_eval >= beta - 20 * depth + 180
                && ply >= 1 && !self.stack[ply - 1].mv.is_null() && pos.non_pawn_material(pos.stm) && beta > -MATE_BOUND {
                let r = tp(NMP_BASE) + depth / 3 + ((eval - beta) / tp(NMP_DIV)).min(3);
                self.make_null(ply);
                let s = -self.negamax(ply + 1, depth - r, -beta, -beta + 1, !cut_node);
                self.unmake();
                if self.shared.stop.load(Relaxed) { return 0; }
                if s >= beta { return if s >= MATE_BOUND { beta } else { s }; }
            }
            // ProbCut
            let pc_beta = beta + tp(PROBCUT) - 50 * improving as i32;
            if depth >= 5 && beta.abs() < MATE_BOUND
                && !tte.map_or(false, |e| e.depth >= depth - 3 && score_from_tt(e.score, ply) < pc_beta) {
                let mut ml = MoveList::new();
                generate(&pos, &mut ml, GEN_NOISY);
                let pinned = pos.pinned(pos.stm);
                for i in 0..ml.len {
                    let m = ml.moves[i];
                    if !pos.see_ge(m, pc_beta - self.stack[ply].static_eval) { continue; }
                    if !pos.is_legal(m, pinned) { continue; }
                    self.make(ply, m);
                    let mut s = -self.qsearch(ply + 1, -pc_beta, -pc_beta + 1);
                    if s >= pc_beta { s = -self.negamax(ply + 1, depth - 4, -pc_beta, -pc_beta + 1, !cut_node); }
                    self.unmake();
                    if self.shared.stop.load(Relaxed) { return 0; }
                    if s >= pc_beta {
                        self.shared.tt.store(pos.hash, m, score_to_tt(s, ply), raw, depth - 3, BOUND_LOWER, tt_pv);
                        return s;
                    }
                }
            }
        }

        // Internal iterative reduction
        if depth >= 4 && tt_move.is_null() && (pv_node || cut_node) { depth -= 1; }

        // ----- move loop -----
        let pinned = pos.pinned(pos.stm);
        let mut ml = MoveList::new();
        let mut scores = [0i32; 256];
        generate(&pos, &mut ml, GEN_ALL);
        let killers = self.stack[ply].killers;
        let counter = if ply >= 1 && self.stack[ply - 1].cont_idx != usize::MAX { self.counter[self.stack[ply - 1].cont_idx] } else { Move::NULL };
        for i in 0..ml.len {
            let m = ml.moves[i];
            scores[i] = if m == tt_move { 1 << 30 }
                else if m.is_tactical() {
                    let s = self.noisy_score(&pos, m);
                    if pos.see_ge(m, -s / 32) { (1 << 28) + s } else { -(1 << 20) + s }
                }
                else if m == killers[0] { (1 << 27) + 2 }
                else if m == killers[1] { (1 << 27) + 1 }
                else if m == counter { 1 << 27 }
                else { self.quiet_score(ply, m) };
        }

        let mut best = -INF;
        let mut best_move = Move::NULL;
        let orig_alpha = alpha;
        let mut legal = 0;
        let mut quiets_tried: [Move; 64] = [Move::NULL; 64];
        let mut nq = 0;
        let mut noisy_tried: [Move; 32] = [Move::NULL; 32];
        let mut nn = 0;
        let mut skip_quiets = false;
        let lmp_limit = (tp(LMP_BASE) + depth * depth) / (2 - improving as i32);

        for i in 0..ml.len {
            let mut bi = i;
            for j in i + 1..ml.len { if scores[j] > scores[bi] { bi = j; } }
            ml.moves.swap(i, bi); scores.swap(i, bi);
            let m = ml.moves[i];
            if m == excluded { continue; }
            let quiet = !m.is_tactical();
            if quiet && skip_quiets { continue; }
            if !pos.is_legal(m, pinned) { continue; }
            let hist = if quiet { self.quiet_score(ply, m) } else { self.capt[Self::capt_idx(&pos, m)] };

            if !root && best > -MATE_BOUND && pos.non_pawn_material(pos.stm) {
                let lmr_depth = (depth - 1 - self.lmr[depth.min(63) as usize][(legal + 1).min(63)]).max(0);
                if quiet {
                    if legal as i32 >= lmp_limit { skip_quiets = true; continue; }
                    if !in_check && lmr_depth <= 9 && self.stack[ply].static_eval + tp(FUT_BASE) + tp(FUT_MULT) * lmr_depth <= alpha { skip_quiets = true; continue; }
                    if lmr_depth <= 4 && hist < -tp(HIST_PRUNE) * depth { continue; }
                    if !pos.see_ge(m, -tp(SEE_QUIET) * lmr_depth * lmr_depth) { continue; }
                } else {
                    if depth <= 8 && !pos.see_ge(m, -tp(SEE_NOISY) * depth) { continue; }
                }
            }

            // Singular extension
            let mut ext = 0;
            if !root && depth >= 7 && m == tt_move && excluded.is_null() && ply < 2 * self.completed_depth.max(1) as usize {
                if let Some(e) = tte {
                    let ts = score_from_tt(e.score, ply);
                    if e.depth >= depth - 3 && e.bound != BOUND_UPPER && ts.abs() < MATE_BOUND {
                        let sbeta = ts - depth;
                        let sdepth = (depth - 1) / 2;
                        self.stack[ply].excluded = m;
                        let s = self.negamax(ply, sdepth, sbeta - 1, sbeta, cut_node);
                        self.stack[ply].excluded = Move::NULL;
                        if self.shared.stop.load(Relaxed) { return 0; }
                        if s < sbeta {
                            ext = 1;
                            if !pv_node && s < sbeta - tp(SE_DOUBLE) && self.stack[ply].dext < 8 { ext = 2; self.stack[ply].dext += 1; }
                        } else if sbeta >= beta { return sbeta; }
                        else if ts >= beta { ext = -2; }
                        else if cut_node { ext = -1; }
                    }
                }
            }

            legal += 1;
            let nodes_before = self.nodes;
            self.make(ply, m);
            let gives_check = self.pos[ply + 1].in_check();
            if ext == 0 && gives_check && depth <= tp(CHECK_EXT_DEPTH) && !root { ext = 1; }
            let new_depth = depth - 1 + ext;
            let mut score;
            if depth >= 2 && legal > 1 + root as usize && (quiet || !tt_pv) {
                let mut r = self.lmr[depth.min(63) as usize][legal.min(63)];
                r -= tt_pv as i32;
                r += !improving as i32;
                r += cut_node as i32 * 2;
                r -= gives_check as i32;
                if quiet { r -= hist / tp(LMR_HQ); } else { r -= hist / tp(LMR_HN); }
                if !tt_move.is_null() && tt_move.is_tactical() { r += 1; }
                if m == killers[0] || m == killers[1] || m == counter { r -= 1; }
                let rd = (new_depth - r).clamp(1, new_depth.max(1));
                score = -self.negamax(ply + 1, rd, -alpha - 1, -alpha, true);
                if score > alpha && rd < new_depth {
                    let deeper = score > best + tp(DEEPER) + 2 * new_depth;
                    let shallower = score < best + 8;
                    let nd = new_depth + deeper as i32 - shallower as i32;
                    score = -self.negamax(ply + 1, nd, -alpha - 1, -alpha, !cut_node);
                }
            } else if !pv_node || legal > 1 {
                score = -self.negamax(ply + 1, new_depth, -alpha - 1, -alpha, !cut_node);
            } else { score = -INF; }
            if pv_node && (legal == 1 || score > alpha) {
                score = -self.negamax(ply + 1, new_depth, -beta, -alpha, false);
            }
            self.unmake();
            if self.shared.stop.load(Relaxed) { return 0; }
            if root {
                let spent = self.nodes - nodes_before;
                if let Some(e) = self.root_nodes.iter_mut().find(|x| x.0 == m) { e.1 += spent; } else { self.root_nodes.push((m, spent)); }
            }

            if score > best {
                best = score;
                if score > alpha {
                    best_move = m;
                    if pv_node { self.update_pv(ply, m); }
                    if root { self.best_move = m; self.best_score = score; }
                    if score >= beta {
                        // history updates
                        let bonus = stat_bonus(depth + (best > beta + 80) as i32);
                        let malus = stat_malus(depth);
                        if quiet {
                            if self.stack[ply].killers[0] != m { self.stack[ply].killers[1] = self.stack[ply].killers[0]; self.stack[ply].killers[0] = m; }
                            if ply >= 1 && self.stack[ply - 1].cont_idx != usize::MAX { self.counter[self.stack[ply - 1].cont_idx] = m; }
                            self.update_quiet_hist(ply, m, bonus);
                            for k in 0..nq { let q = quiets_tried[k]; self.update_quiet_hist(ply, q, -malus); }
                        } else {
                            let ci = Self::capt_idx(&pos, m);
                            hist_update(&mut self.capt[ci], bonus, 16384);
                        }
                        for k in 0..nn { let q = noisy_tried[k]; let ci = Self::capt_idx(&pos, q); hist_update(&mut self.capt[ci], -malus, 16384); }
                        break;
                    }
                    alpha = score;
                }
            }
            if m != best_move {
                if quiet { if nq < 64 { quiets_tried[nq] = m; nq += 1; } }
                else if nn < 32 { noisy_tried[nn] = m; nn += 1; }
            }
        }

        if legal == 0 {
            if !excluded.is_null() { return alpha; }
            return if in_check { -MATE + ply as i32 } else { 0 };
        }

        if excluded.is_null() {
            let bound = if best >= beta { BOUND_LOWER } else if best > orig_alpha { BOUND_EXACT } else { BOUND_UPPER };
            self.shared.tt.store(pos.hash, best_move, score_to_tt(best, ply), raw, depth, bound, tt_pv);
            // correction history
            if !in_check && (best_move.is_null() || !best_move.is_tactical())
                && !(bound == BOUND_LOWER && best <= self.stack[ply].static_eval)
                && !(bound == BOUND_UPPER && best >= self.stack[ply].static_eval) {
                let diff = (best - self.stack[ply].static_eval) * 256;
                let w = (depth + 1).min(16);
                let idx = self.corr_idx(ply);
                let v = &mut self.corr[idx];
                *v = ((*v * (256 - w) + diff * w) / 256).clamp(-256 * 64, 256 * 64);
                for c in 0..2 {
                    let idx = self.np_idx(ply, c);
                    let v = &mut self.corr_np[idx];
                    *v = ((*v * (256 - w) + diff * w) / 256).clamp(-256 * 64, 256 * 64);
                }
                for back in 1..=2 {
                    if let Some(i) = self.cc_idx(ply, back) {
                        let v = &mut self.corr_cont[i];
                        *v = ((*v * (256 - w) + diff * w) / 256).clamp(-256 * 64, 256 * 64);
                    }
                }
            }
        }
        best
    }

    // ---------- iterative deepening ----------
    pub fn setup_time(&mut self, limits: Limits, stm_time_overhead: u64) {
        self.limits = limits;
        self.start = crate::clock::now_ms();
        self.soft_ms = 0; self.hard_ms = 0;
        if let Some(mt) = limits.movetime { let t = mt.saturating_sub(stm_time_overhead).max(1); self.soft_ms = t; self.hard_ms = t; }
        else if let Some(time) = limits.time {
            let t = time.saturating_sub(stm_time_overhead).max(1);
            let mtg = limits.movestogo.unwrap_or(22).clamp(1, 50);
            let base = t / mtg + limits.inc * 3 / 4;
            self.soft_ms = (base * 6 / 10).min(t / 2).max(1);
            self.hard_ms = (base * 3).min(t * 6 / 10).max(1);
        }
    }

    pub fn search(&mut self, root: &Position, limits: Limits, overhead: u64) -> (Move, i32) {
        self.setup_time(limits, overhead);
        for d in 1..64 { for m in 1..64 {
            self.lmr[d][m] = (tp(LMR_BASE) as f64 / 100.0 + (d as f64).ln() * (m as f64).ln() / (tp(LMR_DIV) as f64 / 100.0)) as i32;
        }}
        self.nodes = 0;
        self.pos[0] = *root;
        self.acc_ok.iter_mut().for_each(|x| *x = false);
        self.stack.iter_mut().for_each(|f| *f = Frame::default());
        for f in self.stack.iter_mut() { f.cont_idx = usize::MAX; }
        self.stack[0].excluded = self.root_excluded;
        self.path.clear();
        self.path.extend_from_slice(&self.game_hashes);
        if self.path.last() != Some(&root.hash) { self.path.push(root.hash); }
        self.best_move = Move::NULL; self.best_score = 0; self.completed_depth = 0;
        self.root_nodes.clear();

        let legal = legal_moves(root);
        if legal.len == 0 { return (Move::NULL, 0); }
        let max_depth = limits.depth.unwrap_or(MAX_PLY as i32 - 4).min(MAX_PLY as i32 - 4);
        let mut prev_best = Move::NULL;
        let mut stability = 0;
        let mut score: i32 = 0;
        let mut result = (legal.moves[0], 0);
        let mut prev_scores: Vec<i32> = Vec::new();
        for depth in 1..=max_depth {
            self.seldepth = 0;
            let mut delta = tp(ASP) + score.abs() / 64;
            let (mut alpha, mut beta) = if depth >= 4 { ((score - delta).max(-INF), (score + delta).min(INF)) } else { (-INF, INF) };
            let mut fail_high_reduce = 0;
            loop {
                let d = (depth - fail_high_reduce).max(1);
                let s = self.negamax(0, d, alpha, beta, false);
                if self.shared.stop.load(Relaxed) { break; }
                if s <= alpha { beta = (alpha + beta) / 2; alpha = (s - delta).max(-INF); fail_high_reduce = 0; }
                else if s >= beta { beta = (s + delta).min(INF); fail_high_reduce = (fail_high_reduce + 1).min(3); }
                else { score = s; break; }
                delta += delta / 2;
            }
            if self.shared.stop.load(Relaxed) && depth > 1 { break; }
            self.completed_depth = depth;
            result = (self.best_move, score);
            if self.id == 0 {
                if !self.silent { self.print_info(depth, score); }
                // soft time checks
                if self.best_move == prev_best { stability = (stability + 1).min(8); } else { stability = 0; }
                prev_best = self.best_move;
                prev_scores.push(score);
                if let Some(sn) = self.limits.soft_nodes { if self.nodes >= sn { break; } }
                if self.soft_ms > 0 && self.limits.movetime.is_none() {
                    let total: u64 = self.root_nodes.iter().map(|x| x.1).sum::<u64>().max(1);
                    let best_n = self.root_nodes.iter().find(|x| x.0 == self.best_move).map_or(0, |x| x.1);
                    let frac = best_n as f64 / total as f64;
                    let node_scale = (1.5 - frac) * 1.35;
                    let stab_scale = [2.2, 1.6, 1.3, 1.1, 1.0, 0.95, 0.9, 0.85, 0.8][stability as usize];
                    let mut score_scale = 1.0;
                    if prev_scores.len() >= 4 {
                        let drop = prev_scores[prev_scores.len() - 4] - score;
                        score_scale = (1.0 + drop.clamp(-30, 80) as f64 / 160.0).clamp(0.8, 1.5);
                    }
                    let limit = self.soft_ms as f64 * node_scale * stab_scale * score_scale;
                    if self.elapsed() as f64 >= limit { break; }
                }
                if score.abs() >= MATE_BOUND && depth >= 10 && self.limits.depth.is_none() && self.soft_ms > 0 {
                    if self.elapsed() * 4 >= self.soft_ms { break; }
                }
            }
        }
        if self.id == 0 { self.shared.stop.store(true, Relaxed); }
        if result.0.is_null() { result.0 = legal.moves[0]; }
        result
    }

    /// The main line from the last search, as far as it was recorded.
    pub fn pv_moves(&self) -> Vec<Move> { self.pv[0][..self.pv_len[0]].to_vec() }

    fn print_info(&self, depth: i32, score: i32) {
        let el = self.elapsed().max(1);
        let nodes = self.total_nodes().max(self.nodes);
        let sc = if score.abs() >= MATE_BOUND {
            let m = if score > 0 { (MATE - score + 1) / 2 } else { -(MATE + score) / 2 };
            format!("mate {}", m)
        } else { format!("cp {}", score) };
        let mut pv = String::new();
        for i in 0..self.pv_len[0] { pv.push_str(&self.pv[0][i].to_uci(false)); pv.push(' '); }
        if pv.is_empty() { pv = self.best_move.to_uci(false); }
        println!("info depth {} seldepth {} score {} nodes {} nps {} hashfull {} time {} pv {}",
                 depth, self.seldepth, sc, nodes, nodes * 1000 / el, self.shared.tt.hashfull(), el, pv.trim());
    }
}

#[inline(always)]
pub fn score_to_tt(s: i32, ply: usize) -> i32 { if s >= MATE_BOUND { s + ply as i32 } else if s <= -MATE_BOUND { s - ply as i32 } else { s } }
#[inline(always)]
pub fn score_from_tt(s: i32, ply: usize) -> i32 { if s >= MATE_BOUND { s - ply as i32 } else if s <= -MATE_BOUND { s + ply as i32 } else { s } }
