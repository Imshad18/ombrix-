// Browser entry points. The page talks to the engine through one shared
// text buffer: it writes a request there, calls a function, and reads the
// answer back from the same buffer.
use crate::movegen::legal_moves;
use crate::position::*;
use crate::search::*;
use crate::tt::TT;
use crate::types::*;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::Arc;

const BUF_LEN: usize = 1 << 16;
static mut BUF: [u8; BUF_LEN] = [0; BUF_LEN];
static mut THREAD: Option<Box<Thread>> = None;

#[no_mangle]
pub extern "C" fn ombrix_buf() -> *mut u8 { (&raw mut BUF) as *mut u8 }

fn input(len: usize) -> String {
    let b = unsafe { &*(&raw const BUF) };
    String::from_utf8_lossy(&b[..len.min(BUF_LEN)]).into_owned()
}

fn output(s: &str) -> usize {
    let b = unsafe { &mut *(&raw mut BUF) };
    let n = s.len().min(BUF_LEN);
    b[..n].copy_from_slice(&s.as_bytes()[..n]);
    n
}

fn fresh(t: &mut Box<Thread>) {
    t.shared.stop.store(false, std::sync::atomic::Ordering::Relaxed);
    for n in &t.shared.nodes { n.store(0, std::sync::atomic::Ordering::Relaxed); }
}

fn thread() -> &'static mut Box<Thread> {
    unsafe {
        let t = &mut *(&raw mut THREAD);
        if t.is_none() {
            let shared = Arc::new(Shared { tt: TT::new(32), stop: AtomicBool::new(false), nodes: vec![AtomicU64::new(0)] });
            let mut th = Thread::new(0, shared);
            th.silent = true;
            *t = Some(th);
        }
        t.as_mut().unwrap()
    }
}

// "startpos moves e2e4 ..." or "fen <fen> moves ..."
fn parse(req: &str) -> (Position, Vec<u64>) {
    let toks: Vec<&str> = req.split_whitespace().collect();
    let mut pos = Position::startpos();
    let mut i = 1;
    if toks.first() == Some(&"fen") {
        let end = toks.iter().position(|t| *t == "moves").unwrap_or(toks.len());
        if let Some(p) = Position::from_fen(&toks[1..end].join(" ")) { pos = p; }
        i = end;
    }
    let mut hashes = vec![pos.hash];
    if toks.get(i) == Some(&"moves") {
        for mv in &toks[i + 1..] {
            match pos.parse_move(mv) { Some(m) => { pos.make_move(m); hashes.push(pos.hash); } None => break }
        }
    }
    (pos, hashes)
}

const LETTERS: [&str; 6] = ["", "N", "B", "R", "Q", "K"];

fn san(pos: &Position, m: Move) -> String {
    let mut s = String::new();
    if m.is_castle() {
        s.push_str(if m.flags() == KING_CASTLE { "O-O" } else { "O-O-O" });
    } else {
        let pt = piece_type(pos.board[m.from()]);
        if pt == PAWN {
            if m.is_capture() { s.push((b'a' + (m.from() % 8) as u8) as char); s.push('x'); }
            s.push_str(&sq_name(m.to()));
            if m.is_promo() { s.push('='); s.push_str(LETTERS[m.promo_type()]); }
        } else {
            s.push_str(LETTERS[pt]);
            let (mut same_file, mut same_rank, mut other) = (false, false, false);
            for o in legal_moves(pos).as_slice() {
                if *o != m && o.to() == m.to() && piece_type(pos.board[o.from()]) == pt {
                    other = true;
                    if o.from() % 8 == m.from() % 8 { same_file = true; }
                    if o.from() / 8 == m.from() / 8 { same_rank = true; }
                }
            }
            if other {
                if !same_file { s.push((b'a' + (m.from() % 8) as u8) as char); }
                else if !same_rank { s.push((b'1' + (m.from() / 8) as u8) as char); }
                else { s.push_str(&sq_name(m.from())); }
            }
            if m.is_capture() { s.push('x'); }
            s.push_str(&sq_name(m.to()));
        }
    }
    let mut next = *pos;
    next.make_move(m);
    if next.in_check() { s.push(if legal_moves(&next).len == 0 { '#' } else { '+' }); }
    s
}

fn status(pos: &Position, hashes: &[u64]) -> &'static str {
    if legal_moves(pos).len == 0 { return if pos.in_check() { "checkmate" } else { "stalemate" }; }
    if pos.halfmove >= 100 { return "fifty"; }
    if pos.insufficient_material() { return "material"; }
    let reps = hashes.iter().filter(|h| **h == pos.hash).count();
    if reps >= 3 { return "repetition"; }
    "play"
}

/// Board facts for the page: fen, side to move, check, game status and every
/// legal move as "uci san".
#[no_mangle]
pub extern "C" fn ombrix_info(len: usize) -> usize {
    let (pos, hashes) = parse(&input(len));
    let mut out = String::new();
    out.push_str(&format!("fen {}\n", pos.to_fen()));
    out.push_str(&format!("status {}\n", status(&pos, &hashes)));
    out.push_str(&format!("check {}\n", pos.in_check() as u8));
    if pos.in_check() { out.push_str(&format!("king {}\n", sq_name(pos.king_sq(pos.stm)))); }
    for m in legal_moves(&pos).as_slice() {
        out.push_str(&format!("move {} {}\n", m.to_uci(false), san(&pos, *m)));
    }
    output(&out)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn noise(&mut self, size: i32) -> i32 {
        // sum of uniforms, roughly bell shaped
        let mut t = 0i64;
        for _ in 0..4 { t += (self.next() % 2001) as i64 - 1000; }
        (t * size as i64 / 2000) as i32
    }
}

/// Pick a move. level 1 to 10. Levels up to 6 play on purpose like a
/// weaker player: a short look at every move, then a bit of noise on the
/// scores. Levels 7 and 8 are the real engine on a small node budget,
/// 9 thinks for up to 0.6 s and 10 is full strength with the given time.
/// Answer: "bestmove <uci> score <cp> depth <d>"
#[no_mangle]
pub extern "C" fn ombrix_think(len: usize, level: u32, ms: u32, seed: u32) -> usize {
    let (pos, hashes) = parse(&input(len));
    let legal = legal_moves(&pos);
    if legal.len == 0 { return output("bestmove none"); }
    let t = thread();
    t.shared.tt.new_search();
    if level >= 7 {
        t.game_hashes = hashes;
        let mut l = Limits::default();
        match level {
            7 => l.nodes = Some(25_000),
            8 => l.nodes = Some(200_000),
            9 => l.movetime = Some(ms.clamp(50, 600) as u64),
            _ => l.movetime = Some(ms.max(50) as u64),
        }
        fresh(t);
        let (best, score) = t.search(&pos, l, 0);
        let best = if best.is_null() { legal.moves[0] } else { best };
        return output(&format!("bestmove {} score {} depth {}", best.to_uci(false), score, t.completed_depth));
    }
    let (depth, noise) = match level { 1 => (1, 320), 2 => (1, 200), 3 => (2, 130), 4 => (3, 80), 5 => (4, 45), _ => (5, 22) };
    let mut rng = Rng(0x9E3779B97F4A7C15 ^ (seed as u64) << 1 | 1);
    let mut best = (legal.moves[0], i32::MIN, 0);
    for m in legal.as_slice() {
        let mut child = pos;
        child.make_move(*m);
        let mut h = hashes.clone();
        h.push(child.hash);
        let raw = if legal_moves(&child).len == 0 {
            if child.in_check() { MATE } else { 0 }
        } else {
            t.game_hashes = h;
            let mut l = Limits::default();
            l.depth = Some(depth);
            l.nodes = Some(20000);
            fresh(t);
            -t.search(&child, l, 0).1
        };
        let noisy = if raw.abs() >= MATE_BOUND { raw } else { raw + rng.noise(noise) };
        if noisy > best.1 { best = (*m, noisy, raw); }
    }
    output(&format!("bestmove {} score {} depth {}", best.0.to_uci(false), best.2, depth))
}

/// Exchange value of capture `m` in `pos`, in centipawns, rounded down to 25.
fn see_value(pos: &Position, m: Move) -> i32 {
    if !pos.see_ge(m, 1) { return 0; }
    let (mut lo, mut hi) = (1, 2000);
    while hi - lo > 25 {
        let mid = (lo + hi) / 2;
        if pos.see_ge(m, mid) { lo = mid; } else { hi = mid; }
    }
    lo
}

/// Material the side to move can win at once with its best capture.
fn best_grab(pos: &Position, skip_sq: usize) -> (i32, usize) {
    let (mut best, mut victim) = (0, NO_PIECE_TYPE);
    for m in legal_moves(pos).as_slice() {
        if m.to() == skip_sq { continue; }
        if m.is_capture() || m.is_ep() {
            let v = see_value(pos, *m);
            if v > best {
                best = v;
                victim = if m.is_ep() { PAWN } else { piece_type(pos.board[m.to()]) };
            }
        }
    }
    (best, victim)
}
const NO_PIECE_TYPE: usize = 6;

/// Analyse one position for the move review.
/// Answer: "best <uci> score <cp> second <cp|none> legal <n> sac <cp> sacp <piece>"
/// score and second are from the side to move. sac is how much material the
/// last move in the request left for the taking (0 when it gave nothing away).
#[no_mangle]
pub extern "C" fn ombrix_analyse(len: usize, nodes: u32) -> usize {
    let req = input(len);
    let (pos, hashes) = parse(&req);
    let legal = legal_moves(&pos);
    // material given away by the move that led here
    let mut sac = 0;
    let mut sac_piece = NO_PIECE_TYPE;
    let toks: Vec<&str> = req.split_whitespace().collect();
    if let Some(mi) = toks.iter().position(|t| *t == "moves") {
        if toks.len() > mi + 1 {
            let prev_req = toks[..toks.len() - 1].join(" ");
            let (prev, _) = parse(&prev_req);
            if let Some(m) = prev.parse_move(toks[toks.len() - 1]) {
                if !prev.in_check() {
                    use crate::eval::SEE_VAL;
                    let mut took = if m.is_ep() { SEE_VAL[PAWN] }
                        else if prev.board[m.to()] != NO_PIECE { SEE_VAL[piece_type(prev.board[m.to()])] } else { 0 };
                    if m.is_promo() { took += SEE_VAL[m.promo_type()] - SEE_VAL[PAWN]; }
                    let (grab, victim) = best_grab(&pos, 64);
                    // what the opponent could already grab before this move,
                    // leaving out the piece that just moved away
                    let mut nul = prev;
                    nul.make_null();
                    let before = best_grab(&nul, m.from()).0;
                    let net = grab - took;
                    if net >= 150 && grab > before + 50 { sac = net; sac_piece = victim; }
                }
            }
        }
    }
    if legal.len == 0 {
        let s = if pos.in_check() { -MATE } else { 0 };
        return output(&format!("best none score {} second none legal 0 sac {} sacp {}", s, sac, "pnbrqk-".as_bytes()[sac_piece] as char));
    }
    let t = thread();
    t.shared.tt.new_search();
    t.game_hashes = hashes.clone();
    let mut l = Limits::default();
    l.nodes = Some(nodes.max(1000) as u64);
    t.root_excluded = Move::NULL;
    fresh(t);
    let (best, score) = t.search(&pos, l, 0);
    let best = if best.is_null() { legal.moves[0] } else { best };
    let mut second = String::from("none");
    if legal.len > 1 {
        t.game_hashes = hashes;
        let mut l2 = Limits::default();
        l2.nodes = Some((nodes / 2).max(1000) as u64);
        t.root_excluded = best;
        fresh(t);
        let (_, s2) = t.search(&pos, l2, 0);
        t.root_excluded = Move::NULL;
        second = s2.to_string();
    }
    output(&format!("best {} score {} second {} legal {} sac {} sacp {}", best.to_uci(false), score, second, legal.len, sac, "pnbrqk-".as_bytes()[sac_piece] as char))
}

/// What one move does on the board, for the move explanations.
fn move_facts(pos: &Position, m: Move) -> String {
    use crate::eval::SEE_VAL;
    let letter = |pt: usize| "pnbrqk-".as_bytes()[pt.min(6)] as char;
    let pt = piece_type(pos.board[m.from()]);
    let victim = if m.is_ep() { PAWN } else if pos.board[m.to()] != NO_PIECE { piece_type(pos.board[m.to()]) } else { NO_PIECE_TYPE };
    let mut took = if victim < 6 { SEE_VAL[victim] } else { 0 };
    if m.is_promo() { took += SEE_VAL[m.promo_type()] - SEE_VAL[PAWN]; }
    let mut child = *pos;
    child.make_move(m);
    // What the other side was threatening before the move (if it were their turn).
    let mut nul = *pos;
    nul.make_null();
    let (thr, thr_v, thr_sq) = if pos.in_check() { (0, NO_PIECE_TYPE, 64) } else { grab_detail(&nul) };
    // What the other side can take right after the move.
    let (risk, risk_v, risk_sq) = grab_detail(&child);
    // What the move threatens next (if the mover could go again).
    let mut again = child;
    again.make_null();
    let (threat, threat_v, threat_sq) = if child.in_check() { (0, NO_PIECE_TYPE, 64) } else { grab_detail(&again) };
    let back = if pos.stm == WHITE { 0 } else { 7 };
    let dev = (pt == KNIGHT || pt == BISHOP) && m.from() / 8 == back && m.to() / 8 != back;
    let centre = pt == PAWN && matches!(m.to(), 27 | 28 | 35 | 36);
    let sq = |s: usize| if s < 64 { sq_name(s) } else { "-".to_string() };
    format!("incheck={} piece={} cap={} took={} chk={} castle={} promo={} dev={} centre={} thr={} thrv={} thrsq={} risk={} riskv={} risksq={} threat={} threatv={} threatsq={}",
        pos.in_check() as u8, letter(pt), letter(victim), took, child.in_check() as u8, m.is_castle() as u8,
        if m.is_promo() { letter(m.promo_type()) } else { '-' }, dev as u8, centre as u8,
        thr, letter(thr_v), sq(thr_sq), risk, letter(risk_v), sq(risk_sq), threat, letter(threat_v), sq(threat_sq))
}

/// Best capture for the side to move: value won, piece taken and its square.
fn grab_detail(pos: &Position) -> (i32, usize, usize) {
    let (mut best, mut victim, mut at) = (0, NO_PIECE_TYPE, 64);
    for m in legal_moves(pos).as_slice() {
        if (m.is_capture() || m.is_ep()) && (m.is_ep() || piece_type(pos.board[m.to()]) != KING) {
            let v = see_value(pos, *m);
            if v > best { best = v; victim = if m.is_ep() { PAWN } else { piece_type(pos.board[m.to()]) }; at = m.to(); }
        }
    }
    (best, victim, at)
}


/// Follow the best moves stored in the hash table from a position.
fn tt_line(t: &Thread, pos: &Position, first: Move, max: usize) -> Vec<Move> {
    let mut out = vec![first];
    let mut p = *pos;
    let mut seen = vec![p.hash];
    p.make_move(first);
    while out.len() < max {
        if seen.contains(&p.hash) { break; }
        seen.push(p.hash);
        let e = match t.shared.tt.probe(p.hash) { Some(e) => e, None => break };
        if e.mv.is_null() || !legal_moves(&p).as_slice().contains(&e.mv) { break; }
        out.push(e.mv);
        p.make_move(e.mv);
    }
    out
}

fn line_san(pos: &Position, moves: &[Move], max: usize) -> String {
    let mut p = *pos;
    let mut out = Vec::new();
    for m in moves.iter().take(max) {
        if !legal_moves(&p).as_slice().contains(m) { break; }
        out.push(san(&p, *m));
        p.make_move(*m);
    }
    out.join(" ")
}

/// Explain a position: Ombrix's top moves with their scores, the line it
/// expects after each, and plain facts about each move. `chosen` (uci, may be
/// empty) is always included so a move that was played can be explained.
/// Answer: one line per move,
/// "cand <uci> <san> <score> <depth> | <line in san> | <facts>", best first,
/// then "nodes <n>".
#[no_mangle]
pub extern "C" fn ombrix_explain(len: usize, nodes: u32, keep: u32) -> usize {
    let req = input(len);
    let (head, chosen) = match req.split_once(" chosen ") { Some((h, c)) => (h.to_string(), c.trim().to_string()), None => (req.clone(), String::new()) };
    let (pos, hashes) = parse(&head);
    let legal = legal_moves(&pos);
    if legal.len == 0 { return output("none"); }
    let t = thread();
    let mut total = 0u64;
    // 1. Full look at the position.
    t.shared.tt.new_search();
    t.game_hashes = hashes.clone();
    t.root_excluded = Move::NULL;
    let mut l = Limits::default();
    l.nodes = Some(nodes.max(2000) as u64);
    fresh(t);
    let (best, best_score) = t.search(&pos, l, 0);
    let best = if best.is_null() { legal.moves[0] } else { best };
    let best_depth = t.completed_depth;
    let best_pv = tt_line(t, &pos, best, 8);
    total += t.nodes;
    // 2. A quick score for every other move, to find the main rivals.
    let mut quick: Vec<(Move, i32)> = Vec::new();
    for m in legal.as_slice() {
        if *m == best { continue; }
        let mut child = pos;
        child.make_move(*m);
        let mut h = hashes.clone();
        h.push(child.hash);
        let s = if legal_moves(&child).len == 0 { if child.in_check() { MATE } else { 0 } } else {
            t.game_hashes = h;
            let mut lq = Limits::default();
            lq.nodes = Some(1500);
            lq.depth = Some(6);
            fresh(t);
            let r = -t.search(&child, lq, 0).1;
            total += t.nodes;
            r
        };
        quick.push((*m, s));
    }
    quick.sort_by(|a, b| b.1.cmp(&a.1));
    let mut picks: Vec<Move> = quick.iter().take(keep.max(1) as usize).map(|x| x.0).collect();
    if let Some(c) = pos.parse_move(&chosen) { if c != best && !picks.contains(&c) { picks.push(c); } }
    let _ = (best_score, best_depth, best_pv);
    // 3. The same deeper look at the best move and each rival, so their
    // scores can be compared fairly.
    picks.insert(0, best);
    let mut rows: Vec<(Move, i32, i32, Vec<Move>)> = Vec::new();
    for m in picks {
        let mut child = pos;
        child.make_move(m);
        let mut h = hashes.clone();
        h.push(child.hash);
        if legal_moves(&child).len == 0 {
            rows.push((m, if child.in_check() { MATE - 1 } else { 0 }, 1, vec![m]));
            continue;
        }
        t.shared.tt.new_search();
        t.game_hashes = h;
        let mut ld = Limits::default();
        ld.nodes = Some((nodes / 2).max(2000) as u64);
        fresh(t);
        let (_, s) = t.search(&child, ld, 0);
        total += t.nodes;
        let line = tt_line(t, &pos, m, 8);
        rows.push((m, -s, t.completed_depth + 1, line));
    }
    rows.sort_by(|a, b| b.1.cmp(&a.1));
    let mut out = String::new();
    for (m, s, d, line) in &rows {
        out.push_str(&format!("cand {} {} {} {} | {} | {}\n", m.to_uci(false), san(&pos, *m), s, d, line_san(&pos, line, 8), move_facts(&pos, *m)));
    }
    out.push_str(&format!("nodes {}\n", total));
    t.root_excluded = Move::NULL;
    output(&out)
}
