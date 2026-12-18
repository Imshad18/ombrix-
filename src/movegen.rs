// Pseudo-legal move generation. Legality is checked with Position::is_legal.
use crate::bitboard::*;
use crate::position::*;
use crate::types::*;

pub const GEN_NOISY: u8 = 1;
pub const GEN_QUIET: u8 = 2;
pub const GEN_ALL: u8 = 3;

#[inline(always)]
fn add_promos(ml: &mut MoveList, from: usize, to: usize, cap: bool, kind: u8) {
    let c = if cap { CAPTURE } else { 0 };
    if kind & GEN_NOISY != 0 { ml.push(Move::new(from, to, PROMO | c | 3)); }
    if kind & GEN_QUIET != 0 {
        ml.push(Move::new(from, to, PROMO | c));
        ml.push(Move::new(from, to, PROMO | c | 1));
        ml.push(Move::new(from, to, PROMO | c | 2));
    }
}

pub fn generate(pos: &Position, ml: &mut MoveList, kind: u8) {
    let us = pos.stm; let them = us ^ 1;
    let occ = pos.occ();
    let enemy = pos.colors[them];
    let empty = !occ;
    let ksq = pos.king_sq(us);
    let double_check = pos.checkers & pos.checkers.wrapping_sub(1) != 0;

    // King moves
    let ka = king_attacks(ksq) & !pos.colors[us];
    if kind & GEN_NOISY != 0 { for to in BitIter(ka & enemy) { ml.push(Move::new(ksq, to, CAPTURE)); } }
    if kind & GEN_QUIET != 0 {
        for to in BitIter(ka & empty) { ml.push(Move::new(ksq, to, QUIET)); }
        if pos.checkers == 0 {
            let (kr, qr) = if us == WHITE { (WK, WQ) } else { (BK, BQ) };
            let base = if us == WHITE { 0 } else { 56 };
            if pos.castling & kr != 0 && occ & (bit(base + 5) | bit(base + 6)) == 0
                && !pos.is_attacked(base + 5, them, occ) && !pos.is_attacked(base + 6, them, occ) {
                ml.push(Move::new(base + 4, base + 6, KING_CASTLE));
            }
            if pos.castling & qr != 0 && occ & (bit(base + 1) | bit(base + 2) | bit(base + 3)) == 0
                && !pos.is_attacked(base + 3, them, occ) && !pos.is_attacked(base + 2, them, occ) {
                ml.push(Move::new(base + 4, base + 2, QUEEN_CASTLE));
            }
        }
    }
    if double_check { return; }

    // Pawns
    let pawns = pos.bb(us, PAWN);
    let (up, promo_rank, start_rank): (i32, u64, u64) = if us == WHITE { (8, RANK_8, RANK_2) } else { (-8, RANK_1, RANK_7) };
    let shift = |b: u64, d: i32| if d > 0 { b << d } else { b >> (-d) };
    let push1 = shift(pawns, up) & empty;
    let push2 = shift(push1 & shift(start_rank, up), up) & empty;
    for to in BitIter(push1 & promo_rank) { add_promos(ml, (to as i32 - up) as usize, to, false, kind); }
    if kind & GEN_QUIET != 0 {
        for to in BitIter(push1 & !promo_rank) { ml.push(Move::new((to as i32 - up) as usize, to, QUIET)); }
        for to in BitIter(push2) { ml.push(Move::new((to as i32 - 2 * up) as usize, to, DOUBLE_PUSH)); }
    }
    let left = shift(pawns & !FILE_A, up - 1) & enemy;
    let right = shift(pawns & !FILE_H, up + 1) & enemy;
    for to in BitIter(left & promo_rank) { add_promos(ml, (to as i32 - up + 1) as usize, to, true, kind); }
    for to in BitIter(right & promo_rank) { add_promos(ml, (to as i32 - up - 1) as usize, to, true, kind); }
    if kind & GEN_NOISY != 0 {
        for to in BitIter(left & !promo_rank) { ml.push(Move::new((to as i32 - up + 1) as usize, to, CAPTURE)); }
        for to in BitIter(right & !promo_rank) { ml.push(Move::new((to as i32 - up - 1) as usize, to, CAPTURE)); }
        if pos.ep != 64 {
            for from in BitIter(pawn_attacks(them, pos.ep as usize) & pawns) { ml.push(Move::new(from, pos.ep as usize, EP_CAPTURE)); }
        }
    }

    // Pieces
    let mut targets = 0;
    if kind & GEN_NOISY != 0 { targets |= enemy; }
    if kind & GEN_QUIET != 0 { targets |= empty; }
    for pt in [KNIGHT, BISHOP, ROOK, QUEEN] {
        for from in BitIter(pos.bb(us, pt)) {
            let att = match pt {
                KNIGHT => knight_attacks(from),
                BISHOP => bishop_attacks(from, occ),
                ROOK => rook_attacks(from, occ),
                _ => queen_attacks(from, occ),
            } & targets;
            for to in BitIter(att) { ml.push(Move::new(from, to, if enemy & bit(to) != 0 { CAPTURE } else { QUIET })); }
        }
    }
}

pub fn legal_moves(pos: &Position) -> MoveList {
    let mut ml = MoveList::new();
    generate(pos, &mut ml, GEN_ALL);
    let pinned = pos.pinned(pos.stm);
    let mut out = MoveList::new();
    for &m in ml.as_slice() { if pos.is_legal(m, pinned) { out.push(m); } }
    out
}

/// Is a move from the TT/killer table pseudo-legal in this position?
pub fn is_pseudo_legal(pos: &Position, m: Move) -> bool {
    if m.is_null() { return false; }
    let from = m.from(); let to = m.to();
    let p = pos.board[from];
    if p == NO_PIECE || piece_color(p) != pos.stm { return false; }
    let us = pos.stm;
    let target = pos.board[to];
    if target != NO_PIECE && piece_color(target) == us { return false; }
    let pt = piece_type(p);
    let flags = m.flags();
    if m.is_capture() && !m.is_ep() && (target == NO_PIECE || piece_type(target) == KING) { return false; }
    if !m.is_capture() && target != NO_PIECE { return false; }
    if pos.checkers & (pos.checkers.wrapping_sub(1)) != 0 && pt != KING { return false; }
    // Cheap and safe: regenerate the relevant moves for that piece and look for it.
    let mut ml = MoveList::new();
    let kind = if m.is_tactical() { GEN_NOISY } else { GEN_QUIET };
    // Promotions to N/B/R are generated as "quiet" kind; queen promos as noisy.
    let kind = if m.is_promo() { if (flags & 3) == 3 { GEN_NOISY } else { GEN_QUIET } } else { kind };
    if pt == PAWN || pt == KING {
        generate(pos, &mut ml, kind);
        return ml.as_slice().contains(&m);
    }
    let occ = pos.occ();
    let att = match pt {
        KNIGHT => knight_attacks(from),
        BISHOP => bishop_attacks(from, occ),
        ROOK => rook_attacks(from, occ),
        _ => queen_attacks(from, occ),
    };
    if flags != QUIET && flags != CAPTURE { return false; }
    att & bit(to) != 0
}

pub fn perft(pos: &Position, depth: u32) -> u64 {
    let mut ml = MoveList::new();
    generate(pos, &mut ml, GEN_ALL);
    let pinned = pos.pinned(pos.stm);
    let mut n = 0;
    for &m in ml.as_slice() {
        if !pos.is_legal(m, pinned) { continue; }
        if depth == 1 { n += 1; continue; }
        let mut p = *pos; p.make_move(m);
        n += perft(&p, depth - 1);
    }
    n
}
